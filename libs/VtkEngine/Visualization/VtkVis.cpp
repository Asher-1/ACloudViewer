// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/**
 * @file VtkVis.cpp
 * @brief Implementation of VTK/CloudViewer 3D visualization and scene
 * management.
 */

#include "VtkVis.h"

// Converters (direct CV_db -> VTK)
#include <Converters/Cc2Vtk.h>
#include <VtkRendering/Core/VtkLODHelper.h>
#include <VtkRendering/Core/VtkRenderingUtils.h>

// ECV_DB
#include <Tools/SelectionTools/cvHardwareSelector.h>
#include <Tools/SelectionTools/cvSelectionHighlighter.h>
#include <Tools/SelectionTools/cvSelectionPipeline.h>
#include <ecvFacet.h>
#include <ecvMesh.h>
#include <ecvNormalVectors.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvScalarField.h>
#include <ecvViewContext.h>
#include <ecvViewManager.h>

#include <QMouseEvent>

#include "Tools/Common/ecvTools.h"
#include "VTKExtensions/Widgets/QVTKWidgetCustom.h"
#include "VtkRendering/Rendering/MeshTextureApplier.h"
#include "VtkRendering/Rendering/TextureRenderManager.h"
#include "VtkUtils/vtkutils.h"
#include "vtkGLView.h"

// SYSTEM
#include <vtkCamera.h>
#include <vtkCellArray.h>
#include <vtkCompositeDataDisplayAttributes.h>
#include <vtkGenericCell.h>
#include <vtkMatrix4x4.h>
#include <vtkRenderer.h>
#include <vtkTextActor.h>
#include <vtkVersion.h>

// vtkShaderProperty lives in Rendering/Core since VTK 9.0; system-VTK builds
// may still opt into 8.x, where the unoriented-normal shading below is
// compiled out entirely.
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 0, 0)
#include <vtkOpenGLShaderProperty.h>
#include <vtkShaderProperty.h>
#endif

#include <QImage>
#include <QJsonArray>
#include <QJsonObject>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

// CV_CORE_LIB
#include <CVTools.h>
#include <FileSystem.h>
#include <Helper.h>
#include <ecvGLMatrix.h>

// CV_DB_LIB
#include <LineSet.h>
#include <ecv2DLabel.h>
#include <ecvBBox.h>
#include <ecvCameraSensor.h>
#include <ecvCameraUndoCommand.h>
#include <ecvColorScale.h>
#include <ecvDisplayCoordinates.h>
#include <ecvGBLSensor.h>
#include <ecvGenericGLDisplay.h>
#include <ecvGenericMesh.h>
#include <ecvHObjectCaster.h>
#include <ecvMaterial.h>
#include <ecvMaterialSet.h>
#include <ecvOrientedBBox.h>
#include <ecvRepresentationManager.h>
#include <ecvScalarField.h>
#include <ecvUndoManager.h>
#include <ecvViewContext.h>
#include <ecvViewRepresentation.h>

// VTK Extension
#include <VTKExtensions/Core/vtkMemberFunctionCommand.h>
#include <VTKExtensions/Views/vtkPVCenterAxesActor.h>

// VTK Light
#include <VTKExtensions/Widgets/CustomVtkCaptionWidget.h>
#include <VTKExtensions/Widgets/vtkScalarBarWidgetCustom.h>
#include <vtkLight.h>
#include <vtkLightCollection.h>

// VTK for View Properties
#include <VTKExtensions/Views/GridAxes/vtkGridAxesActor3D.h>
#include <VTKExtensions/Views/GridAxes/vtkGridAxesHelper.h>
#include <VTKExtensions/Views/GridAxes/vtkPVGridAxes3DActor.h>
#include <vtkCameraOrientationRepresentation.h>
#include <vtkCameraOrientationWidget.h>
#include <vtkLightKit.h>

#include "VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h"
#include "VTKExtensions/InteractionStyle/vtkPVTrackballMultiRotate.h"
#include "VTKExtensions/InteractionStyle/vtkPVTrackballRoll.h"
#include "VTKExtensions/InteractionStyle/vtkPVTrackballRotate.h"
#include "VTKExtensions/InteractionStyle/vtkPVTrackballZoom.h"
#include "VTKExtensions/InteractionStyle/vtkPVTrackballZoomToMouse.h"
#include "VTKExtensions/InteractionStyle/vtkTrackballPan.h"

// VTK
#include <VTKExtensions/Views/vtkPVAxesActor.h>
#include <vtkActor.h>
#include <vtkAreaPicker.h>
#include <vtkAxes.h>
#include <vtkBMPReader.h>
#include <vtkCallbackCommand.h>
#include <vtkCamera.h>
#include <vtkCaptionActor2D.h>
#include <vtkCaptionRepresentation.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkCubeSource.h>
#include <vtkDataObject.h>
#include <vtkDataSetMapper.h>
#include <vtkFieldData.h>
#include <vtkFloatArray.h>
#include <vtkFollower.h>
#include <vtkHardwareSelector.h>
#include <vtkImageSlice.h>
#include <vtkInformation.h>
#include <vtkInteractorObserver.h>
#include <vtkJPEGReader.h>
#include <vtkLineSource.h>
#include <vtkLookupTable.h>
#include <vtkMath.h>
#include <vtkNew.h>
#include <vtkOpenGLRenderWindow.h>
#include <vtkOrientationMarkerWidget.h>
#include <vtkPNGReader.h>
#include <vtkPNGWriter.h>
#include <vtkPNMReader.h>
#include <vtkPlanes.h>
#include <vtkPointData.h>
#include <vtkPointGaussianMapper.h>
#include <vtkPointPicker.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyDataNormals.h>
#include <vtkPropAssembly.h>
#include <vtkPropPicker.h>
#include <vtkProperty.h>
#include <vtkProperty2D.h>
#include <vtkQImageToImageSource.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkRendererCollection.h>
#include <vtkSelection.h>
#include <vtkSelectionNode.h>
#include <vtkSphereSource.h>
#include <vtkStringArray.h>
#include <vtkTIFFReader.h>
#include <vtkTextProperty.h>
#include <vtkTexture.h>
#include <vtkTransform.h>
#include <vtkTransformPolyDataFilter.h>
#include <vtkTubeFilter.h>
#include <vtkUnsignedCharArray.h>
#include <vtkVectorText.h>
#include <vtkWidgetEvent.h>
#include <vtkWidgetEventTranslator.h>
#include <vtkWindowToImageFilter.h>

#include <chrono>

// Support for VTK 7.1 upwards
#ifdef vtkGenericDataArray_h
#define SetTupleValue SetTypedTuple
#define InsertNextTupleValue InsertNextTypedTuple
#define GetTupleValue GetTypedTuple
#endif

#define ORIENT_MODE 0
#define SELECT_MODE 1

namespace Visualization {

// ============================================================================
// VtkVis Constructor and Destructor
// ============================================================================

static void SetupRenderer(vtkSmartPointer<vtkRenderer> ren) {
    ren->SetBackground(0.0, 0.0, 0.0);
    // Note: Projection mode (parallel/perspective) is NOT set here.
    // It should be controlled by vtkGLView::setPerspectiveState() which
    // syncs from ecvViewportParameters (the single source of truth).
    ren->SetTwoSidedLighting(true);
    ren->SetNearClippingPlaneTolerance(0.0001);
}

// ParaView BUG #13534: intercept ResetCameraClippingRangeEvent so we use
// our own GeometryBounds (which include all representations) instead of
// letting vtkRenderer::ComputeVisiblePropBounds decide.
void VtkVis::installClippingRangeObserver(vtkSmartPointer<vtkRenderer> ren) {
    // 1) Intercept ResetCameraClippingRangeEvent so we override VTK's
    //    ComputeVisiblePropBounds-based clipping with our GeometryBounds.
    auto clippingObs = vtkSmartPointer<vtkMemberFunctionCommand<VtkVis>>::New();
    clippingObs->SetCallback(*this, &VtkVis::internalResetCameraClippingRange);
    ren->AddObserver(vtkCommand::ResetCameraClippingRangeEvent, clippingObs);

    // 2) ParaView BUG #13534: reset clipping on every render.
    //    Camera manipulators (vtkPVTrackballRotate/Zoom/Pan) call
    //    rwi->Render() directly without going through the base-class
    //    Rotate()/Dolly() that check AutoAdjustCameraClippingRange.
    //    Hooking StartEvent on the render window ensures clipping is
    //    always correct before the frame is drawn.
    auto renderObs = vtkSmartPointer<vtkMemberFunctionCommand<VtkVis>>::New();
    renderObs->SetCallback(*this, &VtkVis::internalResetCameraClippingRange);
    win_->AddObserver(vtkCommand::StartEvent, renderObs);
}

VtkVis::VtkVis(vtkSmartPointer<VTKExtensions::vtkCustomInteractorStyle>
                       interactor_style,
               const std::string& viewerName /* = ""*/,
               bool /*initIterator*/,
               int /*argc*/,
               char** /*argv*/)
    : rens_(vtkSmartPointer<vtkRendererCollection>::New()),
      win_(vtkSmartPointer<vtkRenderWindow>::New()),
      cloud_actor_map_(std::make_shared<VtkRendering::CloudActorMap>()),
      shape_actor_map_(std::make_shared<VtkRendering::ShapeActorMap>()),
      coordinate_actor_map_(
              std::make_shared<VtkRendering::CoordinateActorMap>()),
      m_widget_map(new WidgetActorMap),
      m_prop_map(new PropActorMap),
      m_currentMode(ORIENT_MODE),
      m_pointPickingEnabled(true),
      m_areaPickingEnabled(false),
      m_actorPickingEnabled(false),
      m_autoUpdateCameraPos(false),
      texture_render_manager_(
              std::make_unique<renders::TextureRenderManager>()),
      m_lightIntensity(1.0) {
    auto ren = vtkSmartPointer<vtkRenderer>::New();
    SetupRenderer(ren);
    rens_->AddItem(ren);
    win_->AddRenderer(ren);
    win_->SetWindowName(viewerName.c_str());
    win_->GlobalWarningDisplayOff();

    installClippingRangeObserver(ren);
    configCenterAxes();
    configInteractorStyle(interactor_style);
}

VtkVis::VtkVis(vtkSmartPointer<vtkRenderer> ren,
               vtkSmartPointer<vtkRenderWindow> wind,
               vtkSmartPointer<VTKExtensions::vtkCustomInteractorStyle>
                       interactor_style,
               const std::string& viewerName,
               bool /*initIterator*/,
               int /*argc*/,
               char** /*argv*/)
    : rens_(vtkSmartPointer<vtkRendererCollection>::New()),
      win_(wind),
      cloud_actor_map_(std::make_shared<VtkRendering::CloudActorMap>()),
      shape_actor_map_(std::make_shared<VtkRendering::ShapeActorMap>()),
      coordinate_actor_map_(
              std::make_shared<VtkRendering::CoordinateActorMap>()),
      m_widget_map(new WidgetActorMap),
      m_prop_map(new PropActorMap),
      m_currentMode(ORIENT_MODE),
      m_pointPickingEnabled(true),
      m_areaPickingEnabled(false),
      m_actorPickingEnabled(false),
      m_autoUpdateCameraPos(false),
      texture_render_manager_(
              std::make_unique<renders::TextureRenderManager>()),
      m_lightIntensity(1.0) {
    SetupRenderer(ren);
    rens_->AddItem(ren);
    win_->SetWindowName(viewerName.c_str());
    win_->GlobalWarningDisplayOff();

    installClippingRangeObserver(ren);
    configCenterAxes();
    configInteractorStyle(interactor_style);
}

VtkVis::~VtkVis() {
    if (isPointPickingEnabled()) {
        setPointPickingEnabled(false);
    }

    if (isAreaPickingEnabled()) {
        setAreaPickingEnabled(false);
    }

    if (isActorPickingEnabled()) {
        setActorPickingEnabled(false);
    }

    if (m_centerAxes) {
        removeActorFromRenderer(this->m_centerAxes);
        // this->m_centerAxes->Delete();
    }

    // Clean up View Properties actors
    vtkRenderer* renderer = getCurrentRenderer();
    if (renderer) {
        for (auto& pair : m_dataAxesGridMap) {
            if (pair.second) {
                renderer->RemoveViewProp(pair.second);
            }
        }
        m_dataAxesGridMap.clear();
    }

    // Disable camera orientation widget
    if (m_cameraOrientationWidget) {
        m_cameraOrientationWidget->SetEnabled(0);
    }

    // vtkSmartPointer will automatically clean up the actors and widgets
}

void VtkVis::configCenterAxes() {
    this->m_centerAxes = VTKExtensions::vtkPVCenterAxesActor::New();
    this->m_centerAxes->SetComputeNormals(0);
    this->m_centerAxes->SetPickable(0);
    this->m_centerAxes->SetScale(0.25, 0.25, 0.25);
    addActorToRenderer(this->m_centerAxes);
}

void VtkVis::configInteractorStyle(
        vtkSmartPointer<VTKExtensions::vtkCustomInteractorStyle>
                interactor_style) {
    this->TwoDInteractorStyle =
            vtkSmartPointer<VTKExtensions::vtkCustomInteractorStyle>::New();
    this->ThreeDInteractorStyle = interactor_style;

    // add some default manipulators. Applications can override them without
    // much ado.
    registerInteractorStyle(false);
}

void VtkVis::initialize() {
    registerMouse();
    registerKeyboard();
    registerPointPicking();
    registerAreaPicking();

    if (ThreeDInteractorStyle) {
        ThreeDInteractorStyle->setCloudActorMap(cloud_actor_map_);
        ThreeDInteractorStyle->setShapeActorMap(shape_actor_map_);
    }
}

void VtkVis::rotateWithAxis(const CCVector2i& pos,
                            const CCVector3d& axis,
                            double angle,
                            int viewport /* = 0*/) {
    vtkRenderer* ren = getCurrentRenderer(viewport);
    vtkRenderWindowInteractor* rwi = getRenderWindowInteractor();
    if (ren == nullptr || rwi == nullptr) {
        return;
    }

    CCVector3d normalizedAxis = axis;
    const double axisNorm = normalizedAxis.norm();
    if (axisNorm <= 1.0e-12 || !std::isfinite(axisNorm) ||
        !std::isfinite(angle) || std::abs(angle) <= 1.0e-12) {
        return;
    }
    normalizedAxis /= axisNorm;

    vtkTransform* transform = vtkTransform::New();
    vtkCamera* camera = ren->GetActiveCamera();

    double scale = vtkMath::Norm(camera->GetPosition());
    if (scale <= 0.0) {
        scale = vtkMath::Norm(camera->GetFocalPoint());
        if (scale <= 0.0) {
            scale = 1.0;
        }
    }
    double* temp = camera->GetFocalPoint();
    camera->SetFocalPoint(temp[0] / scale, temp[1] / scale, temp[2] / scale);
    temp = camera->GetPosition();
    camera->SetPosition(temp[0] / scale, temp[1] / scale, temp[2] / scale);

    // translate to center
    transform->Identity();

    double center[3] = {0.0, 0.0, 0.0};
    getCenterOfRotation(center);
    transform->Translate(center[0] / scale, center[1] / scale,
                         center[2] / scale);

    camera->OrthogonalizeViewUp();

    transform->RotateWXYZ(angle, normalizedAxis.x, normalizedAxis.y,
                          normalizedAxis.z);

    // translate back
    transform->Translate(-center[0] / scale, -center[1] / scale,
                         -center[2] / scale);

    camera->ApplyTransform(transform);
    camera->OrthogonalizeViewUp();

    // For rescale back.
    temp = camera->GetFocalPoint();
    camera->SetFocalPoint(temp[0] * scale, temp[1] * scale, temp[2] * scale);
    temp = camera->GetPosition();
    camera->SetPosition(temp[0] * scale, temp[1] * scale, temp[2] * scale);

    camera->Modified();
    ren->ResetCameraClippingRange();
    ren->Modified();
    rwi->SetLastEventPosition(pos.x, pos.y);
    rwi->Render();
    transform->Delete();
}

void VtkVis::getCenterOfRotation(double center[3]) {
    if (this->ThreeDInteractorStyle) {
        this->ThreeDInteractorStyle->GetCenterOfRotation(center);
    }
}

void VtkVis::ExpandBounds(double bounds[6], vtkMatrix4x4* matrix) {
    if (!bounds) {
        CVLog::Warning("ERROR: Invalid bounds");
        return;
    }

    if (!matrix) {
        CVLog::Warning("ERROR: Invalid matrix");
        return;
    }

    // Expand the bounding box by model view transform matrix.
    double pt[8][4] = {{bounds[0], bounds[2], bounds[5], 1.0},
                       {bounds[1], bounds[2], bounds[5], 1.0},
                       {bounds[1], bounds[2], bounds[4], 1.0},
                       {bounds[0], bounds[2], bounds[4], 1.0},
                       {bounds[0], bounds[3], bounds[5], 1.0},
                       {bounds[1], bounds[3], bounds[5], 1.0},
                       {bounds[1], bounds[3], bounds[4], 1.0},
                       {bounds[0], bounds[3], bounds[4], 1.0}};

    // \note: Assuming that matrix doesn not have projective component. Hence
    // not dividing by the homogeneous coordinate after multiplication
    for (int i = 0; i < 8; ++i) {
        matrix->MultiplyPoint(pt[i], pt[i]);
    }

    // min = mpx = pt[0]
    double min[4], max[4];
    for (int i = 0; i < 4; ++i) {
        min[i] = pt[0][i];
        max[i] = pt[0][i];
    }

    for (int i = 1; i < 8; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (min[j] > pt[i][j]) min[j] = pt[i][j];
            if (max[j] < pt[i][j]) max[j] = pt[i][j];
        }
    }

    // Copy values back to bounds.
    bounds[0] = min[0];
    bounds[2] = min[1];
    bounds[4] = min[2];

    bounds[1] = max[0];
    bounds[3] = max[1];
    bounds[5] = max[2];
}

void VtkVis::resetCenterOfRotation(int viewport) {
    this->synchronizeGeometryBounds(viewport);
    vtkBoundingBox bbox(this->GeometryBounds);
    double center[3];
    bbox.GetCenter(center);

    setCenterOfRotation(center[0], center[1], center[2]);
}

//----------------------------------------------------------------------------
void VtkVis::setInteractionMode(int mode) {
    if (m_interactionMode == mode) return;
    if (mode != INTERACTION_MODE_3D && mode != INTERACTION_MODE_2D) return;
    m_interactionMode = mode;
    GeometryBoundsDirty = true;

    vtkRenderWindowInteractor* iren = getRenderWindowInteractor();
    vtkRenderer* ren = getCurrentRenderer();

    switch (mode) {
        case INTERACTION_MODE_3D:
            if (iren && ThreeDInteractorStyle) {
                iren->SetInteractorStyle(ThreeDInteractorStyle);
            }
            if (ren && ren->GetActiveCamera()) {
                auto* cam = ren->GetActiveCamera();
                if (m_saved3DCameraState.valid) {
                    cam->SetPosition(m_saved3DCameraState.position);
                    cam->SetFocalPoint(m_saved3DCameraState.focalPoint);
                    cam->SetViewUp(m_saved3DCameraState.viewUp);
                    cam->SetParallelScale(m_saved3DCameraState.parallelScale);
                    cam->SetViewAngle(m_saved3DCameraState.viewAngle);
                    cam->SetParallelProjection(m_savedParallelProjection);
                } else {
                    cam->SetParallelProjection(m_savedParallelProjection);
                }
            }
            break;
        case INTERACTION_MODE_2D:
            if (ren && ren->GetActiveCamera()) {
                auto* cam = ren->GetActiveCamera();
                m_savedParallelProjection = cam->GetParallelProjection();
                cam->GetPosition(m_saved3DCameraState.position);
                cam->GetFocalPoint(m_saved3DCameraState.focalPoint);
                cam->GetViewUp(m_saved3DCameraState.viewUp);
                m_saved3DCameraState.parallelScale = cam->GetParallelScale();
                m_saved3DCameraState.viewAngle = cam->GetViewAngle();
                m_saved3DCameraState.valid = true;
                cam->SetParallelProjection(1);
            }
            if (iren && TwoDInteractorStyle) {
                iren->SetInteractorStyle(TwoDInteractorStyle);
            }
            break;
        default:
            break;
    }

    if (m_interactionModeChangedCallback) {
        m_interactionModeChangedCallback(mode);
    }
    this->resetCameraClippingRange(0);
    UpdateScreen();
}

//----------------------------------------------------------------------------
void VtkVis::ensureInteractorStyleMatchesMode() {
    vtkRenderWindowInteractor* iren = getRenderWindowInteractor();
    if (!iren) return;

    VTKExtensions::vtkCustomInteractorStyle* style = nullptr;
    switch (m_interactionMode) {
        case INTERACTION_MODE_3D:
            style = ThreeDInteractorStyle;
            break;
        case INTERACTION_MODE_2D:
            style = TwoDInteractorStyle;
            break;
        default:
            break;
    }
    // Only a replaced style (ImageVis installs its own) needs the re-apply.
    // Re-applying an unchanged style re-rendered the whole scene once more
    // per DB-tree selection (~165 ms on a 2000-actor scene).
    if (!style || iren->GetInteractorStyle() == style) return;

    iren->SetInteractorStyle(style);
    style->Initialize();
    UpdateScreen();
}

//----------------------------------------------------------------------------
void VtkVis::setCenterOfRotation(double x, double y, double z) {
    this->m_centerAxes->SetPosition(x, y, z);
    if (this->TwoDInteractorStyle) {
        this->TwoDInteractorStyle->SetCenterOfRotation(x, y, z);
    }
    if (this->ThreeDInteractorStyle) {
        this->ThreeDInteractorStyle->SetCenterOfRotation(x, y, z);
    }
}

//----------------------------------------------------------------------------
void VtkVis::setRotationFactor(double factor) {
    if (this->TwoDInteractorStyle) {
        this->TwoDInteractorStyle->SetRotationFactor(factor);
    }
    if (this->ThreeDInteractorStyle) {
        this->ThreeDInteractorStyle->SetRotationFactor(factor);
    }
}

double VtkVis::getRotationFactor() {
    if (this->ThreeDInteractorStyle) {
        return this->ThreeDInteractorStyle->GetRotationFactor();
    } else {
        return 1.0;
    }
}

//----------------------------------------------------------------------------
void VtkVis::setCamera2DManipulators(const int manipulators[9]) {
    this->setCameraManipulators(this->TwoDInteractorStyle, manipulators);
}

//----------------------------------------------------------------------------
void VtkVis::setCamera3DManipulators(const int manipulators[9]) {
    this->setCameraManipulators(this->ThreeDInteractorStyle, manipulators);
}

//----------------------------------------------------------------------------
void VtkVis::setCameraManipulators(
        VTKExtensions::vtkCustomInteractorStyle* style,
        const int manipulators[9]) {
    if (!style) {
        return;
    }

    style->RemoveAllManipulators();
    enum { NONE = 0, SHIFT = 1, CTRL = 2 };

    enum {
        PAN = 1,
        ZOOM = 2,
        ROLL = 3,
        ROTATE = 4,
        MULTI_ROTATE = 5,
        ZOOM_TO_MOUSE = 6
    };

    for (int manip = NONE; manip <= CTRL; manip++) {
        for (int button = 0; button < 3; button++) {
            int manipType = manipulators[3 * manip + button];
            vtkSmartPointer<vtkCameraManipulator> cameraManipulator;
            switch (manipType) {
                case PAN:
                    cameraManipulator.TakeReference(vtkTrackballPan::New());
                    break;
                case ZOOM:
                    cameraManipulator.TakeReference(vtkPVTrackballZoom::New());
                    break;
                case ROLL:
                    cameraManipulator.TakeReference(vtkPVTrackballRoll::New());
                    break;
                case ROTATE:
                    cameraManipulator.TakeReference(
                            vtkPVTrackballRotate::New());
                    break;
                case MULTI_ROTATE:
                    cameraManipulator.TakeReference(
                            vtkPVTrackballMultiRotate::New());
                    break;
                case ZOOM_TO_MOUSE:
                    cameraManipulator.TakeReference(
                            vtkPVTrackballZoomToMouse::New());
                    break;
            }
            if (cameraManipulator) {
                cameraManipulator->SetButton(button +
                                             1);  // since button starts with 1.
                cameraManipulator->SetControl(manip == CTRL ? 1 : 0);
                cameraManipulator->SetShift(manip == SHIFT ? 1 : 0);
                style->AddManipulator(cameraManipulator);
            }
        }
    }
}

//----------------------------------------------------------------------------
void VtkVis::setCamera2DMouseWheelMotionFactor(double factor) {
    if (this->TwoDInteractorStyle) {
        this->TwoDInteractorStyle->SetMouseWheelMotionFactor(factor);
    }
}

//----------------------------------------------------------------------------
void VtkVis::setCamera3DMouseWheelMotionFactor(double factor) {
    if (this->ThreeDInteractorStyle) {
        this->ThreeDInteractorStyle->SetMouseWheelMotionFactor(factor);
    }
}

//----------------------------------------------------------------------------
void VtkVis::updateCenterAxes() {
    vtkBoundingBox bbox(this->GeometryBounds);

    // include the center of rotation in the axes size determination.
    bbox.AddPoint(this->m_centerAxes->GetPosition());

    double widths[3];
    bbox.GetLengths(widths);

    // lets make some thickness in all directions
    double diameterOverTen =
            bbox.GetMaxLength() > 0 ? bbox.GetMaxLength() / 10.0 : 1.0;
    widths[0] = widths[0] < diameterOverTen ? diameterOverTen : widths[0];
    widths[1] = widths[1] < diameterOverTen ? diameterOverTen : widths[1];
    widths[2] = widths[2] < diameterOverTen ? diameterOverTen : widths[2];

    widths[0] *= 0.25;
    widths[1] *= 0.25;
    widths[2] *= 0.25;
    this->m_centerAxes->SetScale(widths);
}

//----------------------------------------------------------------------------
void VtkVis::synchronizeGeometryBounds(int viewport) {
    // get local bounds to consider 3D widgets correctly.
    // if ComputeVisiblePropBounds is called when there's no real window on the
    // local process, all vtkWidgetRepresentations return wacky Z bounds which
    // screws up the renderer and we don't see any images. Hence we skip this on
    // non-rendering nodes.
    if (!this->getCurrentRenderer(viewport)) {
        return;
    }

    this->m_centerAxes->SetUseBounds(0);

    // Exclude vtkTextActors (used by cc2DLabel overlays) from bounds
    // computation.  Their display-coordinate positions produce
    // misleading world-space bounds that shift the rotation center.
    std::vector<vtkTextActor*> excludedTextActors;
    if (auto* ren = this->getCurrentRenderer(viewport)) {
        auto* props = ren->GetViewProps();
        if (props) {
            props->InitTraversal();
            while (auto* prop = props->GetNextProp()) {
                auto* ta = vtkTextActor::SafeDownCast(prop);
                if (ta && ta->GetUseBounds()) {
                    ta->SetUseBounds(false);
                    excludedTextActors.push_back(ta);
                }
            }
        }
    }

    this->GeometryBounds.Reset();

    getRendererCollection()->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = getRendererCollection()->GetNextItem())) {
        if (viewport == 0 || viewport == i) {
            double prop_bounds[6];
            this->getCurrentRenderer(viewport)->ComputeVisiblePropBounds(
                    prop_bounds);
            this->GeometryBounds.AddBounds(prop_bounds);
        }
        ++i;
    }

    for (auto* ta : excludedTextActors) {
        ta->SetUseBounds(true);
    }
    this->m_centerAxes->SetUseBounds(1);

    // ParaView vtkImageSliceRepresentation: register image-plane bounds even
    // when UseBounds(false), so zero-thickness planes participate in clipping
    // during 3D rotation (ComputeVisiblePropBounds alone would miss them).
    if (auto* ren = this->getCurrentRenderer(viewport)) {
        auto* props = ren->GetViewProps();
        if (props) {
            props->InitTraversal();
            while (auto* prop = props->GetNextProp()) {
                auto* slice = vtkImageSlice::SafeDownCast(prop);
                if (!slice || !slice->GetVisibility()) continue;
                double image_bounds[6];
                slice->GetBounds(image_bounds);
                if (!vtkMath::AreBoundsInitialized(image_bounds)) continue;
                if (image_bounds[5] - image_bounds[4] < 1e-6) {
                    constexpr double z_pad = 0.5;
                    image_bounds[4] -= z_pad;
                    image_bounds[5] += z_pad;
                }
                this->GeometryBounds.AddBounds(image_bounds);
            }
        }
    }

    // sync up bounds across all processes when doing distributed rendering.
    if (!this->GeometryBounds.IsValid()) {
        this->GeometryBounds.SetBounds(-1, 1, -1, 1, -1, 1);
    }

    this->updateCenterAxes();
}

//*****************************************************************
// Forwarded to center axes.
//----------------------------------------------------------------------------
void VtkVis::setCenterAxesVisibility(bool v) {
    if (this->m_centerAxes) {
        this->m_centerAxes->SetVisibility(v);
    }
}

double VtkVis::getGLDepth(int x, int y) {
    auto rw = getRenderWindow();
    if (!rw) return 1.0;

    const int* sz = rw->GetSize();
    if (x < 0 || y < 0 || x >= sz[0] || y >= sz[1]) {
        return 1.0;
    }

    float z = 1.0f;
    if (rw->GetZbufferData(x, y, x, y, &z) == 0) {
        return 1.0;
    }
    if (z < 1.0f) {
        return static_cast<double>(z);
    }

    const int radius = 2;
    int x0 = std::max(0, x - radius);
    int y0 = std::max(0, y - radius);
    int x1 = std::min(sz[0] - 1, x + radius);
    int y1 = std::min(sz[1] - 1, y + radius);
    int w = x1 - x0 + 1;
    int h = y1 - y0 + 1;
    std::vector<float> buf(static_cast<size_t>(w) * h, 1.0f);
    if (rw->GetZbufferData(x0, y0, x1, y1, buf.data()) == 0) {
        return 1.0;
    }
    float minZ = 1.0f;
    for (float v : buf) {
        if (v < minZ) minZ = v;
    }
    return static_cast<double>(minZ);
}

double VtkVis::getCameraFocalDistance(int viewport) {
    return getVtkCamera(viewport)->GetDistance();
}

void VtkVis::setCameraFocalDistance(double focal_distance, int viewport) {
    assert(focal_distance >= 0);
    vtkSmartPointer<vtkCamera> cam = getVtkCamera(viewport);
    if (cam) {
        cam->SetDistance(focal_distance);
        cam->Modified();
    }
}

void VtkVis::zoomCamera(double zoomFactor, int viewport) {
    assert(zoomFactor >= 0);
    vtkSmartPointer<vtkCamera> cam = getVtkCamera(viewport);
    if (cam) {
        cam->Zoom(zoomFactor);
        cam->Modified();
    }
}

void VtkVis::getProjectionTransformMatrix(Eigen::Matrix4d& proj, int viewport) {
    vtkRenderer* ren = getCurrentRenderer(viewport);
    vtkCamera* cam = getVtkCamera(viewport);
    if (!ren || !cam) return;
    vtkMatrix4x4* pMat = cam->GetProjectionTransformMatrix(ren);
    proj = Eigen::Matrix4d(pMat->GetData());
    proj.transposeInPlace();
}

void VtkVis::getModelViewTransformMatrix(Eigen::Matrix4d& view, int viewport) {
    vtkCamera* cam = getVtkCamera(viewport);
    if (!cam) return;
    vtkMatrix4x4* vMat = cam->GetModelViewTransformMatrix();
    view = Eigen::Matrix4d(vMat->GetData());
    view.transposeInPlace();
}

void VtkVis::resetCamera(const ccBBox* bbox) {
    if (!bbox) return;
    double bounds[6];
    bbox->getBounds(bounds);
    resetCamera(bounds);
}

namespace {

void enforceViewMinNearClip(vtkRenderer* ren) {
    if (!ren) {
        return;
    }
    const double minNear =
            ecvViewManager::instance().resolveViewContext().minVtkNearClip;
    if (minNear <= 0.0) {
        return;
    }
    vtkCamera* cam = ren->GetActiveCamera();
    if (!cam) {
        return;
    }
    double clip[2] = {0.0, 0.0};
    cam->GetClippingRange(clip);
    if (clip[0] < minNear) {
        cam->SetClippingRange(minNear, std::max(clip[1], minNear * 10.0));
    }
}

}  // namespace

void VtkVis::resetCameraClippingRange(int viewport) {
    // Full recompute: synchronize geometry bounds from all visible props,
    // then reset clipping.  Called when scene content changes (add/remove
    // actors, visibility toggle, etc.).
    this->synchronizeGeometryBounds(viewport);
    this->GeometryBoundsDirty = false;
    if (this->GeometryBounds.IsValid()) {
        auto* ren = getCurrentRenderer(viewport);
        if (!ren) return;
        double bounds[6];
        this->GeometryBounds.GetBounds(bounds);
        ren->ResetCameraClippingRange(bounds);
        enforceViewMinNearClip(ren);
    }
}

void VtkVis::resetCameraClippingCached(int viewport) {
    // Lightweight version used by the ResetCameraClippingRangeEvent
    // observer (fires on every interaction).  Re-uses cached
    // GeometryBounds to avoid expensive ComputeVisiblePropBounds()
    // on every mouse move.  If bounds are dirty (scene changed),
    // falls back to the full recompute.
    if (this->GeometryBoundsDirty) {
        this->resetCameraClippingRange(viewport);
        return;
    }
    if (this->GeometryBounds.IsValid()) {
        auto* ren = getCurrentRenderer(viewport);
        if (!ren) return;
        double bounds[6];
        this->GeometryBounds.GetBounds(bounds);
        ren->ResetCameraClippingRange(bounds);
        enforceViewMinNearClip(ren);
    }
}

void VtkVis::resetCamera(double xMin,
                         double xMax,
                         double yMin,
                         double yMax,
                         double zMin,
                         double zMax) {
    // Update the camera parameters
    getRendererCollection()->InitTraversal();
    vtkRenderer* renderer = nullptr;
    while ((renderer = getRendererCollection()->GetNextItem()) != nullptr) {
        renderer->ResetCamera(xMin, xMax, yMin, yMax, zMin, zMax);
    }
}

//----------------------------------------------------------------------------
void VtkVis::expandBounds(double bounds[6], vtkMatrix4x4* matrix) {
    if (!bounds) {
        CVLog::Error("ERROR: Invalid bounds");
        return;
    }

    if (!matrix) {
        CVLog::Error("<<ERROR: Invalid matrix");
        return;
    }

    // Expand the bounding box by model view transform matrix.
    double pt[8][4] = {{bounds[0], bounds[2], bounds[5], 1.0},
                       {bounds[1], bounds[2], bounds[5], 1.0},
                       {bounds[1], bounds[2], bounds[4], 1.0},
                       {bounds[0], bounds[2], bounds[4], 1.0},
                       {bounds[0], bounds[3], bounds[5], 1.0},
                       {bounds[1], bounds[3], bounds[5], 1.0},
                       {bounds[1], bounds[3], bounds[4], 1.0},
                       {bounds[0], bounds[3], bounds[4], 1.0}};

    // \note: Assuming that matrix doesn not have projective component. Hence
    // not dividing by the homogeneous coordinate after multiplication
    for (int i = 0; i < 8; ++i) {
        matrix->MultiplyPoint(pt[i], pt[i]);
    }

    // min = mpx = pt[0]
    double min[4], max[4];
    for (int i = 0; i < 4; ++i) {
        min[i] = pt[0][i];
        max[i] = pt[0][i];
    }

    for (int i = 1; i < 8; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (min[j] > pt[i][j]) min[j] = pt[i][j];
            if (max[j] < pt[i][j]) max[j] = pt[i][j];
        }
    }

    // Copy values back to bounds.
    bounds[0] = min[0];
    bounds[2] = min[1];
    bounds[4] = min[2];

    bounds[1] = max[0];
    bounds[3] = max[1];
    bounds[5] = max[2];
}

void VtkVis::setCameraViewAngle(double viewAngle, int viewport) {
    getRendererCollection()->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = getRendererCollection()->GetNextItem())) {
        // Modify all renderer's cameras
        if (viewport == 0 || viewport == i) {
            vtkSmartPointer<vtkCamera> cam = renderer->GetActiveCamera();
            cam->SetViewAngle(viewAngle);
            renderer->ResetCameraClippingRange();
        }
        ++i;
    }

    this->resetCameraClippingRange(viewport);
    UpdateScreen();
}

// ============================================================================
// Methods formerly inherited from PCLVisualizer
// ============================================================================

bool VtkVis::contains(const std::string& id) const {
    return (cloud_actor_map_->find(id) != cloud_actor_map_->end() ||
            shape_actor_map_->find(id) != shape_actor_map_->end() ||
            coordinate_actor_map_->find(id) != coordinate_actor_map_->end());
}

vtkSmartPointer<vtkRendererCollection> VtkVis::getRendererCollection() {
    return rens_;
}

vtkSmartPointer<vtkRenderWindow> VtkVis::getRenderWindow() { return win_; }

void VtkVis::addCoordinateSystem(double scale,
                                 const std::string& id,
                                 int viewport) {
    if (coordinate_actor_map_->find(id) != coordinate_actor_map_->end()) return;

    auto axes = vtkSmartPointer<vtkAxes>::New();
    axes->SetOrigin(0, 0, 0);
    axes->SetScaleFactor(scale <= 0 ? 1.0 : scale);
    axes->Update();

    auto axes_colors = vtkSmartPointer<vtkFloatArray>::New();
    axes_colors->Allocate(6);
    axes_colors->InsertNextValue(0.0);
    axes_colors->InsertNextValue(0.0);
    axes_colors->InsertNextValue(0.5);
    axes_colors->InsertNextValue(0.5);
    axes_colors->InsertNextValue(1.0);
    axes_colors->InsertNextValue(1.0);

    auto axes_data = axes->GetOutput();
    axes_data->GetPointData()->SetScalars(axes_colors);

    auto tubes = vtkSmartPointer<vtkTubeFilter>::New();
    tubes->SetInputData(axes_data);
    tubes->SetRadius(axes->GetScaleFactor() / 50.0);
    tubes->SetNumberOfSides(6);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetScalarModeToUsePointData();
    mapper->SetInputConnection(tubes->GetOutputPort());

    auto actor = vtkSmartPointer<vtkPVLODActor>::New();
    actor->SetMapper(mapper);

    (*coordinate_actor_map_)[id] = actor;
    addActorToRenderer(actor, viewport);
}

bool VtkVis::addText(const std::string& text,
                     int xpos,
                     int ypos,
                     int fontsize,
                     double r,
                     double g,
                     double b,
                     const std::string& id,
                     int viewport) {
    std::string tid;
    if (id.empty())
        tid = text;
    else
        tid = id;

    if (shape_actor_map_->find(tid) != shape_actor_map_->end()) return false;

    auto actor = vtkSmartPointer<vtkTextActor>::New();
    actor->SetPosition(xpos, ypos);
    actor->SetInput(text.c_str());
    auto tprop = actor->GetTextProperty();
    tprop->SetFontSize(fontsize);
    tprop->SetFontFamilyToArial();
    tprop->SetJustificationToLeft();
    tprop->BoldOff();
    tprop->SetColor(r, g, b);
    tprop->SetBackgroundOpacity(0.0);
    tprop->FrameOff();
    tprop->ShadowOff();

    addActorToRenderer(actor, viewport);
    (*shape_actor_map_)[tid] = actor;
    return true;
}

bool VtkVis::updateText(const std::string& text,
                        int xpos,
                        int ypos,
                        const std::string& id) {
    auto it = shape_actor_map_->find(id);
    if (it == shape_actor_map_->end()) return false;
    auto textActor = vtkTextActor::SafeDownCast(it->second);
    if (!textActor) return false;
    textActor->SetInput(text.c_str());
    textActor->SetPosition(xpos, ypos);
    return true;
}

bool VtkVis::addText3D(const std::string& text,
                       double px,
                       double py,
                       double pz,
                       double text_scale,
                       double r,
                       double g,
                       double b,
                       const std::string& id,
                       int viewport) {
    std::string tid = id.empty() ? text : id;
    if (shape_actor_map_->find(tid) != shape_actor_map_->end()) return false;

    auto textSource = vtkSmartPointer<vtkVectorText>::New();
    textSource->SetText(text.c_str());
    textSource->Update();

    auto textMapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    textMapper->SetInputConnection(textSource->GetOutputPort());

    rens_->InitTraversal();
    vtkRenderer* renderer;
    int i = 0;
    while ((renderer = rens_->GetNextItem())) {
        if (viewport == 0 || viewport == i) {
            auto textActor = vtkSmartPointer<vtkFollower>::New();
            textActor->SetMapper(textMapper);
            textActor->SetPosition(px, py, pz);
            textActor->SetScale(text_scale);
            textActor->GetProperty()->SetColor(r, g, b);
            textActor->SetCamera(renderer->GetActiveCamera());
            renderer->AddActor(textActor);
            const std::string uid = tid + std::string(i, '*');
            (*shape_actor_map_)[uid] = textActor;
        }
        ++i;
    }
    return true;
}

bool VtkVis::addPointCloud(vtkSmartPointer<vtkPolyData> polydata,
                           const std::string& id,
                           int viewport) {
    if (!polydata || polydata->GetNumberOfPoints() == 0) return false;

    VtkRendering::CloudActor& ca = (*cloud_actor_map_)[id];
    if (ca.actor) removeActorFromRenderer(ca.actor, viewport);

    auto mapper = vtkSmartPointer<vtkDataSetMapper>::New();
    mapper->SetInputData(polydata);
    mapper->SetColorModeToDefault();
    mapper->SetScalarModeToUsePointData();
    mapper->ScalarVisibilityOn();

    ca.actor = vtkSmartPointer<vtkPVLODActor>::New();
    ca.actor->SetMapper(mapper);
    VtkRendering::BuildAndAttachLODMapper(ca.actor, polydata);
    addActorToRenderer(ca.actor, viewport);
    return true;
}

bool VtkVis::addSelectionHighlightSurface(vtkSmartPointer<vtkPolyData> polydata,
                                          const std::string& id,
                                          int viewport) {
    if (!polydata || polydata->GetNumberOfCells() == 0) return false;

    if (contains(id)) {
        removePointCloud(id, viewport);
    }

    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(polydata, actor);
    if (!actor) return false;

    auto* mapper = vtkDataSetMapper::SafeDownCast(actor->GetMapper());
    if (mapper) {
        mapper->ScalarVisibilityOff();
        mapper->SetResolveCoincidentTopologyToPolygonOffset();
        mapper->SetRelativeCoincidentTopologyPolygonOffsetParameters(-1, -1);
    }

    cvSelectionHighlighter::styleSelectionOverlayProperty(
            actor->GetProperty(),
            cvSelectionHighlighter::SelectionOverlaySurface);

    actor->SetPickable(0);
    addActorToRenderer(actor, viewport);
    (*cloud_actor_map_)[id].actor = actor;
    return true;
}

bool VtkVis::updatePointCloud(vtkSmartPointer<vtkPolyData> polydata,
                              const std::string& id) {
    auto it = cloud_actor_map_->find(id);
    if (it == cloud_actor_map_->end()) return false;

    auto actor = it->second.actor;
    if (!actor || !actor->GetMapper()) return false;

    actor->GetMapper()->SetInputDataObject(polydata);
    actor->GetMapper()->Update();
    VtkRendering::InvalidateLODMapper(actor);
    return true;
}

bool VtkVis::removePointCloud(const std::string& id, int viewport) {
    m_leafGeometryKey.erase(id);
    // Composite leaves: drop the block; when its group runs empty its actor
    // must leave the renderer too (grab it before the registry destroys it).
    if (m_compositeRegistry.containsLeaf(id)) {
        const std::string groupId = m_compositeRegistry.groupOfLeaf(id);
        vtkActor* doomedGroupActor = m_compositeRegistry.groupActor(groupId);
        std::string emptiedGroup;
        m_compositeRegistry.removeLeaf(id, &emptiedGroup);
        if (!emptiedGroup.empty() && doomedGroupActor) {
            removeActorFromRenderer(doomedGroupActor, viewport);
        }
    }

    auto it = cloud_actor_map_->find(id);
    if (it == cloud_actor_map_->end()) return false;
    if (it->second.actor) removeActorFromRenderer(it->second.actor, viewport);
    cloud_actor_map_->erase(it);
    return true;
}

bool VtkVis::removeShape(const std::string& id, int viewport) {
    auto it = shape_actor_map_->find(id);
    if (it == shape_actor_map_->end()) {
        auto cit = coordinate_actor_map_->find(id);
        if (cit == coordinate_actor_map_->end()) return false;
        if (cit->second) removeActorFromRenderer(cit->second, viewport);
        coordinate_actor_map_->erase(cit);
        return true;
    }
    if (it->second) removeActorFromRenderer(it->second, viewport);
    shape_actor_map_->erase(it);
    return true;
}

bool VtkVis::removePolygonMesh(const std::string& id, int viewport) {
    return removePointCloud(id, viewport);
}

bool VtkVis::setPointCloudRenderingProperties(int property,
                                              double val,
                                              const std::string& id,
                                              int viewport) {
    auto it = cloud_actor_map_->find(id);
    if (it == cloud_actor_map_->end()) return false;
    auto* actor = vtkActor::SafeDownCast(it->second.actor);
    if (!actor) return false;
    switch (property) {
        case PCL_VISUALIZER_POINT_SIZE:
            actor->GetProperty()->SetPointSize(static_cast<float>(val));
            break;
        case PCL_VISUALIZER_OPACITY:
            actor->GetProperty()->SetOpacity(val);
            break;
        case PCL_VISUALIZER_LINE_WIDTH:
            actor->GetProperty()->SetLineWidth(static_cast<float>(val));
            break;
        case PCL_VISUALIZER_REPRESENTATION:
            if (static_cast<int>(val) == PCL_VISUALIZER_REPRESENTATION_POINTS)
                actor->GetProperty()->SetRepresentationToPoints();
            else if (static_cast<int>(val) ==
                     PCL_VISUALIZER_REPRESENTATION_WIREFRAME)
                actor->GetProperty()->SetRepresentationToWireframe();
            else
                actor->GetProperty()->SetRepresentationToSurface();
            break;
        case PCL_VISUALIZER_SHADING:
            if (static_cast<int>(val) == PCL_VISUALIZER_SHADING_FLAT)
                actor->GetProperty()->SetInterpolationToFlat();
            else if (static_cast<int>(val) == PCL_VISUALIZER_SHADING_GOURAUD)
                actor->GetProperty()->SetInterpolationToGouraud();
            else
                actor->GetProperty()->SetInterpolationToPhong();
            break;
        default:
            break;
    }
    actor->Modified();
    return true;
}

bool VtkVis::getPointCloudRenderingProperties(int property,
                                              double& val,
                                              const std::string& id,
                                              int viewport) {
    auto it = cloud_actor_map_->find(id);
    if (it == cloud_actor_map_->end()) return false;
    auto* actor = vtkActor::SafeDownCast(it->second.actor);
    if (!actor) return false;
    switch (property) {
        case PCL_VISUALIZER_POINT_SIZE:
            val = actor->GetProperty()->GetPointSize();
            break;
        case PCL_VISUALIZER_OPACITY:
            val = actor->GetProperty()->GetOpacity();
            break;
        case PCL_VISUALIZER_LINE_WIDTH:
            val = actor->GetProperty()->GetLineWidth();
            break;
        default:
            return false;
    }
    return true;
}

bool VtkVis::setPointCloudRenderingProperties(int property,
                                              double v1,
                                              double v2,
                                              double v3,
                                              const std::string& id,
                                              int viewport) {
    auto it = cloud_actor_map_->find(id);
    if (it == cloud_actor_map_->end()) return false;
    auto* actor = vtkActor::SafeDownCast(it->second.actor);
    if (!actor) return false;
    if (property == PCL_VISUALIZER_COLOR) {
        actor->GetProperty()->SetColor(v1, v2, v3);
        actor->GetMapper()->ScalarVisibilityOff();
    }
    actor->Modified();
    return true;
}

bool VtkVis::setShapeRenderingProperties(int property,
                                         double val,
                                         const std::string& id,
                                         int viewport) {
    auto it = shape_actor_map_->find(id);
    if (it == shape_actor_map_->end()) return false;
    auto* actor = vtkActor::SafeDownCast(it->second.Get());
    if (!actor) return false;
    switch (property) {
        case PCL_VISUALIZER_OPACITY:
            actor->GetProperty()->SetOpacity(val);
            break;
        case PCL_VISUALIZER_LINE_WIDTH:
            actor->GetProperty()->SetLineWidth(static_cast<float>(val));
            break;
        case PCL_VISUALIZER_REPRESENTATION:
            if (static_cast<int>(val) == PCL_VISUALIZER_REPRESENTATION_POINTS)
                actor->GetProperty()->SetRepresentationToPoints();
            else if (static_cast<int>(val) ==
                     PCL_VISUALIZER_REPRESENTATION_WIREFRAME)
                actor->GetProperty()->SetRepresentationToWireframe();
            else
                actor->GetProperty()->SetRepresentationToSurface();
            break;
        case PCL_VISUALIZER_SHADING:
            if (static_cast<int>(val) == PCL_VISUALIZER_SHADING_FLAT)
                actor->GetProperty()->SetInterpolationToFlat();
            else if (static_cast<int>(val) == PCL_VISUALIZER_SHADING_GOURAUD)
                actor->GetProperty()->SetInterpolationToGouraud();
            else
                actor->GetProperty()->SetInterpolationToPhong();
            break;
        default:
            break;
    }
    actor->Modified();
    return true;
}

bool VtkVis::setShapeRenderingProperties(int property,
                                         double v1,
                                         double v2,
                                         double v3,
                                         const std::string& id,
                                         int viewport) {
    auto it = shape_actor_map_->find(id);
    if (it == shape_actor_map_->end()) return false;
    auto* actor = vtkActor::SafeDownCast(it->second.Get());
    if (!actor) return false;
    if (property == PCL_VISUALIZER_COLOR) {
        actor->GetProperty()->SetColor(v1, v2, v3);
    }
    actor->Modified();
    return true;
}

void VtkVis::createViewPort(
        double xmin, double ymin, double xmax, double ymax, int& viewport) {
    auto ren = vtkSmartPointer<vtkRenderer>::New();
    ren->SetViewport(xmin, ymin, xmax, ymax);
    ren->SetBackground(0, 0, 0);
    rens_->AddItem(ren);
    win_->AddRenderer(ren);
    viewport = static_cast<int>(rens_->GetNumberOfItems()) - 1;
}

void VtkVis::resetCameraViewpoint(const std::string& id) {
    auto it = cloud_actor_map_->find(id);
    if (it != cloud_actor_map_->end() && it->second.viewpoint_transformation) {
        auto* ren = getCurrentRenderer();
        if (!ren) return;
        auto cam = ren->GetActiveCamera();
        cam->SetPosition(0, 0, 0);
        cam->SetFocalPoint(0, 0, 1);
        cam->SetViewUp(0, -1, 0);
        cam->ApplyTransform(static_cast<vtkTransform*>(
                vtkTransform::New()->GetLinearInverse()));
    }
    resetCamera();
}

void VtkVis::setCameraPosition(double pos_x,
                               double pos_y,
                               double pos_z,
                               double view_x,
                               double view_y,
                               double view_z,
                               double up_x,
                               double up_y,
                               double up_z,
                               int viewport) {
    auto* ren = getCurrentRenderer(viewport);
    if (!ren) return;
    auto cam = ren->GetActiveCamera();
    cam->SetPosition(pos_x, pos_y, pos_z);
    cam->SetFocalPoint(view_x, view_y, view_z);
    cam->SetViewUp(up_x, up_y, up_z);
    ren->ResetCameraClippingRange();
}

void VtkVis::setCameraPosition(double pos_x,
                               double pos_y,
                               double pos_z,
                               double up_x,
                               double up_y,
                               double up_z,
                               int viewport) {
    auto* ren = getCurrentRenderer(viewport);
    if (!ren) return;
    auto cam = ren->GetActiveCamera();
    cam->SetPosition(pos_x, pos_y, pos_z);
    cam->SetViewUp(up_x, up_y, up_z);
    ren->ResetCameraClippingRange();
}

void VtkVis::setCameraClipDistances(double znear, double zfar, int viewport) {
    auto* ren = getCurrentRenderer(viewport);
    if (!ren) return;
    ren->GetActiveCamera()->SetClippingRange(znear, zfar);
}

void VtkVis::setCameraFieldOfView(double fovy, int viewport) {
    auto* ren = getCurrentRenderer(viewport);
    if (!ren) return;
    ren->GetActiveCamera()->SetViewAngle(fovy);
}

void VtkVis::setFullScreen(bool mode) { win_->SetFullScreen(mode ? 1 : 0); }

void VtkVis::saveScreenshot(const std::string& file) {
    auto filter = vtkSmartPointer<vtkWindowToImageFilter>::New();
    filter->SetInput(win_);
    filter->Update();
    auto writer = vtkSmartPointer<vtkPNGWriter>::New();
    writer->SetFileName(file.c_str());
    writer->SetInputConnection(filter->GetOutputPort());
    writer->Write();
}

void VtkVis::saveCameraParameters(const std::string& /*file*/) {
    // Stub - camera parameters can be saved via getCamera()
}

void VtkVis::loadCameraParameters(const std::string& /*file*/) {
    // Stub
}

void VtkVis::setUseVbos(bool /*use_vbos*/) {
    // VBOs are the default in modern VTK - no-op
}

void VtkVis::setLookUpTableID(const std::string& /*id*/) {
    // Stub
}

void VtkVis::setBackgroundColor(double r, double g, double b, int viewport) {
    rens_->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = rens_->GetNextItem())) {
        if (viewport == 0 || viewport == i) {
            renderer->SetBackground(r, g, b);
        }
        ++i;
    }
}

void VtkVis::setBackgroundColor(double r1,
                                double g1,
                                double b1,
                                double r2,
                                double g2,
                                double b2,
                                bool gradient,
                                int viewport) {
    rens_->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = rens_->GetNextItem())) {
        if (viewport == 0 || viewport == i) {
            renderer->SetBackground(r1, g1, b1);
            renderer->SetBackground2(r2, g2, b2);
            renderer->SetGradientBackground(gradient);
        }
        ++i;
    }
}

void VtkVis::resetCamera() {
    rens_->InitTraversal();
    vtkRenderer* renderer = nullptr;
    while ((renderer = rens_->GetNextItem())) {
        renderer->ResetCamera();
    }
}

// Helper: add a point cloud polydata to the renderer and cloud_actor_map_.
static bool AddPointCloudPolyData(vtkSmartPointer<vtkPolyData> polydata,
                                  const std::string& id,
                                  int viewport,
                                  Visualization::VtkVis* vis,
                                  VtkRendering::CloudActorMapPtr cloud_map) {
    if (!polydata) return false;
    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(polydata, actor);
    vis->addActorToRenderer(actor, viewport);
    VtkRendering::CloudActor& ca = (*cloud_map)[id];
    ca.actor = actor;
    ca.cells = polydata->GetVerts() ? polydata->GetVerts()->GetData() : nullptr;
    return true;
}

static bool UpdatePointCloudPolyData(vtkSmartPointer<vtkPolyData> polydata,
                                     const std::string& id,
                                     VtkRendering::CloudActorMapPtr cloud_map) {
    auto it = cloud_map->find(id);
    if (it == cloud_map->end()) return false;
    // CreateActorFromVTKDataSet uses vtkDataSetMapper, not vtkPolyDataMapper.
    // Use the vtkAlgorithm API (SetInputDataObject) which works for both.
    vtkMapper* mapper = it->second.actor->GetMapper();
    if (!mapper) return false;
    // Same-input skip: retained shared-template actors (normal arrows) are
    // re-fed the identical cached polydata on every redraw; Modified() here
    // would invalidate their VBO each frame for no geometry change.
    if (mapper->GetInputDataObject(0, 0) == polydata) return true;
    mapper->SetInputDataObject(polydata);
    if (polydata->GetPointData()->GetScalars()) {
        double minmax[2];
        polydata->GetPointData()->GetScalars()->GetRange(minmax);
        mapper->SetScalarRange(minmax);
        mapper->ScalarVisibilityOn();
    }
    mapper->Update();
    it->second.actor->Modified();
    if (it->second.actor) {
        VtkRendering::InvalidateLODMapper(it->second.actor);
    }
    return true;
}

static bool AddPolygonMeshPolyData(vtkSmartPointer<vtkPolyData> polydata,
                                   const std::string& id,
                                   int viewport,
                                   Visualization::VtkVis* vis,
                                   VtkRendering::CloudActorMapPtr cloud_map) {
    if (!polydata) return false;
    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(polydata, actor);
    actor->GetProperty()->SetRepresentationToSurface();
    actor->GetProperty()->SetBackfaceCulling(false);
    actor->GetProperty()->SetFrontfaceCulling(false);
    vis->addActorToRenderer(actor, viewport);
    VtkRendering::CloudActor& ca = (*cloud_map)[id];
    ca.actor = actor;
    return true;
}

/********************************Draw Entities*********************************/
void VtkVis::drawPointCloud(const CC_DRAW_CONTEXT& context,
                            ccPointCloud* cloud,
                            bool lightweight) {
    // Bottleneck probe: the first conversion of a multi-million-point cloud
    // dominates massive-model loading; aggregate probe, no per-point logs.
    const auto t0pc = std::chrono::steady_clock::now();
    if (!cloud || cloud->size() == 0) return;

    const std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;

    bool show_sf = context.drawParam.showSF && cloud->hasScalarFields() &&
                   cloud->getCurrentDisplayedScalarFieldIndex() >= 0;
    bool show_colors = context.drawParam.showColors || show_sf;

    vtkSmartPointer<vtkPolyData> polydata;
    if (show_colors) {
        polydata = Converters::Cc2Vtk::PointCloudToPolyData(
                cloud, true, cloud->hasNormals(), show_sf, true, lightweight);
    } else {
        polydata = Converters::Cc2Vtk::PointCloudToPolyData(
                cloud, false, cloud->hasNormals(), false, true, lightweight);
        if (polydata) {
            // Apply default color as scalars
            auto nc = polydata->GetNumberOfPoints();
            auto colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
            colors->SetNumberOfComponents(3);
            colors->SetNumberOfTuples(nc);
            ecvColor::Rgbub col = context.pointsDefaultCol;
            for (vtkIdType i = 0; i < nc; ++i) {
                unsigned char c[3] = {col.r, col.g, col.b};
                colors->SetTypedTuple(i, c);
            }
            polydata->GetPointData()->SetScalars(colors);
        }
    }

    if (!polydata) return;

    if (!UpdatePointCloudPolyData(polydata, viewID, cloud_actor_map_)) {
        AddPointCloudPolyData(polydata, viewID, viewport, this,
                              cloud_actor_map_);
        vtkActor* actor = getActorById(viewID);
        if (actor) applyLightPropertiesToActor(actor, viewID);
    }

    updateShadingMode(context, cloud);

    const double pcMs = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0pc)
                                .count();
    if (pcMs > 200.0 && CVLog::diagnosticsEnabled()) {
        CVLog::Print("[draw] point cloud '%s' (%zu pts) drew in %.1f ms",
                     cloud->getName().toLatin1().constData(),
                     static_cast<size_t>(cloud->size()), pcMs);
    }
}

namespace {

// Threshold mirrors qMeshIO's leaf-merge group size so both paths agree on
// what "many parts" means; below it a handful of actors is cheaper than the
// aggregation bookkeeping.
constexpr size_t kMinLeavesForComposite = 8;

size_t CountLeafMeshes(const ccHObject& container, size_t limit) {
    size_t count = 0;
    for (unsigned i = 0; i < container.getChildrenNumber() && count < limit;
         ++i) {
        const ccHObject* child = container.getChild(i);
        if (!child) continue;
        if (child->isA(CV_TYPES::MESH)) {
            ++count;
        } else {
            count += CountLeafMeshes(*child, limit - count);
        }
    }
    return count;
}

// Camera-sensor counterpart of CountLeafMeshes: counts CAMERA_SENSOR
// descendants of a container (recursing through non-sensor children so
// nested groups aggregate too).
size_t CountLeafCameras(ccHObject* container) {
    if (!container) return 0;
    size_t count = 0;
    for (unsigned int i = 0; i < container->getChildrenNumber(); ++i) {
        ccHObject* child = container->getChild(i);
        if (!child) continue;
        if (child->isA(CV_TYPES::CAMERA_SENSOR)) {
            ++count;
        } else {
            count += CountLeafCameras(child);
        }
    }
    return count;
}

// Line-family counterpart of CountLeafCameras: counts POLY_LINE and
// LINESET leaves of a container (recursing through non-line children so
// nested groups aggregate too).
size_t CountLeafLines(ccHObject* container) {
    if (!container) return 0;
    size_t count = 0;
    for (unsigned int i = 0; i < container->getChildrenNumber(); ++i) {
        ccHObject* child = container->getChild(i);
        if (!child) continue;
        if (child->isA(CV_TYPES::POLY_LINE) || child->isA(CV_TYPES::LINESET)) {
            ++count;
        } else {
            count += CountLeafLines(child);
        }
    }
    return count;
}

bool CompositeMeshEligible(ccGenericMesh* mesh) {
    // Material/texture/scalar-coloring driven rendering has no per-block
    // equivalent in VTK composite display attributes: keep those parts on
    // dedicated actors.
    if (mesh->hasMaterials() && mesh->materialsShown()) return false;
    if (mesh->hasDisplayedScalarField() && mesh->sfShown()) return false;
    return true;
}

// Camera-facing normal shading for meshes flagged with
// kUnorientedNormalsMetaData. VTK's fragment shader flips the interpolated
// normal when the fragment is back-facing, and back-facing is decided by the
// triangle's SCREEN-SPACE WINDING — on a winding-mixed mesh that flip is
// uncorrelated with the attribute normal's own hemisphere, so adjacent
// patches shade inconsistently (inverted-shading cracks). The replacement
// keys the flip on the view vector instead: the normal flips only where it
// crosses the view plane, where lighting vanishes anyway — the same seam-free
// semantics the trellis-ggml viewer applies to its unoriented meshes.
// Depends on lights being present (LastLightComplexity > 0), which is what
// declares vertexVCVSOutput in the fragment shader; this viewer always
// carries a light kit. Idempotent; the disable path removes the replacement.
// VTK compatibility: the whole mechanism needs vtkShaderProperty +
// vtkActor::GetShaderProperty (VTK >= 9.0); on 8.x (possible through
// USE_SYSTEM_VTK) the helper compiles to a no-op and flagged meshes keep the
// stock two-sided flip. The anchor string was verified character-identical
// against the stock vtkOpenGLPolyDataMapper::ReplaceShaderNormal
// point-normal flip in 9.1.0 (source build), 9.2.6 (conda via pcl), 9.3.1
// (prebuilt archive) and 9.4.0; BuildShaders applies post replacements
// (replaceFirst=false) after the built-in replacements in all of them.
// Re-verify with `grep "gl_FrontFacing == false" vtkOpenGLPolyDataMapper.cxx`
// when adopting a new VTK release.
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 0, 0)
// Match ccGenericMesh's 0x55/0xaa polygon mask in framebuffer pixels.
// Coverage and opacity are independent; discarded fragments write no depth.
void ApplyPolygonStippling(vtkActor* actor, bool enabled) {
    auto* sp =
            vtkOpenGLShaderProperty::SafeDownCast(actor->GetShaderProperty());
    if (!sp) return;
    static const std::string anchor = "//VTK::Depth::Impl";
    vtkShader::ReplacementSpec spec;
    spec.ShaderType = vtkShader::Fragment;
    spec.OriginalValue = anchor;
    spec.ReplaceFirst = true;
    const bool present = sp->GetAllShaderReplacements().count(spec) != 0;
    if (enabled == present) return;
    if (enabled) {
        sp->AddFragmentShaderReplacement(
                anchor, true,
                anchor + "\nif (mod(floor(gl_FragCoord.x) + "
                         "floor(gl_FragCoord.y), 2.0) > 0.5) { discard; }\n",
                false);
    } else {
        sp->ClearFragmentShaderReplacement(anchor, true);
    }
}

void ApplyUnorientedNormalsShading(vtkActor* actor, bool enable) {
    if (!actor) return;
    auto* sp =
            vtkOpenGLShaderProperty::SafeDownCast(actor->GetShaderProperty());
    if (!sp) return;
    // Exact string vtkOpenGLPolyDataMapper::ReplaceShaderNormal inserts for
    // point-normal meshes (all three occurrences share it; our meshes hit
    // the point-normal path).
    static const std::string kWindingFlip =
            "if (gl_FrontFacing == false) { normalVCVSOutput = "
            "-normalVCVSOutput; }";
    static const std::string kCameraFacingFlip =
            "if (dot(normalVCVSOutput, -normalize(vertexVCVSOutput.xyz)) < 0.0)"
            " { normalVCVSOutput = -normalVCVSOutput; }";
    if (enable) {
        sp->AddFragmentShaderReplacement(kWindingFlip, /*replaceFirst=*/false,
                                         kCameraFacingFlip,
                                         /*replaceAll=*/true);
    } else {
        sp->ClearFragmentShaderReplacement(kWindingFlip,
                                           /*replaceFirst=*/false);
    }
}
#else  // VTK < 9.0: no vtkShaderProperty on the actor; keep the stock flip.
void ApplyPolygonStippling(vtkActor*, bool) {}
void ApplyUnorientedNormalsShading(vtkActor*, bool) {}
#endif

}  // namespace

void VtkVis::drawMesh(const CC_DRAW_CONTEXT& context, ccGenericMesh* mesh) {
    if (!mesh) return;
    const auto t0 = std::chrono::steady_clock::now();

    std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;

    ccPointCloud* pc = ccHObjectCaster::ToPointCloud(
            const_cast<ccGenericPointCloud*>(mesh->getAssociatedCloud()));
    if (!pc) return;

    // Reconciliation signature: every input that MeshToPolyData consumes,
    // collected with O(1) getters BEFORE the conversion so unchanged leaves
    // skip the conversion entirely. Normals/colors/SF/materials toggles and
    // SF range edits all change the signature; the old mesh-pointer-only
    // key left those property changes silently unapplied.
    const ccScalarField* dispSF = pc->getCurrentDisplayedScalarField();
    CompositeLeafKey key;
    key.mesh = mesh;
    key.triCount = mesh->size();
    key.sfShown = mesh->hasDisplayedScalarField() && mesh->sfShown();
    key.colorsShown = mesh->hasColors() && mesh->colorsShown();
    key.hasNormalsExport = mesh->hasTriNormals() || mesh->hasNormals();
    key.hasMaterials = mesh->hasMaterials();
    key.displayedSF = dispSF;
    key.sfGreyNaN = dispSF ? dispSF->areNaNValuesShownInGrey() : false;
    key.visCount = pc->getTheVisibilityArray().size();
    if (dispSF) {
        key.sfStart = dispSF->displayRange().start();
        key.sfStop = dispSF->displayRange().stop();
    }

    // ParaView-style composite aggregation: massive same-material import
    // groups render as blocks of ONE actor so the frame loop stays O(1) per
    // group. Data layer (DB tree, selection, export) is untouched; textured
    // or material-driven parts keep their dedicated actors because VTK
    // composite display attributes carry no per-block texture. The container
    // leaf count is cached: recomputing it per drawMesh call made first draws
    // O(N^2) over the whole import group.
    const ccHObject* container = mesh->getParent();
    // Facet polygons live below their private contour-vertex cloud. Only
    // the facet's own polygon may join the sibling-facet family; auxiliary
    // meshes and shared normal-arrow templates keep their existing owner.
    const auto* facet = ccFacet::FromComponent(mesh);
    const bool facetPolygon = facet && facet->getPolygon() == mesh;
    if (facetPolygon) container = facet->getParent();
    // NOTE: visFiltering must NOT gate aggregation here — VtkDisplayTools
    // sets it on every standard mesh draw, which silently disabled the whole
    // composite path and left 287 individual actors in the renderer.
    // VTK version guard: the composite pipeline needs VTK >= 9 (see
    // compositeRenderingSupported); older VTK renders all-dedicated with
    // identical visuals.
    const bool compositeOK = compositeRenderingSupported();
    // Per-entity appearance states WITHOUT a per-block equivalent in VTK
    // composite attributes require a DEDICATED actor: representation
    // (wireframe/points), normals-driven interpolation (normals off = flat),
    // the gaussian-splat mapper swap and the camera-facing
    // shading for unoriented-normal meshes (a shader-property swap lives on
    // the actor — a composite group actor is shared by every block).
    // Evaluating them HERE in the gate — which re-runs on stable state every
    // pass — keeps styled leaves dedicated and un-styled ones aggregated,
    // without any evict/re-aggregate oscillation.
    // Per-view normals resolution: the gate must agree with the shading the
    // draw pass applies. ecvMesh::draw resolves showNorms through the
    // per-view ecvViewRepresentation override (context.display); consulting
    // only the global entity state here made a leaf aggregate into the
    // smooth group in a view whose rep requested normals-off (flat), so the
    // dedicated/aggregate split diverged between windows.
    bool normalsShownForView = mesh->normalsShown();
    if (context.display) {
        auto* viewRep = ecvRepresentationManager::instance().getRepresentation(
                mesh, context.display);
        if (viewRep && viewRep->properties().showNormals.has_value()) {
            normalsShownForView = viewRep->effectiveShowNormals();
        }
    }
    const bool unorientedNormals =
            mesh->hasMetaData(kUnorientedNormalsMetaData);
    const bool smoothFacet = mesh->hasNormals() && normalsShownForView;
    const bool needsDedicatedActor =
            context.meshRenderingMode !=
                    MESH_RENDERING_MODE::ECV_SURFACE_MODE ||
            mesh->pointGaussianEnabled() ||
            (mesh->stipplingEnabled() && !facetPolygon) ||
            (facetPolygon &&
             (context.opacity < 1.0 || context.hasGLTransAccum)) ||
            (mesh->hasNormals() && !normalsShownForView && !facetPolygon) ||
            unorientedNormals ||
            // GL-trans meshes have no per-block transform equivalent: the
            // actor's SetUserTransform (idempotent per-leaf) is the only
            // correct carrier — an aggregated block would need an
            // incremental bake that composes on every pass and flies away.
            mesh->isGLTransEnabled();
    size_t containerLeafCount = 0;
    if (compositeOK && container && !needsDedicatedActor &&
        !m_objectLightIntensity.count(viewID) && CompositeMeshEligible(mesh)) {
        if (context.drawingFlags & CC_DRAW_MESH_SYNC) {
            auto [entry, inserted] =
                    m_containerLeafCountCache.try_emplace(container, 0);
            if (inserted)
                entry->second =
                        CountLeafMeshes(*container, kMinLeavesForComposite);
            containerLeafCount = entry->second;
        } else {
            containerLeafCount =
                    CountLeafMeshes(*container, kMinLeavesForComposite);
        }
    }

    if (containerLeafCount < kMinLeavesForComposite &&
        m_compositeRegistry.containsLeaf(viewID)) {
        removeFromComposite(viewID, viewport);
    }
    if (containerLeafCount >= kMinLeavesForComposite) {
        std::string groupId =
                container ? CVTools::FromQString(container->getViewId())
                          : viewID;
        if (facetPolygon) {
            // Block colors also tint specular in VTK. Keep the dedicated
            // material exactly by grouping uniform-color facets by RGB and
            // using the actor color, leaving its specular color independent.
            const auto& c = context.defaultMeshColor;
            groupId += mesh->stipplingEnabled() ? "#facet-stipple-"
                                                : "#facet-solid-";
            groupId += std::to_string((unsigned(c.r) << 16) |
                                      (unsigned(c.g) << 8) | unsigned(c.b));
            groupId += smoothFacet ? "-smooth" : "-flat";
        }
        // Same-source skip FIRST: the polydata conversion below is the
        // expensive step (~5ms per leaf); re-registering unchanged blocks
        // would also trigger a full composite VBO rebuild. The signature key
        // already covers every display-state input, and real data changes
        // arm the entity's redraw flag (redrawCCObject etc.), so a pass-level
        // forceRedraw no longer bypasses the skip here — property edits like
        // scalar-field range changes used to re-convert all aggregated
        // leaves per slider tick.
        auto srcIt = m_leafGeometryKey.find(viewID);
        if (m_compositeRegistry.containsLeaf(viewID) &&
            m_compositeRegistry.groupOfLeaf(viewID) == groupId &&
            srcIt != m_leafGeometryKey.end() && srcIt->second == key &&
            !mesh->isRedraw()) {
            return;
        }

        auto polydata = Converters::Cc2Vtk::MeshToPolyData(pc, mesh);
        if (!polydata) return;

        if (m_compositeRegistry.containsLeaf(viewID) &&
            m_compositeRegistry.groupOfLeaf(viewID) != groupId) {
            removeFromComposite(viewID, viewport);
        }

        // Normal-less block hygiene: the group actor carries ONE
        // interpolation mode shared by ALL blocks, so every block must
        // present normals. A leaf without normal data gets per-point FACE
        // normals (SplittingOn splits vertices at face borders), which
        // renders exactly like the dedicated Flat actor it would otherwise
        // require — without letting this leaf's missing data flatten (or be
        // flattened by) its smooth siblings on every re-block.
        if (!polydata->GetPointData()->GetNormals()) {
            vtkNew<vtkPolyDataNormals> normalGen;
            normalGen->SetInputData(polydata);
            normalGen->ComputePointNormalsOn();
            normalGen->ComputeCellNormalsOff();
            normalGen->SplittingOn();
            normalGen->ConsistencyOn();
            normalGen->Update();
            polydata = normalGen->GetOutput();
        }

        // A colorless block (Color source = None) among vertex-colored
        // sibling blocks breaks the group mapper's scalar coloring — the
        // reported "RGB -> None renders wrong until an axes-grid toggle
        // forced a rebuild". Pin the per-block color to the same default
        // mesh color the dedicated-actor sync would apply; colored blocks
        // follow their vertex colors instead.
        if (!facetPolygon && !polydata->GetPointData()->GetScalars()) {
            const ecvColor::Rgbf defaultColor =
                    ecvTools::TransFormRGB(context.defaultMeshColor);
            const double pinned[3] = {defaultColor.r, defaultColor.g,
                                      defaultColor.b};
            m_compositeRegistry.setLeafColor(viewID, pinned);
            if (CVLog::diagnosticsEnabled()) {
                CVLog::Print(
                        "[color-chain] leaf '%s' block pin (%.2f, %.2f, %.2f)",
                        viewID.c_str(), pinned[0], pinned[1], pinned[2]);
            }
        } else {
            m_compositeRegistry.setLeafColor(viewID, nullptr);
            if (CVLog::diagnosticsEnabled()) {
                CVLog::Print(
                        "[color-chain] leaf '%s' block pin cleared "
                        "(vertex colors present)",
                        viewID.c_str());
            }
        }

        // Re-aggregating a previously dedicated leaf (representation reverted
        // to surface, light override cleared): drop the stale dedicated
        // actor, otherwise it double-renders next to its block.
        if (contains(viewID)) {
            removeMesh(viewID, viewport);
        }

        m_leafGeometryKey[viewID] = key;
        // Register the leaf's source object: the wrapper's firstShow-gated
        // setCurrentSourceObject never fires for aggregated leaves, leaving
        // per-entity features (data axes grid bounds, property lookups)
        // unable to resolve the entity. setCurrentSourceObject is a cheap
        // map write here (its scalar-field sync early-returns because a
        // composite leaf owns no entry in the actor maps).
        setCurrentSourceObject(mesh, viewID);
        const bool groupNew = !m_compositeRegistry.hasGroup(groupId);
        m_compositeRegistry.setLeafBlock(viewID, groupId, polydata);
        if (vtkActor* groupActor = m_compositeRegistry.groupActor(groupId)) {
            if (groupNew) {
                addActorToRenderer(groupActor, viewport);
            }
            // Interpolation unification: the group actor is ALWAYS Gouraud.
            // Every block now carries normals (face normals are generated
            // above for normal-less leaves), so one smooth group renders
            // smooth leaves smooth AND normal-less leaves faceted. The
            // previous "flatten the whole group when THIS leaf lacks
            // normals" write let any re-blocked leaf stamp Flat onto every
            // smooth sibling — the recurring "Normals toggle shows no/stale
            // effect" symptom. ensureGroup defaults to Flat; the first
            // (re)block below upgrades the group to Gouraud.
            groupActor->GetProperty()->SetInterpolation(
                    facetPolygon && !smoothFacet ? VTK_FLAT : VTK_GOURAUD);
            // Group-level lighting is an actor property baked from the
            // resolved intensity at apply time: re-apply after every
            // (re)block so per-object overrides survive block replacement.
            if (facetPolygon && groupNew && container) {
                auto light = m_objectLightIntensity.find(
                        container->getViewId().toStdString());
                if (light != m_objectLightIntensity.end())
                    m_objectLightIntensity[groupId] = light->second;
            }
            applyLightPropertiesToActor(groupActor, groupId);
            if (facetPolygon) {
                const auto color =
                        ecvTools::TransFormRGB(context.defaultMeshColor);
                groupActor->GetProperty()->SetColor(color.r, color.g, color.b);
                ApplyPolygonStippling(groupActor, mesh->stipplingEnabled());
            }
        }
        if (groupNew && CVLog::diagnosticsEnabled()) {
            CVLog::Print(
                    "[composite] group '%s' aggregated %zu leaves in %.1f ms",
                    groupId.c_str(), containerLeafCount,
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count());
        } else {
            // Redraw of an already-aggregated leaf: flags VBO rebuilds of the
            // whole composite mapper (selection-triggered redraws pay this).
            const double redrawMs =
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
            if (redrawMs > 50.0 && CVLog::diagnosticsEnabled()) {
                CVLog::Print("[composite] leaf '%s' re-blocked in %.1f ms",
                             viewID.c_str(), redrawMs);
            }
        }
        return;
    }

    // Shared-template reuse: fixed-ID colorless templates (the unit normal
    // arrow symbols drawn once per facet/plane) carry identical geometry
    // for every instance, so convert ONCE and share the polydata across
    // all N actors — per-instance pose/color live on the actor, never in
    // the geometry. O(1) conversion for N facets instead of O(N).
    vtkSmartPointer<vtkPolyData> polydata;
    const bool isTemplate = mesh->isFixedId() && !facetPolygon &&
                            !mesh->colorsShown() && !mesh->sfShown() &&
                            !(mesh->hasMaterials() && mesh->materialsShown());
    if (isTemplate) {
        auto it = m_templatePolyDataCache.find(mesh);
        if (it != m_templatePolyDataCache.end()) {
            polydata = it->second;
        }
    }
    if (!polydata) {
        polydata = Converters::Cc2Vtk::MeshToPolyData(pc, mesh);
        if (!polydata) return;
        if (isTemplate) {
            m_templatePolyDataCache[mesh] = polydata;
        }
    }

    if (facetPolygon && !mesh->isFixedId()) {
        setCurrentSourceObject(mesh, viewID);
    }

    // Per-entity leaves evicted by the aggregation gate (wireframe/points,
    // normals-off, gaussian, stippling) build their dedicated actor HERE.
    // A scalars-less polydata (Color = None) would render with the VTK
    // default white — the same "green turns gray" bug the light-intensity
    // eviction had — so pin the default display color on the fresh actor.
    const bool colorlessLeaf =
            !polydata->GetPointData()->GetScalars() &&
            !(mesh->hasMaterials() && mesh->materialsShown());

    if (context.visFiltering) {
        if (contains(viewID)) removeMesh(viewID, viewport);
        AddPolygonMeshPolyData(polydata, viewID, viewport, this,
                               cloud_actor_map_);
        vtkActor* actor = getActorById(viewID);
        if (actor) {
            applyLightPropertiesToActor(actor, viewID);
            if (colorlessLeaf) {
                const ecvColor::Rgbf& def =
                        m_ownerDisplay
                                ? m_ownerDisplay->getDisplayParameters()
                                          .meshFrontDiff
                                : ecvColor::Rgbf(
                                          ecvColor::defaultMeshFrontDiff);
                actor->GetProperty()->SetColor(def.r, def.g, def.b);
                if (vtkMapper* mapper = actor->GetMapper()) {
                    mapper->ScalarVisibilityOff();
                }
            }
            if (CVLog::diagnosticsEnabled()) {
                double c[3] = {0, 0, 0};
                actor->GetProperty()->GetColor(c);
                CVLog::Print(
                        "[color-chain] dedicated actor '%s' built "
                        "(visFiltering path) color=(%.2f, %.2f, %.2f)",
                        viewID.c_str(), c[0], c[1], c[2]);
            }
        }
    } else {
        if (!UpdatePointCloudPolyData(polydata, viewID, cloud_actor_map_)) {
            AddPolygonMeshPolyData(polydata, viewID, viewport, this,
                                   cloud_actor_map_);
            vtkActor* actor = getActorById(viewID);
            if (actor) {
                applyLightPropertiesToActor(actor, viewID);
                if (colorlessLeaf) {
                    const ecvColor::Rgbf& def =
                            m_ownerDisplay
                                    ? m_ownerDisplay->getDisplayParameters()
                                              .meshFrontDiff
                                    : ecvColor::Rgbf(
                                              ecvColor::defaultMeshFrontDiff);
                    actor->GetProperty()->SetColor(def.r, def.g, def.b);
                    if (vtkMapper* mapper = actor->GetMapper()) {
                        mapper->ScalarVisibilityOff();
                    }
                }
            }
            if (CVLog::diagnosticsEnabled()) {
                double c[3] = {0, 0, 0};
                actor->GetProperty()->GetColor(c);
                CVLog::Print(
                        "[color-chain] dedicated actor '%s' built "
                        "(update path) color=(%.2f, %.2f, %.2f)",
                        viewID.c_str(), c[0], c[1], c[2]);
            }
        }
    }

    if (contains(viewID)) {
        setMeshOpacity(context.opacity, viewID, viewport);
        // Unoriented-normal meshes shade with per-fragment camera-facing
        // normals (see ApplyUnorientedNormalsShading); the metadata flag
        // routes them through the dedicated path above. The disable branch
        // clears the replacement so an actor re-drawn from a mesh whose flag
        // is gone returns to the stock VTK shading.
        if (vtkActor* actor = getActorById(viewID)) {
            ApplyUnorientedNormalsShading(actor, unorientedNormals);
        }
    }

    updateShadingMode(context, pc);
}

void VtkVis::drawPolyline(const CC_DRAW_CONTEXT& context,
                          ccPolyline* polyline,
                          bool closed) {
    std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;

    // Line-family aggregation FIRST (same contract as aggregateCamera
    // Sensor): many-line scenes render as blocks of ONE group actor per
    // (container, line width). Small containers, 2D-mode lines and lines
    // with per-entity state without a per-block equivalent fall through to
    // the dedicated-actor path below.
    if (polyline && aggregateLineEntity(context, polyline, viewID, viewport)) {
        return;
    }

    Eigen::Vector3d polygonColor =
            ecvColor::Rgb::ToEigen(context.defaultPolylineColor);

    removeShape(viewID);

    auto polydata = Converters::Cc2Vtk::PolylineToPolyData(polyline);
    if (!polydata) {
        CVLog::Warning("[drawPolyline] '%s' PolylineToPolyData returned null!",
                       viewID.c_str());
        return;
    }

    addPolyline(polydata, polygonColor.x(), polygonColor.y(), polygonColor.z(),
                context.defaultLineWidth, viewID, viewport);
    setShapeOpacity(context.opacity, viewID, viewport);
}

bool VtkVis::aggregateCameraSensor(const CC_DRAW_CONTEXT& context,
                                   const ccSensor* sensor,
                                   const std::string& viewID,
                                   int viewport) {
    // Replay channel switch: dedicated actors only (see the setter doc —
    // per-frame replay visibility rides the boolean actor channel that
    // point clouds prove every tick, not per-block attributes).
    if (m_sensorAggregationSuspended) {
        if (CVLog::diagnosticsEnabled()) {
            CVLog::Print("[agg] '%s' SKIP suspended", viewID.c_str());
        }
        return false;
    }
    // Same VTK version guard as the mesh aggregation.
    if (!compositeRenderingSupported()) return false;
    // Per-entity light overrides have no per-block equivalent (the group
    // carries ONE material): keep such cameras on dedicated actors.
    if (m_objectLightIntensity.count(viewID)) {
        if (m_compositeRegistry.containsLeaf(viewID)) {
            removeFromComposite(viewID, viewport);
        }
        return false;
    }
    if (!sensor || !sensor->isA(CV_TYPES::CAMERA_SENSOR)) return false;
    const auto* camera = dynamic_cast<const ccCameraSensor*>(sensor);
    if (!camera) return false;
    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print("[agg] '%s' enter containsLeaf=%d geomKey=%zu",
                     viewID.c_str(),
                     m_compositeRegistry.containsLeaf(viewID) ? 1 : 0,
                     m_leafGeometryKey.count(viewID));
    }

    // Eligibility: the container must hold enough cameras for the
    // aggregation bookkeeping to pay off (same threshold as meshes).
    // Only POSITIVE counts are cached: streaming scenarios (LingbotMap adds
    // cameras frame by frame) grow a below-threshold container past the
    // threshold, and a cached negative count would pin it dedicated forever.
    // Re-counting is cheap exactly while the container is small.
    const ccHObject* container = camera->getParent();
    if (!container) return false;
    auto cit = m_containerSensorCountCache.find(container);
    if (cit != m_containerSensorCountCache.end()) {
        if (cit->second < kMinLeavesForComposite) return false;
    } else {
        const size_t camCount =
                CountLeafCameras(const_cast<ccHObject*>(container));
        if (camCount < kMinLeavesForComposite) return false;
        m_containerSensorCountCache.emplace(container, camCount);
    }

    const float lineWidth = static_cast<float>(context.currentLineWidth);
    const ecvColor::Rgb& frameCol = context.defaultPolylineColor;
    const ecvColor::Rgb& planeCol = context.defaultMeshColor;
    const unsigned framePacked = (unsigned(frameCol.r) << 16) |
                                 (unsigned(frameCol.g) << 8) |
                                 unsigned(frameCol.b);
    const unsigned planePacked = (unsigned(planeCol.r) << 16) |
                                 (unsigned(planeCol.g) << 8) |
                                 unsigned(planeCol.b);

    // Line width has no per-block equivalent in VTK composite attributes:
    // group cameras per resolved width (1 plain / 2 with frustum lines) so
    // the single group-actor property always matches every member block.
    const std::string groupId = CVTools::FromQString(container->getViewId()) +
                                "#lw" +
                                std::to_string(static_cast<int>(lineWidth));

    CompositeLeafKey key;
    key.sensor = camera;
    key.sensorPointCount = unsigned(camera->getNearPlane().points_.size() +
                                    camera->getSideLines().points_.size() +
                                    camera->getArrow().points_.size());
    key.sensorLineWidth = lineWidth;
    key.sensorFrameColor = framePacked;
    key.sensorPlaneColor = planePacked;
    key.sensorScale = static_cast<float>(camera->getGraphicScale());

    // Same-source skip FIRST (mirrors drawMesh): the polydata conversion plus
    // block replacement trigger a composite VBO rebuild, so unchanged cameras
    // must neither convert nor re-register on any pass. Pose changes do NOT
    // reach this branch — they flow through the idempotent absolute transform
    // in applyGLTransform on top of the anchored local-frame base. The face
    // actor must exist too: it lives OUTSIDE the registry (a dedicated
    // "#plane" actor), so any removal path that dropped it (folder teardown,
    // prefix sweeps) must fall through and rebuild BOTH parts — otherwise
    // the camera renders as a wireframe WITHOUT its near-plane face.
    auto srcIt = m_leafGeometryKey.find(viewID);
    if (m_compositeRegistry.containsLeaf(viewID) &&
        m_compositeRegistry.groupOfLeaf(viewID) == groupId &&
        srcIt != m_leafGeometryKey.end() && srcIt->second == key &&
        !sensor->isRedraw() && contains(viewID + "#plane")) {
        return true;
    }

    // Re-aggregating a previously dedicated camera: drop the stale dedicated
    // actor, otherwise it double-renders next to its block.
    if (contains(viewID)) {
        removeShapes(viewID, viewport);
    }

    vtkSmartPointer<vtkPolyData> planeFaceData;
    auto linesData = VtkRendering::CreateCameraSensor(
            camera, context.defaultPolylineColor, context.defaultMeshColor,
            &planeFaceData);
    if (!linesData) return false;

    // The near-plane FACE stays a DEDICATED actor even while the wireframe
    // aggregates into the group: it needs its own 50% opacity, which the
    // per-block attributes of the group would fight with on a shared
    // material. Small geometry, one extra draw call per camera.
    // IDEMPOTENT REBUILD: drop any stale face actor first — a leftover
    // from the dedicated path or an earlier line-width group would render
    // a SECOND near-plane face next to the current one.
    const std::string faceID = viewID + "#plane";
    if (planeFaceData) {
        if (contains(faceID)) {
            removeShapes(faceID, viewport);
        }
        vtkSmartPointer<vtkPVLODActor> faceActor;
        VtkRendering::CreateActorFromVTKDataSet(planeFaceData, faceActor);
        faceActor->GetProperty()->SetRepresentationToSurface();
        faceActor->GetProperty()->SetLighting(false);
        faceActor->GetProperty()->SetOpacity(0.5);
        addActorToRenderer(faceActor, viewport);
        (*getShapeActorMap())[faceID] = faceActor;
        applyLightPropertiesToActor(faceActor, faceID);
    }

    m_leafGeometryKey[viewID] = key;
    // Register the source object: property lookups and the light-intensity
    // eviction path (getSourceObject → rebuild) resolve entities through it.
    // Without it a camera leaf evicted by a per-entity light edit could not
    // rebuild its dedicated actor and would vanish.
    setCurrentSourceObject(const_cast<ccSensor*>(sensor), viewID);
    const bool groupNew = !m_compositeRegistry.hasGroup(groupId);
    m_compositeRegistry.setLeafBlock(viewID, groupId, linesData);
    // Entity opacity replay AFTER the block is in place: setLeafBlock may
    // destroy the old block (cross-width group move → removeLeaf), and an
    // opacity written before it would die with that block. Re-applying the
    // persisted entity opacity here closes the loop for every registration
    // path (fresh, same-group replace, cross-group move).
    m_compositeRegistry.setLeafOpacity(
            viewID, static_cast<double>(sensor->getOpacity()));
    // Anchor the still-local block geometry so per-frame pose application is
    // an absolute, idempotent bake (applyGLTransform → setLeafWorldTransform)
    // instead of an accumulating incremental one.
    m_compositeRegistry.anchorLeafBase(viewID);
    if (vtkActor* groupActor = m_compositeRegistry.groupActor(groupId)) {
        if (groupNew) {
            addActorToRenderer(groupActor, viewport);
        }
        if (CVLog::diagnosticsEnabled()) {
            CVLog::Print("[agg] '%s' REGISTERED group='%s' groupNew=%d",
                         viewID.c_str(), groupId.c_str(), groupNew ? 1 : 0);
        }
        // Group-level parity with the dedicated line actor: line width (per
        // group, see groupId), surface representation, resolved lighting.
        groupActor->GetProperty()->SetLineWidth(lineWidth);
        groupActor->GetProperty()->SetRepresentationToSurface();
        // Same lighting-off rationale as the dedicated camera actor above:
        // RGBA scalar colors are final colors.
        groupActor->GetProperty()->SetLighting(false);
        applyLightPropertiesToActor(groupActor, groupId);
    }
    // New/replaced block geometry invalidates the cached scene bounds; the
    // pre-render ResetCameraClippingRangeEvent observer recomputes once.
    invalidateGeometryBounds();
    return true;
}

bool VtkVis::aggregateLineEntity(const CC_DRAW_CONTEXT& context,
                                 ccHObject* entity,
                                 const std::string& viewID,
                                 int viewport) {
    // The "#plw" group family is DISJOINT from the sensor "#lw" family that
    // setSensorAggregationSuspended evicts on replay, so static lines keep
    // aggregating through replays untouched (Hybrid rule: the dynamic
    // replay channel stays sensor-scoped).
    if (!compositeRenderingSupported()) return false;
    const ccHObject* container = entity->getParent();
    const auto* facet =
            container && container->getParent() &&
                            container->getParent()->isA(CV_TYPES::FACET)
                    ? static_cast<const ccFacet*>(container->getParent())
                    : nullptr;
    const bool facetContour = facet && facet->getContour() == entity;
    if (facetContour) {
        // Only the facet's own contour joins its sibling-facet family.
        // Keep blended and transformed contours on the dedicated path.
        container = facet->getParent();
        if (context.opacity < 1.0 || context.hasGLTransAccum ||
            entity->isGLTransEnabled()) {
            if (m_compositeRegistry.containsLeaf(viewID))
                removeFromComposite(viewID, viewport);
            return false;
        }
    }
    // Per-entity light overrides have no per-block equivalent (the group
    // carries ONE material): keep such lines on dedicated actors.
    if (m_objectLightIntensity.count(viewID)) {
        if (m_compositeRegistry.containsLeaf(viewID)) {
            removeFromComposite(viewID, viewport);
        }
        return false;
    }
    auto* polyline = entity->isA(CV_TYPES::POLY_LINE)
                             ? dynamic_cast<ccPolyline*>(entity)
                             : nullptr;
    auto* lineset =
            entity->isA(CV_TYPES::LINESET)
                    ? dynamic_cast<cloudViewer::geometry::LineSet*>(entity)
                    : nullptr;
    if (!polyline && !lineset) return false;

    unsigned keyCount = 0;
    bool closed = false;
    bool hasColors = false;
    ecvColor::Rgb resolvedColor = context.defaultPolylineColor;
    if (polyline) {
        // 2D-mode lines back-project their points through the LIVE view
        // camera on every conversion (Cc2Vtk::PolylineToPolyData): baking
        // them into a block would freeze camera-dependent geometry.
        if (polyline->is2DMode()) return false;
        if (polyline->size() < 2) return false;
        // Per-vertex RGBA has no per-block equivalent: the merged group
        // scalar array cannot mix 4-component alpha blocks with the
        // uniform-color blocks of scalar-less leaves. Keep such polylines
        // on dedicated actors (same contract as per-entity light overrides).
        const auto* vertexCloud = dynamic_cast<const ccPointCloud*>(
                polyline->getAssociatedCloud());
        if (vertexCloud && vertexCloud->hasColors()) return false;
        // The draw pass resolves override/temp/own colors into the context
        // (ccPolyline::drawMeOnly) BEFORE this runs.
        keyCount = polyline->size();
        closed = polyline->isClosed();
    } else {
        if (lineset->is2DMode()) return false;
        keyCount = lineset->segmentCount();
        if (lineset->isColorOverridden()) {
            resolvedColor = lineset->getTempColor();
        } else if (lineset->colorsShown()) {
            resolvedColor = lineset->getColor();
        }
        hasColors = lineset->HasColors();
    }

    // Line width is a GROUP property (no per-block VTK equivalent): group
    // per resolved width so the single group-actor property always matches
    // every member block. The steady dedicated-path width is
    // context.currentLineWidth (setLineWidth runs every pass on top of the
    // rebuild-path default), so the group uses the same value.
    const float lineWidth = static_cast<float>(context.currentLineWidth);
    const unsigned packed = (unsigned(resolvedColor.r) << 16) |
                            (unsigned(resolvedColor.g) << 8) |
                            unsigned(resolvedColor.b);

    // Eligibility: the container must hold enough line leaves for the
    // aggregation bookkeeping to pay off (same threshold and positive-count
    // caching rule as the sensor family — streaming containers grow past
    // the threshold, a cached negative count would pin them dedicated).
    if (!container) return false;
    auto cit = m_containerLineCountCache.find(container);
    if (cit != m_containerLineCountCache.end()) {
        if (cit->second < kMinLeavesForComposite) return false;
    } else {
        const size_t lineCount =
                CountLeafLines(const_cast<ccHObject*>(container));
        if (lineCount < kMinLeavesForComposite) return false;
        m_containerLineCountCache.emplace(container, lineCount);
    }

    const std::string groupId = CVTools::FromQString(container->getViewId()) +
                                (facetContour ? "#facet-contour-plw" : "#plw") +
                                std::to_string(static_cast<int>(lineWidth));

    CompositeLeafKey key;
    key.lineEntity = entity;
    key.lineSegmentCount = keyCount;
    key.lineClosed = closed;
    key.lineLineWidth = lineWidth;
    key.lineColor = packed;
    key.lineHasColors = hasColors;

    // Same-source skip (mirrors drawMesh / aggregateCameraSensor): the
    // polydata conversion plus block replacement trigger a composite VBO
    // rebuild, so unchanged lines must neither convert nor re-register on
    // any pass. Geometry edits ride isRedraw() — same contract as meshes.
    auto srcIt = m_leafGeometryKey.find(viewID);
    if (m_compositeRegistry.containsLeaf(viewID) &&
        m_compositeRegistry.groupOfLeaf(viewID) == groupId &&
        srcIt != m_leafGeometryKey.end() && srcIt->second == key &&
        !entity->isRedraw()) {
        return true;
    }

    // Re-aggregating a previously dedicated line: drop the stale dedicated
    // actor, otherwise it double-renders next to its block.
    if (contains(viewID)) {
        removeShapes(viewID, viewport);
    }

    vtkSmartPointer<vtkPolyData> linesData;
    if (polyline) {
        linesData = Converters::Cc2Vtk::PolylineToPolyData(polyline);
    } else {
        linesData = VtkRendering::CreatePolyDataFromLineSet(*lineset, false);
    }
    if (!linesData) return false;

    if (m_compositeRegistry.containsLeaf(viewID) &&
        m_compositeRegistry.groupOfLeaf(viewID) != groupId) {
        removeFromComposite(viewID, viewport);
    }
    m_leafGeometryKey[viewID] = key;
    // Register the source object: property lookups and the light-intensity
    // eviction path (getSourceObject → rebuild) resolve entities through it.
    setCurrentSourceObject(entity, viewID);
    const bool groupNew = !m_compositeRegistry.hasGroup(groupId);
    m_compositeRegistry.setLeafBlock(viewID, groupId, linesData);
    // Entity opacity replay AFTER the block is in place (see the sensor
    // path: setLeafBlock may destroy the old block on a cross-group move).
    m_compositeRegistry.setLeafOpacity(
            viewID, facetContour ? context.opacity
                                 : static_cast<double>(entity->getOpacity()));
    // Anchor the still-local block geometry: per-frame ancestor transforms
    // then apply as absolute, idempotent re-bakes (applyGLTransform) and
    // clears return the leaf to its local frame (clearGLTransform).
    m_compositeRegistry.anchorLeafBase(viewID);
    // Scalar-colored linesets carry their own RGB scalars; scalar-less
    // lines take the resolved color as a per-block override (the dedicated
    // actor's SetColor has no composite equivalent).
    if (!hasColors) {
        const double color[3] = {resolvedColor.r / 255.0,
                                 resolvedColor.g / 255.0,
                                 resolvedColor.b / 255.0};
        m_compositeRegistry.setLeafColor(viewID, color);
    }
    if (vtkActor* groupActor = m_compositeRegistry.groupActor(groupId)) {
        if (groupNew) {
            addActorToRenderer(groupActor, viewport);
        }
        // Group-level parity with the dedicated line actors: line width
        // (per group, see groupId), surface representation (line cells
        // render as lines) and lighting off — the dedicated polyline sets
        // Ambient=1/Diffuse=0 and the lineset relies on unlit scalars, both
        // resolve to "final colors, no shading".
        groupActor->GetProperty()->SetLineWidth(lineWidth);
        groupActor->GetProperty()->SetRepresentationToSurface();
        groupActor->GetProperty()->SetLighting(false);
        applyLightPropertiesToActor(groupActor, groupId);
    }
    // New/replaced block geometry invalidates the cached scene bounds; the
    // pre-render ResetCameraClippingRangeEvent observer recomputes once.
    invalidateGeometryBounds();
    return true;
}

void VtkVis::drawSensor(const CC_DRAW_CONTEXT& context,
                        const ccSensor* sensor) {
    if (!sensor) return;

    std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;
    float lineWidth = static_cast<float>(context.currentLineWidth);

    // ParaView-style frustum aggregation FIRST: many-camera scenes render as
    // blocks of ONE group actor per (container, line width), so the frame
    // loop stays O(1) per group. Falls back to the dedicated-actor path below
    // for small containers or cameras with per-entity state that has no
    // per-block equivalent.
    if (aggregateCameraSensor(context, sensor, viewID, viewport)) {
        return;
    }

    if (contains(viewID)) {
        removeShapes(viewID, viewport);
    }
    if (contains(viewID + "#plane")) {
        removeShapes(viewID + "#plane", viewport);
    }

    vtkSmartPointer<vtkPolyData> linesData;
    vtkSmartPointer<vtkPolyData> planeFaceData;
    if (sensor->isA(CV_TYPES::CAMERA_SENSOR)) {
        // the sensor to draw
        const ccCameraSensor* camera =
                dynamic_cast<const ccCameraSensor*>(sensor);
        if (!camera) return;
        linesData = VtkRendering::CreateCameraSensor(
                camera, context.defaultPolylineColor, context.defaultMeshColor,
                &planeFaceData);
    } else if (sensor->isA(CV_TYPES::GBL_SENSOR)) {
        // the sensor to draw
        const ccGBLSensor* camera = dynamic_cast<const ccGBLSensor*>(sensor);
        if (!camera) return;
        linesData = VtkRendering::CreateGBLSensor(camera);
    } else {
        CVLog::Error("[VtkVis::draw] unsupported sensor type!");
    }

    if (!linesData) {
        if (sensor->isA(CV_TYPES::CAMERA_SENSOR)) {
            CVLog::Error("[VtkVis::draw] CreateCameraSensor failed!");
        } else if (sensor->isA(CV_TYPES::GBL_SENSOR)) {
            CVLog::Error("[VtkVis::draw] CreateGBLSensor failed!");
        }
        return;
    }

    // Create lines Actor
    vtkSmartPointer<vtkPVLODActor> linesActor;
    VtkRendering::CreateActorFromVTKDataSet(linesData, linesActor);
    linesActor->GetProperty()->SetRepresentationToSurface();
    linesActor->GetProperty()->SetLineWidth(lineWidth);
    // Entity opacity replay: rebuilds (forced redraws) recreate the actor,
    // so the persisted ccDrawableObject::m_opacity must be re-applied here
    // or a user-set frustum opacity silently resets to 1. Read from the
    // ENTITY, never from context.opacity — the camera draw context
    // hard-codes 0.2 for the translucent frustum side planes.
    linesActor->GetProperty()->SetOpacity(sensor->getOpacity());
    addActorToRenderer(linesActor, viewport);

    // Save the pointer/ID pair to the global actor map
    (*getShapeActorMap())[viewID] = linesActor;

    // Apply light properties
    applyLightPropertiesToActor(linesActor, viewID);

    // Near-plane FACE: DEDICATED actor at 50% plain actor opacity (scaled
    // by the entity opacity replay above). It lives under the "#plane"-
    // suffixed ID so every removal path can drop it alongside the
    // wireframe actor. The face geometry comes from
    // ccCameraSensor::updateData, so it honors the sensor pose frame.
    if (planeFaceData) {
        const std::string faceID = viewID + "#plane";
        vtkSmartPointer<vtkPVLODActor> faceActor;
        VtkRendering::CreateActorFromVTKDataSet(planeFaceData, faceActor);
        faceActor->GetProperty()->SetRepresentationToSurface();
        faceActor->GetProperty()->SetLighting(false);
        faceActor->GetProperty()->SetOpacity(0.5 * sensor->getOpacity());
        addActorToRenderer(faceActor, viewport);
        (*getShapeActorMap())[faceID] = faceActor;
        applyLightPropertiesToActor(faceActor, faceID);
    }
}

void VtkVis::drawLineSet(const CC_DRAW_CONTEXT& context,
                         const cloudViewer::geometry::LineSet* lineset) {
    if (!lineset) return;

    std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;

    // Line-family aggregation FIRST — see drawPolyline. The draw pass owns
    // a non-const lineset, cast back for the eligibility checks.
    if (aggregateLineEntity(
                context, const_cast<cloudViewer::geometry::LineSet*>(lineset),
                viewID, viewport)) {
        return;
    }

    float lineWidth = static_cast<float>(context.currentLineWidth);
    if (contains(viewID)) {
        removeShapes(viewID, viewport);
    }

    vtkSmartPointer<vtkPolyData> linesData =
            VtkRendering::CreatePolyDataFromLineSet(*lineset, false);

    // Create lines Actor
    vtkSmartPointer<vtkPVLODActor> linesActor;
    VtkRendering::CreateActorFromVTKDataSet(linesData, linesActor);
    linesActor->GetProperty()->SetRepresentationToSurface();
    linesActor->GetProperty()->SetLineWidth(lineWidth);
    addActorToRenderer(linesActor, viewport);

    // Save the pointer/ID pair to the global actor map
    (*getShapeActorMap())[viewID] = linesActor;

    // Apply light properties
    applyLightPropertiesToActor(linesActor, viewID);
}

namespace {

// Absolute UserTransform with a bitwise-same skip (exact comparison is
// deliberate: a false "different" re-applies an identical state harmlessly,
// while an epsilon could swallow a real but tiny pose increment and freeze
// the entity). @returns true ONLY when the transform actually changed.
bool setActorUserTransformIfChanged(vtkActor* actor, vtkMatrix4x4* mat44) {
    if (auto* current = vtkTransform::SafeDownCast(actor->GetUserTransform())) {
        const double* cur = current->GetMatrix()->GetData();
        const double* next = mat44->GetData();
        bool same = true;
        for (int i = 0; i < 16; ++i) {
            if (cur[i] != next[i]) {
                same = false;
                break;
            }
        }
        if (same) return false;
    }
    vtkSmartPointer<vtkTransform> vtkTrans =
            vtkSmartPointer<vtkTransform>::New();
    vtkTrans->SetMatrix(mat44);
    actor->SetUserTransform(vtkTrans);
    actor->Modified();
    return true;
}

// Clears the UserTransform with an already-identity skip (this runs on EVERY
// pass for entities without GL-trans state; re-applying an identity would
// Modified() the actor and invalidate cached bounds every frame).
// @returns true ONLY when the transform was actually cleared.
bool clearActorUserTransformIfSet(vtkActor* actor) {
    if (!actor->GetUserTransform()) return false;
    if (auto* current = vtkTransform::SafeDownCast(actor->GetUserTransform())) {
        const double* m = current->GetMatrix()->GetData();
        static constexpr double kIdentity[16] = {1, 0, 0, 0, 0, 1, 0, 0,
                                                 0, 0, 1, 0, 0, 0, 0, 1};
        bool alreadyIdentity = true;
        for (int i = 0; i < 16; ++i) {
            if (m[i] != kIdentity[i]) {
                alreadyIdentity = false;
                break;
            }
        }
        if (alreadyIdentity) return false;
    }
    vtkSmartPointer<vtkTransform> identity =
            vtkSmartPointer<vtkTransform>::New();
    identity->Identity();
    actor->SetUserTransform(identity);
    actor->Modified();
    return true;
}

}  // namespace

void VtkVis::applyGLTransform(const ccGLMatrix& glTrans,
                              const std::string& viewID,
                              int viewport) {
    // NOTE: no identity fast path here on purpose. When an ancestor's GL
    // transform is reset (M → identity), the accumulator becomes identity
    // while the leaf still carries the previously baked/applied state; the
    // per-leaf matrix comparisons below are what re-homes it. An early
    // return on identity would strand the entity at its old pose.
    //
    // Exact (bitwise) matrix comparison is also deliberate, not sloppiness:
    // a false "different" merely re-applies an identical state (harmless,
    // idempotent), while an epsilon comparison could swallow a real but
    // tiny pose increment (continuous small-step motion) and freeze the
    // entity. Same reasoning applies to setLeafWorldTransform.
    //
    // ccGLMatrix is column-major (OpenGL convention); element(r,c) =
    // data[c*4+r].
    vtkSmartPointer<vtkMatrix4x4> mat44 = vtkSmartPointer<vtkMatrix4x4>::New();
    const float* data = glTrans.data();
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            mat44->SetElement(r, c, static_cast<double>(data[c * 4 + r]));

    // The near-plane FACE actor lives under a "#plane"-suffixed id: the
    // per-viewID handling below never reaches it, so an un-posed face
    // renders at its LOCAL frame — every camera's face piles up at the
    // world origin regardless of its sensor pose. Apply the SAME absolute
    // transform with the same idempotence rule; this must run for BOTH the
    // aggregated branch (early return below) and the dedicated branch.
    if (auto shapeMap = getShapeActorMap()) {
        auto faceIt = shapeMap->find(viewID + "#plane");
        if (faceIt != shapeMap->end() && faceIt->second &&
            setActorUserTransformIfChanged(
                    vtkActor::SafeDownCast(faceIt->second), mat44)) {
            invalidateGeometryBounds();
        }
    }

    if (m_compositeRegistry.containsLeaf(viewID)) {
        // No per-block transform in VTK composite mappers. For anchored
        // leaves (camera frustum aggregation) the transform is ABSOLUTE and
        // IDEMPOTENT: applyGLTransform runs on every pass with the resolved
        // world state (sensor pose × ancestors), so re-baking the same
        // matrix must be a no-op — an incremental bake would compose onto
        // itself and fly the block away. Re-bakes read the anchored
        // local-frame base, so pose changes render correctly without any
        // geometry re-conversion.
        if (m_compositeRegistry.hasLeafWorldAnchor(viewID)) {
            if (m_compositeRegistry.setLeafWorldTransform(viewID, mat44)) {
                // Points actually moved: cached scene bounds are stale.
                invalidateGeometryBounds();
            }
        } else {
            // Legacy incremental bake (mesh leaves; the transformInfo tool
            // path in transformEntities relies on the relative semantics).
            // The aggregation gate keeps GL-trans-enabled meshes on dedicated
            // actors, so a non-identity accumulator should never reach an
            // anchored-less leaf here; guard the degenerate identity case
            // (baking identity would dirty the points → VBO re-upload every
            // frame) without changing the relative-bake semantics.
            const float* d = glTrans.data();
            const bool identity =
                    d[0] == 1.0f && d[5] == 1.0f && d[10] == 1.0f &&
                    d[15] == 1.0f && d[1] == 0.0f && d[2] == 0.0f &&
                    d[3] == 0.0f && d[4] == 0.0f && d[6] == 0.0f &&
                    d[7] == 0.0f && d[8] == 0.0f && d[9] == 0.0f &&
                    d[11] == 0.0f && d[12] == 0.0f && d[13] == 0.0f &&
                    d[14] == 0.0f;
            if (!identity) {
                m_compositeRegistry.bakeLeafTransform(viewID, mat44);
                invalidateGeometryBounds();
            }
        }
        return;
    }

    vtkActor* actor = getActorById(viewID);
    if (!actor) return;

    if (setActorUserTransformIfChanged(actor, mat44)) {
        // Actor transform changes the visible-prop bounds.
        invalidateGeometryBounds();
    }
}

void VtkVis::clearGLTransform(const std::string& viewID, int viewport) {
    // Face actor: it must follow the wireframe back to the local frame too
    // (see applyGLTransform — the per-viewID handling below never sees it).
    if (auto shapeMap = getShapeActorMap()) {
        auto faceIt = shapeMap->find(viewID + "#plane");
        if (faceIt != shapeMap->end() && faceIt->second &&
            clearActorUserTransformIfSet(
                    vtkActor::SafeDownCast(faceIt->second))) {
            invalidateGeometryBounds();
        }
    }
    if (m_compositeRegistry.containsLeaf(viewID)) {
        // The accumulated GL-trans state was cleared upstream: the anchored
        // leaf must return to its LOCAL frame (absolute identity re-bake),
        // otherwise a frustum aggregated at a world pose stays stranded
        // there after its ancestor's transform is removed.
        vtkSmartPointer<vtkMatrix4x4> identity =
                vtkSmartPointer<vtkMatrix4x4>::New();
        if (m_compositeRegistry.setLeafWorldTransform(viewID, identity)) {
            invalidateGeometryBounds();
        }
        return;
    }
    vtkActor* actor = getActorById(viewID);
    if (!actor) return;
    if (clearActorUserTransformIfSet(actor)) {
        invalidateGeometryBounds();
    }
}

void VtkVis::transformEntities(const CC_DRAW_CONTEXT& context) {
    if (context.transformInfo.isApplyTransform()) {
        std::string viewID = CVTools::FromQString(context.viewID);
        if (m_compositeRegistry.containsLeaf(viewID)) {
            // No per-block transform in VTK composite mappers: bake the
            // transform into the block geometry (apply-style tool, not drag).
            CCVector3d zeroOrigin(0, 0, 0);
            vtkSmartPointer<vtkTransform> trans =
                    getTransformation(context, zeroOrigin);
            if (m_compositeRegistry.bakeLeafTransform(viewID,
                                                      trans->GetMatrix())) {
                // Block points moved: cached scene bounds are stale.
                invalidateGeometryBounds();
            }
            return;
        }
        vtkActor* actor = getActorById(viewID);
        if (actor) {
            if (context.transformInfo.isPositionChanged) {
                CCVector3d position =
                        CCVector3d::fromArray(context.transformInfo.position.u);
                actor->AddPosition(position.u);
            }

            double* origin = actor->GetOrigin();
            vtkSmartPointer<vtkTransform> trans =
                    getTransformation(context, CCVector3d::fromArray(origin));
            // Compose the ancestor GL-transform accumulation so a
            // transformInfo-driven entity (normal arrow, clip-box handle,
            // label marker) also follows its owner's setGLTransformation
            // drag. Final pose = glTransAccum * localPose. Without this the
            // local pose would ignore the ancestor transform; the trailing
            // GL-trans pass in VtkDisplayTools::draw is skipped for these
            // entities (it would otherwise overwrite this pose).
            if (context.hasGLTransAccum) {
                vtkSmartPointer<vtkMatrix4x4> glMat =
                        vtkSmartPointer<vtkMatrix4x4>::New();
                const float* d = context.glTransAccum.data();
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        glMat->SetElement(r, c,
                                          static_cast<double>(d[c * 4 + r]));
                vtkSmartPointer<vtkMatrix4x4> composed =
                        vtkSmartPointer<vtkMatrix4x4>::New();
                vtkMatrix4x4::Multiply4x4(glMat, trans->GetMatrix(), composed);
                trans->SetMatrix(composed);
            }
            // Change-detecting apply: a static arrow re-posed identically on
            // every redraw must not Modified() the actor / invalidate cached
            // scene bounds each frame.
            if (setActorUserTransformIfChanged(actor, trans->GetMatrix())) {
                invalidateGeometryBounds();
            }
        }
    }
}

vtkSmartPointer<vtkTransform> VtkVis::getTransformation(
        const CC_DRAW_CONTEXT& context, const CCVector3d& origin) {
    // remove invalid bbox
    std::string bboxId =
            CVTools::FromQString(QString("BBox-") + context.viewID);
    removeShapes(bboxId, context.defaultViewPort);

    TransformInfo transInfo = context.transformInfo;

    vtkSmartPointer<vtkTransform> trans = vtkSmartPointer<vtkTransform>::New();
    trans->Identity();
    //        trans->PostMultiply();
    trans->Translate(-origin[0], -origin[1], -origin[2]);
    if (transInfo.isTranslate) {
        trans->Translate(transInfo.transVecStart.u);
        trans->Translate(transInfo.transVecEnd.u);
    }

    if (transInfo.isRotate) {
        if (transInfo.applyEuler) {
            trans->RotateZ(transInfo.eulerZYX[0]);
            trans->RotateY(transInfo.eulerZYX[1]);
            trans->RotateX(transInfo.eulerZYX[2]);
        } else {
            //                Eigen::AngleAxisd
            //                a(Eigen::Quaterniond(transInfo.quaternion));
            //                trans->RotateWXYZ
            //                (cloudViewer::RadiansToDegrees(a.angle ()), a.axis
            //                ()[0], a.axis ()[1], a.axis ()[2]);
            trans->RotateWXYZ(transInfo.rotateParam.angle,
                              transInfo.rotateParam.rotAxis.u);
        }
    }

    if (transInfo.isScale) {
        trans->Scale(transInfo.scaleXYZ.u);
    }

    trans->Translate(origin.data());

    return trans;
}

void VtkVis::updateNormals(const CC_DRAW_CONTEXT& context,
                           ccPointCloud* cloud) {
    const std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;

    if (context.drawParam.showNorms && cloud && cloud->hasNormals()) {
        const std::string normalID = viewID + "-normal";
        int normalDensity =
                context.normalDensity > 20 ? context.normalDensity : 20;

        float normalScale = context.normalScale;
        if (normalScale <= 0.02f) {
            ccBBox bbox = cloud->getOwnBB();
            if (bbox.isValid()) {
                float diag = bbox.getDiagNorm();
                normalScale = diag * 0.02f;
            }
            if (normalScale < 0.02f) {
                normalScale = 0.02f;
            }
        }

        if (contains(normalID)) {
            removePointClouds(normalID, viewport);
        }

        unsigned count = cloud->size();
        unsigned step = static_cast<unsigned>(normalDensity);
        auto pts = vtkSmartPointer<vtkPoints>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();
        vtkIdType idx = 0;
        for (unsigned i = 0; i < count; i += step) {
            const CCVector3* p = cloud->getPoint(i);
            const CCVector3& n = cloud->getPointNormal(i);
            pts->InsertNextPoint(p->x, p->y, p->z);
            pts->InsertNextPoint(p->x + n.x * normalScale,
                                 p->y + n.y * normalScale,
                                 p->z + n.z * normalScale);
            lines->InsertNextCell(2);
            lines->InsertCellPoint(idx);
            lines->InsertCellPoint(idx + 1);
            idx += 2;
        }
        auto pd = vtkSmartPointer<vtkPolyData>::New();
        pd->SetPoints(pts);
        pd->SetLines(lines);

        vtkSmartPointer<vtkPVLODActor> actor;
        VtkRendering::CreateActorFromVTKDataSet(pd, actor, false);
        actor->GetProperty()->SetColor(1.0, 0.65, 0.0);
        actor->GetProperty()->SetLineWidth(1.5);
        addActorToRenderer(actor, viewport);
        VtkRendering::CloudActor& ca = (*cloud_actor_map_)[normalID];
        ca.actor = actor;
    } else {
        const std::string normalID = viewID + "-normal";
        if (contains(normalID)) {
            removePointClouds(normalID, viewport);
        }
    }

    updateShadingMode(context, cloud);
}

void VtkVis::updateShadingMode(const CC_DRAW_CONTEXT& context,
                               ccPointCloud* cloud) {
    const std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;
    auto actor = actorForRenderingProperties(viewID);
    if (!actor) return;
    auto polydata = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
    if (!polydata || !cloud) return;

    const bool isMeshPolyData = static_cast<vtkIdType>(cloud->size()) !=
                                polydata->GetNumberOfPoints();

    bool has_normal = false;
    if (cloud->hasNormals()) {
        has_normal = true;
        if (!isMeshPolyData) {
            vtkDataArray* existingNormals =
                    polydata->GetPointData()->GetNormals();
            bool needUpdate = context.forceRedraw || !existingNormals ||
                              existingNormals->GetNumberOfTuples() !=
                                      polydata->GetNumberOfPoints();
            if (needUpdate) {
                auto normals = vtkSmartPointer<vtkFloatArray>::New();
                normals->SetNumberOfComponents(3);
                normals->SetName("Normals");
                normals->SetNumberOfTuples(polydata->GetNumberOfPoints());
                for (vtkIdType i = 0; i < polydata->GetNumberOfPoints() &&
                                      static_cast<unsigned>(i) < cloud->size();
                     ++i) {
                    const CCVector3& n =
                            cloud->getPointNormal(static_cast<unsigned>(i));
                    float nf[3] = {static_cast<float>(n.x),
                                   static_cast<float>(n.y),
                                   static_cast<float>(n.z)};
                    normals->SetTypedTuple(i, nf);
                }
                polydata->GetPointData()->SetNormals(normals);
            }
        }
    }

    bool has_color = false;
    if (cloud->hasColors()) {
        has_color = true;
        if (!isMeshPolyData) {
            vtkDataArray* existingSourceRGB =
                    polydata->GetPointData()->GetArray("SourceRGB");
            bool needSync = context.forceRedraw || !existingSourceRGB ||
                            existingSourceRGB->GetNumberOfTuples() !=
                                    polydata->GetNumberOfPoints();
            if (needSync) {
                auto colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
                colors->SetName("SourceRGB");
                colors->SetNumberOfComponents(3);
                colors->SetNumberOfTuples(polydata->GetNumberOfPoints());
                for (vtkIdType i = 0; i < polydata->GetNumberOfPoints() &&
                                      static_cast<unsigned>(i) < cloud->size();
                     ++i) {
                    const ecvColor::Rgb& rgb =
                            cloud->getPointColor(static_cast<unsigned>(i));
                    unsigned char c[3] = {rgb.r, rgb.g, rgb.b};
                    colors->SetTypedTuple(i, c);
                }
                polydata->GetPointData()->AddArray(colors);

                auto hasRGB = vtkSmartPointer<vtkIntArray>::New();
                hasRGB->SetName("HasSourceRGB");
                hasRGB->SetNumberOfTuples(1);
                hasRGB->SetValue(0, 1);
                polydata->GetFieldData()->AddArray(hasRGB);
            }
        }
    }

    if (context.drawParam.showNorms && has_normal) {
        setMeshShadingMode(SHADING_MODE::ECV_SHADING_GOURAUD, viewID, viewport);
    } else {
        setMeshShadingMode(SHADING_MODE::ECV_SHADING_FLAT, viewID, viewport);
    }
    actor->GetMapper()->Update();
    actor->Modified();
}

bool VtkVis::updateScalarBar(const CC_DRAW_CONTEXT& context) {
    std::string viewID = CVTools::FromQString(context.viewID);
    int viewport = context.defaultViewPort;
    vtkAbstractWidget* widget = getWidgetById(viewID);
    if (!widget || !VtkRendering::UpdateScalarBar(widget, context)) {
        this->removeWidgets(viewID, viewport);
        return false;
    }

    return true;
}

bool VtkVis::addScalarBar(const CC_DRAW_CONTEXT& context) {
    std::string viewID = CVTools::FromQString(context.viewID);
    if (containWidget(viewID)) {
        CVLog::Warning(
                "[VtkVis::addScalarBar] The id <%s> already exists! Please "
                "choose a different id and retry.",
                viewID.c_str());
        return false;
    }

    vtkSmartPointer<vtkScalarBarWidgetCustom> scalarBarWidget =
            vtkSmartPointer<vtkScalarBarWidgetCustom>::New();
    scalarBarWidget->SetInteractor(getRenderWindowInteractor());
    scalarBarWidget->CreateDefaultRepresentation();
    scalarBarWidget->CreateDefaultScalarBarActor();
    scalarBarWidget->On();

    // Save the pointer/ID pair to the global actor map
    (*m_widget_map)[viewID].widget = scalarBarWidget;

    return updateScalarBar(context);
}

bool VtkVis::updateCaption(const std::string& text,
                           const CCVector2& pos2D,
                           const CCVector3& anchorPos,
                           double r,
                           double g,
                           double b,
                           double a,
                           int fontSize,
                           const std::string& viewID,
                           int viewport) {
    Q_UNUSED(viewport);
    vtkAbstractWidget* widget = getWidgetById(viewID);
    if (!widget) return false;

    CustomVtkCaptionWidget* captionWidget =
            CustomVtkCaptionWidget::SafeDownCast(widget);
    if (!captionWidget) return false;

    vtkCaptionRepresentation* rep = vtkCaptionRepresentation::SafeDownCast(
            captionWidget->GetRepresentation());
    if (rep) {
        rep->SetAnchorPosition(CCVector3d::fromArray(anchorPos.u).u);

        const int* winSize = getRenderWindow()->GetSize();
        const int winW = std::max(winSize[0], 1);
        const int winH = std::max(winSize[1], 1);

        rep->SetPosition(1.0 * pos2D.x / winW, 1.0 * pos2D.y / winH);

        const int lineCount = 1 + static_cast<int>(std::count(
                                          text.begin(), text.end(), '\n'));
        const double refH = 800.0;
        const double scaleFactor = std::clamp(refH / winH, 0.6, 1.6);
        const double baseW = std::clamp(0.30 * scaleFactor, 0.18, 0.50);
        const double perLineH = 0.045 * scaleFactor;
        const double captionH =
                std::clamp(perLineH * lineCount + 0.03, 0.06, 0.55);
        rep->SetPosition2(baseW, captionH);

        vtkCaptionActor2D* actor2D = rep->GetCaptionActor2D();
        actor2D->SetCaption(text.c_str());

        vtkTextProperty* textProperty =
                actor2D->GetTextActor()->GetTextProperty();
        textProperty->SetColor(r, g, b);
        textProperty->SetFontSize(fontSize);
        textProperty->SetBackgroundColor(1.0 - r, 1.0 - g, 1.0 - b);
        textProperty->SetBackgroundOpacity(std::max(a, 0.55));
        textProperty->SetLineSpacing(1.2);
    }

    return true;
}

bool VtkVis::getCaptionPosition(const std::string& viewID,
                                float& posX,
                                float& posY) {
    vtkAbstractWidget* widget = getWidgetById(viewID);
    if (!widget) {
        return false;
    }

    CustomVtkCaptionWidget* captionWidget =
            CustomVtkCaptionWidget::SafeDownCast(widget);
    if (!captionWidget) {
        return false;
    }

    vtkCaptionRepresentation* rep = vtkCaptionRepresentation::SafeDownCast(
            captionWidget->GetRepresentation());
    if (!rep) {
        return false;
    }

    // GetPosition() returns a pointer to double[2] array (normalized
    // coordinates)
    const double* pos = rep->GetPosition();
    if (!pos) {
        return false;
    }

    // VTK uses normalized coordinates (0.0 to 1.0)
    // pos[0] is X (0.0 = left, 1.0 = right)
    // pos[1] is Y (0.0 = bottom, 1.0 = top in VTK coordinate system)
    posX = static_cast<float>(pos[0]);
    posY = static_cast<float>(pos[1]);

    return true;
}

bool VtkVis::addCaption(const std::string& text,
                        const CCVector2& pos2D,
                        const CCVector3& anchorPos,
                        double r,
                        double g,
                        double b,
                        double a,
                        int fontSize,
                        const std::string& viewID,
                        bool anchorDragable,
                        int viewport) {
    Q_UNUSED(viewport);

    if (containWidget(viewID)) {
        CVLog::Warning(
                "[VtkVis::addCaption] The id <%s> already exists! Please "
                "choose a different id and retry.",
                viewID.c_str());
        return false;
    }

    vtkSmartPointer<vtkCaptionRepresentation> captionRepresentation =
            vtkSmartPointer<vtkCaptionRepresentation>::New();
    {
        captionRepresentation->SetAnchorPosition(
                CCVector3d::fromArray(anchorPos.u).u);

        const int* winSize = getRenderWindow()->GetSize();
        const int winW = std::max(winSize[0], 1);
        const int winH = std::max(winSize[1], 1);

        captionRepresentation->SetPosition(1.0 * pos2D.x / winW,
                                           1.0 * pos2D.y / winH);

        const int lineCount = 1 + static_cast<int>(std::count(
                                          text.begin(), text.end(), '\n'));
        const double refH = 800.0;
        const double scaleFactor = std::clamp(refH / winH, 0.6, 1.6);
        const double baseW = std::clamp(0.30 * scaleFactor, 0.18, 0.50);
        const double perLineH = 0.045 * scaleFactor;
        const double captionH =
                std::clamp(perLineH * lineCount + 0.03, 0.06, 0.55);
        captionRepresentation->SetPosition2(baseW, captionH);
    }

    vtkCaptionActor2D* actor2D = captionRepresentation->GetCaptionActor2D();
    actor2D->SetCaption(text.c_str());
    actor2D->ThreeDimensionalLeaderOff();
    actor2D->BorderOff();
    actor2D->LeaderOn();
    actor2D->SetLeaderGlyphSize(10.0);
    actor2D->SetMaximumLeaderGlyphSize(10.0);

    const ecvColor::Rgbf& actorColor = ecvColor::FromRgb(ecvColor::red);
    actor2D->GetProperty()->SetColor(actorColor.r, actorColor.g, actorColor.b);

    vtkTextProperty* textProperty = actor2D->GetTextActor()->GetTextProperty();
    textProperty->SetColor(r, g, b);
    textProperty->SetFontSize(fontSize);
    textProperty->SetBackgroundColor(1.0 - r, 1.0 - g, 1.0 - b);
    textProperty->SetBackgroundOpacity(std::max(a, 0.55));
    textProperty->FrameOn();
    textProperty->SetFrameColor(actorColor.r, actorColor.g, actorColor.b);
    textProperty->SetFrameWidth(2);
    textProperty->BoldOff();
    textProperty->ItalicOff();
    textProperty->SetFontFamilyToArial();
    textProperty->SetJustificationToLeft();
    textProperty->SetVerticalJustificationToCentered();
    textProperty->SetLineSpacing(1.2);

    vtkSmartPointer<CustomVtkCaptionWidget> captionWidget =
            vtkSmartPointer<CustomVtkCaptionWidget>::New();
    captionWidget->SetHandleEnabled(anchorDragable);

    vtkRenderWindowInteractor* interactor = getRenderWindowInteractor();
    if (!interactor) {
        return false;
    }

    captionWidget->SetInteractor(interactor);
    captionWidget->SetRepresentation(captionRepresentation);
    captionWidget->On();

    // Associate the widget with the corresponding cc2DLabel for selection
    // Find the cc2DLabel by viewID in the scene database
    cc2DLabel* associatedLabel = nullptr;
    ccHObject* sceneRoot =
            m_ownerDisplay ? m_ownerDisplay->getSceneDB() : nullptr;
    if (sceneRoot) {
        QString viewIDStr = QString::fromStdString(viewID);

        // Recursively search for cc2DLabel with matching viewID
        std::function<cc2DLabel*(ccHObject*)> findByViewID =
                [&findByViewID, &viewIDStr](ccHObject* node) -> cc2DLabel* {
            if (!node) return nullptr;
            if (node->getViewId() == viewIDStr &&
                node->isA(CV_TYPES::LABEL_2D)) {
                return ccHObjectCaster::To2DLabel(node);
            }
            for (unsigned i = 0; i < node->getChildrenNumber(); ++i) {
                cc2DLabel* found = findByViewID(node->getChild(i));
                if (found) return found;
            }
            return nullptr;
        };
        associatedLabel = findByViewID(sceneRoot);
    }

    // Set the associated label for selection notification
    if (associatedLabel) {
        captionWidget->SetAssociatedLabel(associatedLabel);
    }

    // Save the pointer/ID pair to the global actor map
    (*m_widget_map)[viewID].widget = captionWidget;

    return true;
}

bool VtkVis::addPolyline(vtkSmartPointer<vtkPolyData> polydata,
                         double r,
                         double g,
                         double b,
                         float width,
                         const std::string& id,
                         int viewport) {
    if (!polydata || polydata->GetNumberOfPoints() < 2) {
        CVLog::Warning("[addPolyline] invalid polydata or less than 2 points.");
        return false;
    }

    auto am_it = getShapeActorMap()->find(id);
    if (am_it != getShapeActorMap()->end()) {
        CVLog::Warning(
                "[addPolyline] A shape with id <%s> already exists! Please "
                "choose a different id and retry.",
                id.c_str());
        return false;
    }

    vtkSmartPointer<vtkPVLODActor> actor;
    // Vertex RGBA scalars (ccPolyline per-vertex colors) render as direct
    // colors with per-vertex alpha; the uniform color only applies to
    // scalar-less lines.
    VtkRendering::CreateActorFromVTKDataSet(
            polydata, actor, polydata->GetPointData()->GetScalars() != nullptr);
    actor->GetProperty()->SetRepresentationToWireframe();
    actor->GetProperty()->SetLineWidth(std::max(2.0f, width));
    actor->GetProperty()->SetColor(r, g, b);
    actor->GetProperty()->LightingOff();
    actor->GetProperty()->SetAmbient(1.0);
    actor->GetProperty()->SetDiffuse(0.0);
    addActorToRenderer(actor, viewport);

    (*getShapeActorMap())[id] = actor;
    applyLightPropertiesToActor(actor, id);
    CVLog::PrintDebug(
            QString("[VtkVis::addPolyline] Added polyline '%1' with %2 "
                    "points, lineWidth=%3, color=(%4,%5,%6)")
                    .arg(QString::fromStdString(id))
                    .arg(polydata->GetNumberOfPoints())
                    .arg(width)
                    .arg(r)
                    .arg(g)
                    .arg(b));
    return true;
}

void VtkVis::displayText(const CC_DRAW_CONTEXT& context) {
    ecvTextParam textParam = context.textParam;
    if (textParam.text.isEmpty()) {
        CVLog::Warning("empty text detected!");
        return;
    }
    std::string text = CVTools::FromQString(textParam.text);
    const std::string& viewID = CVTools::FromQString(context.viewID);

    int viewport = context.defaultViewPort;
    int xPos = static_cast<int>(textParam.textPos.x);
    int yPos = static_cast<int>(textParam.textPos.y);
    ecvColor::Rgbf textColor = ecvTools::TransFormRGB(context.textDefaultCol);
    if (textParam.display3D) {
        if (contains(viewID)) {
            removeShapes(viewID, viewport);
        }

        addText3D(text, textParam.textPos.x, textParam.textPos.y,
                  textParam.textPos.z, textParam.textScale, textColor.r,
                  textColor.g, textColor.b, viewID, viewport);
    } else {
        if (!updateText(text, xPos, yPos, viewID)) {
            addText(text, xPos, yPos, textParam.font.pointSize(), textColor.r,
                    textColor.g, textColor.b, viewID, viewport);
        }
        // Apply background if specified (for secondary view show-name)
        if (textParam.bkgAlpha > 0) {
            auto it = shape_actor_map_->find(viewID);
            if (it != shape_actor_map_->end()) {
                auto textActor = vtkTextActor::SafeDownCast(it->second);
                if (textActor) {
                    auto tp = textActor->GetTextProperty();
                    tp->SetBackgroundColor(textParam.bkgColor[0],
                                           textParam.bkgColor[1],
                                           textParam.bkgColor[2]);
                    tp->SetBackgroundOpacity(textParam.bkgAlpha);
                }
            }
        }
    }
}

bool VtkVis::updateTexture(const CC_DRAW_CONTEXT& context,
                           const ccMaterialSet* materials,
                           bool forceApply) {
    std::string viewID = CVTools::FromQString(context.viewID);
    if (!contains(viewID)) return false;
    auto actor = getActorById(viewID);
    if (!actor) return false;

    if (!materials || materials->empty()) {
        CVLog::Warning("[VtkVis::updateTexture] No materials provided");
        return false;
    }

    // Plain scene redraws re-walk every entity. Re-running the full
    // texture/PBR setup for an unchanged material set only invalidates
    // actor/shader state and makes selection & property edits feel sluggish
    // with many/large textured entities, so skip it when the very same
    // material set is already applied. Explicit updates (property edits,
    // material/texture reloads) pass forceApply=true and always apply.
    if (!forceApply && !context.forceRedraw) {
        auto it = m_autoAppliedMaterials.find(viewID);
        if (it != m_autoAppliedMaterials.end() &&
            it->second.first == static_cast<const void*>(materials) &&
            it->second.second == materials->size()) {
            // The cached apply also implies an untinted (white) actor color:
            // re-apply when a temporary color override (setTempColor/
            // setPointCloudUniqueColor) left a tint behind, so that clearing
            // the override restores the textured look on the next redraw.
            const double* rgb = actor->GetProperty()->GetColor();
            if (std::abs(rgb[0] - 1.0) < 1e-6 &&
                std::abs(rgb[1] - 1.0) < 1e-6 &&
                std::abs(rgb[2] - 1.0) < 1e-6) {
                return true;
            }
        }
    }

    // Reset actor color to white so textures are not tinted by a previously
    // set uniform color (e.g. from setPointCloudUniqueColor when Colors=RGB
    // was active). Also restore ScalarVisibility so texture mapping works.
    actor->GetProperty()->SetColor(1.0, 1.0, 1.0);
    if (actor->GetMapper()) {
        actor->GetMapper()->ScalarVisibilityOn();
    }

    // Get polydata for texture coordinates (always use full-resolution mapper)
    vtkPolyData* polydata = nullptr;
    vtkPolyDataMapper* mapper = nullptr;
    if (auto* lodActor = vtkPVLODActor::SafeDownCast(actor)) {
        mapper = vtkPolyDataMapper::SafeDownCast(
                lodActor->GetFullResolutionMapper());
    }
    if (!mapper) {
        mapper = vtkPolyDataMapper::SafeDownCast(actor->GetMapper());
    }
    if (mapper) {
        polydata = vtkPolyData::SafeDownCast(mapper->GetInput());
    }

    // Get renderer
    vtkRenderer* renderer = getCurrentRenderer(context.defaultViewPort);

    // Use TextureRenderManager to update
    bool success = texture_render_manager_->Update(actor, materials, polydata,
                                                   renderer);
    if (success) {
        // Re-apply display opacity after material/texture refresh, which may
        // reset actor opacity from MTL values.
        setMeshOpacity(context.opacity, viewID, context.defaultViewPort);
        actor->Modified();
        m_autoAppliedMaterials[viewID] = {materials, materials->size()};
    }
    return success;
}

bool VtkVis::addTextureMeshFromCCMesh(ccGenericMesh* mesh,
                                      const std::string& id,
                                      int viewport) {
    if (!mesh) {
        CVLog::Error("[VtkVis::addTextureMeshFromCCMesh] Mesh is null!");
        return false;
    }

    // Check if actor with this ID already exists, and remove it if so
    // This allows updating/reloading meshes with the same ID (e.g., when
    // materials/textures checkbox is toggled)
    VtkRendering::CloudActorMap::iterator am_it = getCloudActorMap()->find(id);
    if (am_it != getCloudActorMap()->end()) {
        vtkActor* oldActor = am_it->second.actor;
        if (oldActor) {
            removeActorFromRenderer(oldActor, viewport);
        }
        // Clean up transformation matrix from member map
        transformation_map_.erase(id);
        getCloudActorMap()->erase(am_it);
    }

    const ccMaterialSet* materials = mesh->getMaterialSet();
    if (!materials || materials->empty()) {
        CVLog::Error(
                "[VtkVis::addTextureMeshFromCCMesh] No materials found in "
                "mesh!");
        return false;
    }

    ccPointCloud* cloud =
            ccHObjectCaster::ToPointCloud(mesh->getAssociatedCloud());
    if (!cloud) {
        CVLog::Error(
                "[VtkVis::addTextureMeshFromCCMesh] Failed to get point cloud "
                "from mesh!");
        return false;
    }

    // Direct CV_db -> VTK conversion (no PCL intermediate)
    vtkSmartPointer<vtkPolyData> polydata;
    vtkSmartPointer<vtkMatrix4x4> transformation;
    std::vector<std::vector<Eigen::Vector2f>> tex_coordinates;
    if (!Converters::Cc2Vtk::TextureMeshToPolyData(
                cloud, mesh, polydata, transformation, tex_coordinates)) {
        CVLog::Error(
                "[VtkVis::addTextureMeshFromCCMesh] Failed to convert mesh to "
                "vtkPolyData with textures!");
        return false;
    }

    // Create mapper and actor
    vtkSmartPointer<vtkPolyDataMapper> mapper =
            vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputData(polydata);

    vtkSmartPointer<vtkPVLODActor> actor =
            vtkSmartPointer<vtkPVLODActor>::New();
    actor->SetMapper(mapper);
    VtkRendering::BuildAndAttachLODMapper(actor, polydata);
    addActorToRenderer(actor, viewport);

    vtkRenderer* renderer = getCurrentRenderer(viewport);
    bool success = renders::MeshTextureApplier::ApplyTexturesFromMaterialSet(
            actor, materials, tex_coordinates, polydata,
            texture_render_manager_.get(), renderer);

    if (!success) {
        CVLog::Error(
                "[VtkVis::addTextureMeshFromCCMesh] Failed to apply textures!");
        return false;
    }

    // Save the pointer/ID pair to the global actor map
    (*getCloudActorMap())[id].actor = actor;

    // Apply light properties
    applyLightPropertiesToActor(actor, id);
    setMeshOpacity(mesh->getOpacity(), id, viewport);
    // Store smart pointer in member map to ensure lifetime extends beyond
    // function scope
    transformation_map_[id] = transformation;
    (*getCloudActorMap())[id].viewpoint_transformation = transformation;

    CVLog::PrintVerbose(
            "[VtkVis::addTextureMeshFromCCMesh] Successfully added mesh "
            "with %zu materials",
            materials->size());
    return true;
}

bool VtkVis::addOrientedCube(const ccGLMatrixd& trans,
                             double width,
                             double height,
                             double depth,
                             double r,
                             double g,
                             double b,
                             const std::string& id,
                             int viewport) {
    // Check to see if this ID entry already exists (has it been already added
    // to the visualizer?)
    VtkRendering::ShapeActorMap::iterator am_it = getShapeActorMap()->find(id);
    if (am_it != getShapeActorMap()->end()) {
        CVLog::Error(
                "[VtkVis::addCube] A shape with id <%s> already exists!"
                " Please choose a different id and retry.",
                id.c_str());
        return (false);
    }

    vtkSmartPointer<vtkDataSet> data =
            VtkRendering::CreateCube(width, height, depth, trans);
    if (!data) {
        return (false);
    }

    // Create an Actor
    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(data, actor);
    actor->GetProperty()->SetRepresentationToSurface();
    actor->GetProperty()->SetColor(r, g, b);
    addActorToRenderer(actor, viewport);

    // Save the pointer/ID pair to the global actor map
    (*getShapeActorMap())[id] = actor;

    // Apply light properties
    applyLightPropertiesToActor(actor, id);

    return (true);
}

bool VtkVis::addOrientedCube(const Eigen::Vector3f& translation,
                             const Eigen::Quaternionf& rotation,
                             double width,
                             double height,
                             double depth,
                             double r,
                             double g,
                             double b,
                             const std::string& id,
                             int viewport) {
    // Check to see if this ID entry already exists (has it been already added
    // to the visualizer?)
    VtkRendering::ShapeActorMap::iterator am_it = getShapeActorMap()->find(id);
    if (am_it != getShapeActorMap()->end()) {
        CVLog::Error(
                "[VtkVis::addCube] A shape with id <%s> already exists!"
                " Please choose a different id and retry.",
                id.c_str());
        return (false);
    }

    auto cube = vtkSmartPointer<vtkCubeSource>::New();
    cube->SetXLength(width);
    cube->SetYLength(height);
    cube->SetZLength(depth);
    cube->Update();
    auto data = cube->GetOutput();
    if (!data) return false;

    // Apply rotation and translation
    auto transform = vtkSmartPointer<vtkTransform>::New();
    Eigen::Matrix3f rot = rotation.toRotationMatrix();
    double mat[16] = {rot(0, 0), rot(0, 1), rot(0, 2), translation.x(),
                      rot(1, 0), rot(1, 1), rot(1, 2), translation.y(),
                      rot(2, 0), rot(2, 1), rot(2, 2), translation.z(),
                      0,         0,         0,         1};
    transform->SetMatrix(mat);

    auto filter = vtkSmartPointer<vtkTransformPolyDataFilter>::New();
    filter->SetInputData(data);
    filter->SetTransform(transform);
    filter->Update();

    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(filter->GetOutput(), actor, false);
    actor->GetProperty()->SetRepresentationToSurface();
    actor->GetProperty()->SetColor(r, g, b);
    addActorToRenderer(actor, viewport);

    // Save the pointer/ID pair to the global actor map
    (*getShapeActorMap())[id] = actor;

    // Apply light properties
    applyLightPropertiesToActor(actor, id);

    return (true);
}

bool VtkVis::addOrientedCube(const ecvOrientedBBox& obb,
                             const std::string& id,
                             int viewport) {
    // Check to see if this ID entry already exists (has it been already added
    // to the visualizer?)
    VtkRendering::ShapeActorMap::iterator am_it = getShapeActorMap()->find(id);
    if (am_it != getShapeActorMap()->end()) {
        CVLog::Error(
                "[VtkVis::addCube] A shape with id <%s> already exists!"
                " Please choose a different id and retry.",
                id.c_str());
        return (false);
    }

    std::shared_ptr<cloudViewer::geometry::LineSet> linePoints =
            cloudViewer::geometry::LineSet::CreateFromOrientedBoundingBox(obb);
    vtkSmartPointer<vtkPolyData> data =
            VtkRendering::CreatePolyDataFromLineSet(*linePoints, false);
    if (!data) {
        return (false);
    }

    // Create an Actor
    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(data, actor);
    actor->GetProperty()->SetRepresentationToSurface();
    Eigen::Vector3d color = obb.GetColor();
    actor->GetProperty()->SetColor(color(0), color(1), color(2));
    actor->PickableOff();
    addActorToRenderer(actor, viewport);

    // Save the pointer/ID pair to the global actor map
    (*getShapeActorMap())[id] = actor;

    // Apply light properties
    applyLightPropertiesToActor(actor, id);

    return (true);
}

bool VtkVis::addCube(double xMin,
                     double xMax,
                     double yMin,
                     double yMax,
                     double zMin,
                     double zMax,
                     double r,
                     double g,
                     double b,
                     const std::string& id,
                     int viewport) {
    if (getShapeActorMap()->find(id) != getShapeActorMap()->end()) {
        CVLog::Error(
                "[VtkVis::addCube] A shape with id <%s> already exists! Please "
                "choose a different id and retry.",
                id.c_str());
        return false;
    }

    // Draw only the 12 bbox edges. vtkCubeSource wireframe also triangulates
    // each face and shows diagonal grid lines when the view rotates.
    auto pts = vtkSmartPointer<vtkPoints>::New();
    auto lines = vtkSmartPointer<vtkCellArray>::New();
    const double corners[8][3] = {
            {xMin, yMin, zMin}, {xMax, yMin, zMin}, {xMax, yMax, zMin},
            {xMin, yMax, zMin}, {xMin, yMin, zMax}, {xMax, yMin, zMax},
            {xMax, yMax, zMax}, {xMin, yMax, zMax},
    };
    for (const auto& c : corners) {
        pts->InsertNextPoint(c[0], c[1], c[2]);
    }
    static constexpr int kEdges[12][2] = {
            {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
            {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };
    for (const auto& edge : kEdges) {
        lines->InsertNextCell(2);
        lines->InsertCellPoint(edge[0]);
        lines->InsertCellPoint(edge[1]);
    }
    auto data = vtkSmartPointer<vtkPolyData>::New();
    data->SetPoints(pts);
    data->SetLines(lines);

    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(data, actor, false);
    actor->GetProperty()->SetRepresentationToWireframe();
    actor->GetProperty()->SetColor(r, g, b);
    actor->PickableOff();
    addActorToRenderer(actor, viewport);

    (*getShapeActorMap())[id] = actor;
    applyLightPropertiesToActor(actor, id);
    return true;
}

bool VtkVis::addLine(double x1,
                     double y1,
                     double z1,
                     double x2,
                     double y2,
                     double z2,
                     double r,
                     double g,
                     double b,
                     const std::string& id,
                     int viewport) {
    if (getShapeActorMap()->find(id) != getShapeActorMap()->end()) {
        CVLog::Error(
                "[VtkVis::addLine] A shape with id <%s> already exists! Please "
                "choose a different id and retry.",
                id.c_str());
        return false;
    }

    auto lineSource = vtkSmartPointer<vtkLineSource>::New();
    lineSource->SetPoint1(x1, y1, z1);
    lineSource->SetPoint2(x2, y2, z2);
    lineSource->Update();
    vtkSmartPointer<vtkPolyData> data = lineSource->GetOutput();
    if (!data) return false;

    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(data, actor, false);
    actor->GetProperty()->SetRepresentationToSurface();
    actor->GetProperty()->SetColor(r, g, b);
    addActorToRenderer(actor, viewport);

    (*getShapeActorMap())[id] = actor;
    applyLightPropertiesToActor(actor, id);
    return true;
}

bool VtkVis::addSphere(double cx,
                       double cy,
                       double cz,
                       double radius,
                       double r,
                       double g,
                       double b,
                       const std::string& id,
                       int viewport) {
    if (getShapeActorMap()->find(id) != getShapeActorMap()->end()) {
        CVLog::Error(
                "[VtkVis::addSphere] A shape with id <%s> already exists! "
                "Please choose a different id and retry.",
                id.c_str());
        return false;
    }

    auto sphereSource = vtkSmartPointer<vtkSphereSource>::New();
    sphereSource->SetCenter(cx, cy, cz);
    sphereSource->SetRadius(radius);
    sphereSource->Update();
    vtkSmartPointer<vtkPolyData> data = sphereSource->GetOutput();
    if (!data) return false;

    vtkSmartPointer<vtkPVLODActor> actor;
    VtkRendering::CreateActorFromVTKDataSet(data, actor, false);
    actor->GetProperty()->SetRepresentationToSurface();
    actor->GetProperty()->SetColor(r, g, b);
    addActorToRenderer(actor, viewport);

    (*getShapeActorMap())[id] = actor;
    applyLightPropertiesToActor(actor, id);
    return true;
}

bool VtkVis::addPointSprite(double cx,
                            double cy,
                            double cz,
                            float pointSizePixels,
                            double r,
                            double g,
                            double b,
                            const std::string& id,
                            int viewport) {
    if (getShapeActorMap()->find(id) != getShapeActorMap()->end()) {
        return false;
    }

    auto points = vtkSmartPointer<vtkPoints>::New();
    points->InsertNextPoint(cx, cy, cz);

    auto verts = vtkSmartPointer<vtkCellArray>::New();
    vtkIdType pid = 0;
    verts->InsertNextCell(1, &pid);

    auto polyData = vtkSmartPointer<vtkPolyData>::New();
    polyData->SetPoints(points);
    polyData->SetVerts(verts);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputData(polyData);

    auto actor = vtkSmartPointer<vtkPVLODActor>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetRepresentationToPoints();
    actor->GetProperty()->SetPointSize(pointSizePixels);
    actor->GetProperty()->SetRenderPointsAsSpheres(true);
    actor->GetProperty()->SetColor(r, g, b);
    actor->GetProperty()->SetLighting(false);
    addActorToRenderer(actor, viewport);

    (*getShapeActorMap())[id] = actor;
    return true;
}

/********************************Draw Entities*********************************/

/******************************** Entities Removement
 * *********************************/
bool VtkVis::hideShowActors(bool visibility,
                            const std::string& viewID,
                            int viewport) {
    int opacity = visibility ? 1 : 0;

    // Composite leaves: visibility is a per-block display attribute.
    if (m_compositeRegistry.containsLeaf(viewID)) {
        return m_compositeRegistry.setLeafVisibilityIfChanged(viewID,
                                                              visibility);
    }

    vtkActor* actor = getActorById(viewID);
    if (actor) {
        // Change-detecting write: an unconditional SetVisibility+Modified
        // on EVERY entity of EVERY pass kept re-dirtying VTK (and the
        // geometry-bounds cache) for unchanged state — the steady redraw
        // then paid full bound recomputes for nothing.
        if (actor->GetVisibility() == opacity) {
            return false;
        }
        actor->SetVisibility(opacity);
        actor->Modified();
        return true;
    }
    return false;
}

void VtkVis::hideShowActorsBySubstring(bool visibility,
                                       const std::string& substring,
                                       int viewport) {
    int vis = visibility ? 1 : 0;
    for (auto& pair : *shape_actor_map_) {
        if (pair.first.find(substring) != std::string::npos) {
            vtkActor* actor = vtkActor::SafeDownCast(pair.second);
            if (actor) {
                actor->SetVisibility(vis);
                actor->Modified();
            }
        }
    }
    for (auto& pair : *cloud_actor_map_) {
        if (pair.first.find(substring) != std::string::npos) {
            if (pair.second.actor) {
                pair.second.actor->SetVisibility(vis);
                pair.second.actor->Modified();
            }
        }
    }
    for (auto& pair : *getWidgetActorMap()) {
        if (pair.first.find(substring) != std::string::npos) {
            if (pair.second.widget) {
                visibility ? pair.second.widget->On()
                           : pair.second.widget->Off();
            }
        }
    }
}

void VtkVis::removeBySubstring(const std::string& substring, int viewport) {
    std::vector<std::string> toRemove;
    for (auto& pair : *shape_actor_map_) {
        if (pair.first.find(substring) != std::string::npos) {
            toRemove.push_back(pair.first);
        }
    }
    for (auto& id : toRemove) {
        removeShape(id, viewport);
    }

    toRemove.clear();
    for (auto& pair : *cloud_actor_map_) {
        if (pair.first.find(substring) != std::string::npos) {
            toRemove.push_back(pair.first);
        }
    }
    for (auto& id : toRemove) {
        removePointCloud(id, viewport);
    }

    toRemove.clear();
    for (auto& pair : *getWidgetActorMap()) {
        if (pair.first.find(substring) != std::string::npos) {
            toRemove.push_back(pair.first);
        }
    }
    for (auto& id : toRemove) {
        removeWidgets(id, viewport);
    }
}

void VtkVis::hideShowWidgets(bool visibility,
                             const std::string& viewID,
                             int viewport) {
    // Extra step: check if there is a widget with the same ID
    WidgetActorMap::iterator wa_it = getWidgetActorMap()->find(viewID);
    if (wa_it == getWidgetActorMap()->end()) return;

    assert(wa_it->second.widget);

    visibility ? wa_it->second.widget->On() : wa_it->second.widget->Off();
}

bool VtkVis::removeEntities(const CC_DRAW_CONTEXT& context) {
    std::string removeViewID = CVTools::FromQString(context.removeViewID);

    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print("[remove] type=%d id='%s' composite=%d",
                     static_cast<int>(context.removeEntityType),
                     removeViewID.c_str(),
                     m_compositeRegistry.containsLeaf(removeViewID) ? 1 : 0);
    }

    // Composite-group teardown is TYPE-AGNOSTIC and runs FIRST: the removed
    // container may be a plain ccHObject (LingbotMap's result group), whose
    // entity type maps to no switch case below — its aggregated camera
    // groups ("viewId#lwN") then survived EVERY removal and kept rendering
    // as an uncontrollable ghost population. hasCompositeGroupWithPrefix is
    // an O(groups) lookup and a no-op when nothing matches.
    if (hasCompositeGroupWithPrefix(removeViewID)) {
        // FULL teardown per group: removeCompositeGroupEntity takes the
        // group actor OUT of the renderer AND destroys the registry record.
        // The registry-only prefix delete left the actor rendering as an
        // uncontrollable ghost population (the "two camera sizes" report).
        for (const auto& gid :
             m_compositeRegistry.groupIdsWithPrefix(removeViewID)) {
            removeCompositeGroupEntity(gid, context.defaultViewPort);
        }
        removeCameraPlaneFacesByPrefix(removeViewID, context.defaultViewPort);
    }

    bool removeFlag = false;

    int viewport = context.defaultViewPort;
    switch (context.removeEntityType) {
        case ENTITY_TYPE::ECV_POINT_CLOUD: {
            RemoveDataAxesGrid(removeViewID);
            removePointClouds(removeViewID, viewport);
            removeFlag = true;
            break;
        }
        case ENTITY_TYPE::ECV_HIERARCHY_OBJECT: {
            // Composite teardown now runs type-agnostically above.
            // A folder may own dedicated camera sensors (below aggregation
            // threshold) whose face actors also carry the "#plane" suffix.
            removeCameraPlaneFacesByPrefix(removeViewID, viewport);
        } break;
        case ENTITY_TYPE::ECV_MESH: {
            RemoveDataAxesGrid(removeViewID);
            // Composite teardown FIRST: an aggregated leaf owns no actor-map
            // entries, so removeMesh alone was a silent no-op and the removed
            // mesh kept rendering as ghost geometry.
            removeCompositeLeafEntity(removeViewID, viewport);
            removeMesh(removeViewID, viewport);
            removePointClouds(removeViewID, viewport);
            removeFlag = true;
        } break;
        case ENTITY_TYPE::ECV_LINES_3D:
        case ENTITY_TYPE::ECV_POLYLINE_2D:
        case ENTITY_TYPE::ECV_SHAPE:
        case ENTITY_TYPE::ECV_SENSOR: {
            if (CVLog::diagnosticsEnabled()) {
                CVLog::Print("[remove] SENSOR dedicated=%d face=%d",
                             contains(removeViewID) ? 1 : 0,
                             contains(removeViewID + "#plane") ? 1 : 0);
            }
            // Camera-frustum leaves render as composite blocks (no shape
            // actor): without the leaf teardown a cleared sensor kept its
            // block rendering as ghost geometry. The near-plane face is a
            // DEDICATED actor ("#plane" suffix) — drop it with the wireframe.
            removeCompositeLeafEntity(removeViewID, viewport);
            removeShapes(removeViewID, viewport);
            if (contains(removeViewID + "#plane")) {
                removeShapes(removeViewID + "#plane", viewport);
            }
            removePointClouds(removeViewID, viewport);
            removeFlag = true;
        } break;
        case ENTITY_TYPE::ECV_2DLABLE:
        case ENTITY_TYPE::ECV_2DLABLE_VIEWPORT: {
            removeBySubstring(removeViewID, viewport);
            removeFlag = true;
            break;
        }
        case ENTITY_TYPE::ECV_TEXT3D: {
            removeText3D(removeViewID, viewport);
            removeFlag = true;
            break;
        }
        case ENTITY_TYPE::ECV_TEXT2D: {
            removeFlag = removeText2D(removeViewID, viewport);
            break;
        }
        case ENTITY_TYPE::ECV_CAPTION:
        case ENTITY_TYPE::ECV_SCALAR_BAR: {
            removeWidgets(removeViewID, viewport);
        } break;
        case ENTITY_TYPE::ECV_ALL: {
            removeALL(viewport);
            removeFlag = true;
            break;
        }
        default:
            break;
    }

    // The source-object registration (setCurrentSourceObject, used by mesh
    // AND camera aggregation) must not outlive the entity: a stale entry is
    // a dangling pointer that any later getSourceObject-based lookup (bounds,
    // eviction) would dereference.
    if (removeFlag) {
        removeSourceObject(removeViewID);
        // Evict shared-template polydata entries whose instance actors were
        // just removed (instance viewIDs are "<uniqueId>_<templateViewId>").
        // The cache is tiny (a handful of templates), so the scan is O(1)
        // in practice and keeps a destroyed template from being reused.
        for (auto it = m_templatePolyDataCache.begin();
             it != m_templatePolyDataCache.end();) {
            const std::string tid =
                    CVTools::FromQString(it->first->getViewId());
            if (removeViewID == tid ||
                (removeViewID.size() > tid.size() &&
                 removeViewID.compare(removeViewID.size() - tid.size(),
                                      tid.size(), tid) == 0 &&
                 removeViewID[removeViewID.size() - tid.size() - 1] == '_')) {
                it = m_templatePolyDataCache.erase(it);
            } else {
                ++it;
            }
        }
    }

    return removeFlag;
}

bool VtkVis::removeWidgets(const std::string& viewId, int viewport) {
    // Check to see if the given ID entry exists
    Visualization::WidgetActorMap::iterator wa_it = m_widget_map->find(viewId);

    if (wa_it == m_widget_map->end()) return (false);

    // Remove it from all renderers
    if (wa_it->second.widget) {
        // Remove the pointer/ID pair to the global actor map
        wa_it->second.widget->Off();
        m_widget_map->erase(wa_it);
        return (true);
    }
    return (false);
}

void VtkVis::removePointClouds(const std::string& viewId, int viewport) {
    // NOTE: no RemoveDataAxesGrid here — same reason as removeMesh; grid
    // lifecycle is owned by VtkVis::removeEntities.
    if (contains(viewId)) {
        removePointCloud(viewId, viewport);
    }

    std::string normalViewId = viewId + "-normal";
    if (contains(normalViewId)) {
        removePointCloud(normalViewId, viewport);
    }

    RemoveDataAxesGrid(viewId);
}

void VtkVis::removeShapes(const std::string& viewId, int viewport) {
    if (contains(viewId)) {
        removeShape(viewId, viewport);
    }
}

void VtkVis::removeCameraPlaneFacesByPrefix(const std::string& prefix,
                                            int viewport) {
    // Collect first: removeShape mutates the map we iterate.
    std::vector<std::string> matches;
    for (const auto& entry : *getShapeActorMap()) {
        const std::string& id = entry.first;
        // viewIDs are BARE decimal strings: a bare prefix compare would let
        // container "12" match camera "123"'s face. The prefix must be
        // followed EXACTLY by the "#plane" separator (same anchor rule as
        // CompositeBlockRegistry::groupKeyMatchesPrefix).
        if (id.size() > prefix.size() + 6 &&
            id.compare(0, prefix.size(), prefix) == 0 &&
            id[prefix.size()] == '#' &&
            id.compare(id.size() - 6, 6, "#plane") == 0) {
            matches.push_back(id);
        }
    }
    for (const auto& id : matches) {
        removeShape(id, viewport);
    }
}

void VtkVis::removeMesh(const std::string& viewId, int viewport) {
    // NOTE: no RemoveDataAxesGrid here — this function also runs on transient
    // per-actor redraws (drawMesh's visFiltering branch), which used to
    // destroy the entity's data axes grid on every redraw. Grid lifecycle is
    // owned by the real-removal path (VtkVis::removeEntities).
    if (contains(viewId)) {
        removePolygonMesh(viewId, viewport);
    }
}

void VtkVis::removeText3D(const std::string& viewId, int viewport) {
    if (contains(viewId)) {
        removeText3D(viewId, viewport);
    }
}

bool VtkVis::removeText2D(const std::string& viewId, int viewport) {
    // Only remove text actors keyed with composite IDs (e.g. "viewId#text"),
    // NOT the entity's own shape actor which shares the same plain viewId.
    // The old code called removeShapes(viewId) which incorrectly destroyed
    // polyline/sensor geometry actors that happened to have the same ID.
    std::string prefix = viewId + "#";
    std::vector<std::string> toRemove;
    for (const auto& kv : *shape_actor_map_) {
        if (kv.first.find(prefix) == 0) {
            toRemove.push_back(kv.first);
        }
    }
    for (const auto& id : toRemove) {
        removeShape(id, viewport);
    }
    return !toRemove.empty();
}

void VtkVis::removeALL(int viewport) {
    // Per-entity data axes grids are no longer cleared by the per-ID removal
    // helpers (transient redraws reuse them); sweep them explicitly here.
    for (auto& kv : m_dataAxesGridMap) {
        if (kv.second) {
            if (vtkRenderer* renderer = getCurrentRenderer()) {
                renderer->RemoveViewProp(kv.second);
            }
        }
    }
    m_dataAxesGridMap.clear();

    // Remove all point clouds (also removes normals and data axes grids)
    std::vector<std::string> cloudIds;
    for (const auto& kv : *cloud_actor_map_) cloudIds.push_back(kv.first);
    for (const auto& id : cloudIds) removePointClouds(id, viewport);

    // Remove all shapes (also removes data axes grids)
    std::vector<std::string> shapeIds;
    for (const auto& kv : *shape_actor_map_) shapeIds.push_back(kv.first);
    for (const auto& id : shapeIds) removeShapes(id, viewport);

    // Remove all coordinate systems
    if (coordinate_actor_map_) {
        std::vector<std::string> coordIds;
        for (const auto& kv : *coordinate_actor_map_)
            coordIds.push_back(kv.first);
        for (const auto& id : coordIds) {
            auto cit = coordinate_actor_map_->find(id);
            if (cit != coordinate_actor_map_->end()) {
                if (cit->second) removeActorFromRenderer(cit->second, viewport);
                coordinate_actor_map_->erase(cit);
            }
        }
    }

    // Remove all widgets
    if (m_widget_map) {
        std::vector<std::string> widgetIds;
        for (const auto& kv : *m_widget_map) widgetIds.push_back(kv.first);
        for (const auto& id : widgetIds) removeWidgets(id, viewport);
    }

    // Remove all props
    if (m_prop_map) {
        for (auto& kv : *m_prop_map) {
            if (kv.second) removeActorFromRenderer(kv.second, viewport);
        }
        m_prop_map->clear();
    }

    // Remove remaining data axes grids not already removed by cloud/shape
    // cleanup
    vtkRenderer* renderer = getCurrentRenderer(viewport);
    if (renderer) {
        for (auto& pair : m_dataAxesGridMap) {
            if (pair.second) {
                renderer->RemoveViewProp(pair.second);
            }
        }
    }
    m_dataAxesGridMap.clear();

    // Clear transformation cache
    transformation_map_.clear();

    // Clear source object map (pointers to DB objects that may have been
    // deleted)
    m_sourceObjectMap.clear();

    // Safety sweep: remove any stray actors from all renderers that aren't
    // infrastructure (center axes).  This catches actors that slipped through
    // the tracked maps above.
    getRendererCollection()->InitTraversal();
    vtkRenderer* ren = nullptr;
    while ((ren = getRendererCollection()->GetNextItem()) != nullptr) {
        vtkPropCollection* props = ren->GetViewProps();
        if (!props) continue;

        std::vector<vtkProp*> toRemove;
        props->InitTraversal();
        vtkProp* prop = nullptr;
        while ((prop = props->GetNextProp()) != nullptr) {
            if (prop == static_cast<vtkProp*>(m_centerAxes.GetPointer()))
                continue;
            toRemove.push_back(prop);
        }
        for (vtkProp* p : toRemove) {
            ren->RemoveViewProp(p);
        }
    }

    GeometryBoundsDirty = true;
}
/******************************** Entities Removement
 * *********************************/

/******************************** Entities Setting
 * *********************************/
void VtkVis::setPointCloudUniqueColor(
        double r, double g, double b, const std::string& viewID, int viewport) {
    if (contains(viewID)) {
        setPointCloudRenderingProperties(PCL_VISUALIZER_COLOR, r, g, b, viewID,
                                         viewport);
    }
}

void VtkVis::resetScalarColor(const std::string& viewID,
                              bool flag /* = true*/,
                              int viewport /* = 0*/) {
    vtkPVLODActor* actor = vtkPVLODActor::SafeDownCast(getActorById(viewID));

    if (actor) {
        vtkMapper* mapper = actor->GetMapper();
        // Early-out when the scalar visibility already matches: avoids a
        // needless actor->Modified() on every plain scene redraw (large
        // multi-entity scenes pay this per entity per redraw).
        if (mapper && mapper->GetScalarVisibility() == (flag ? 1 : 0)) {
            return;
        }
        if (flag) {
            actor->GetMapper()->ScalarVisibilityOn();
        } else {
            actor->GetMapper()->ScalarVisibilityOff();
        }
        actor->Modified();
    }
}

void VtkVis::setShapeUniqueColor(
        float r, float g, float b, const std::string& viewID, int viewport) {
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const double color[3] = {r, g, b};
        m_compositeRegistry.setLeafColor(viewID, color);
        auto key = m_leafGeometryKey.find(viewID);
        if (key != m_leafGeometryKey.end())
            key->second.lineColor = (unsigned(std::lround(r * 255)) << 16) |
                                    (unsigned(std::lround(g * 255)) << 8) |
                                    unsigned(std::lround(b * 255));
        return;
    }
    if (contains(viewID)) {
        setShapeRenderingProperties(PCL_VISUALIZER_COLOR, r, g, b, viewID,
                                    viewport);
    }
}

void VtkVis::setPointSize(const unsigned char pointSize,
                          const std::string& viewID,
                          int viewport) {
    unsigned char size =
            std::max<unsigned char>(1, std::min<unsigned char>(pointSize, 16));
    if (contains(viewID)) {
        setPointCloudRenderingProperties(PCL_VISUALIZER_POINT_SIZE, size,
                                         viewID, viewport);
    }
}

void VtkVis::addScalarFieldToVTK(const std::string& viewID,
                                 ccPointCloud* cloud,
                                 int scalarFieldIndex,
                                 int viewport) {
    if (!contains(viewID) || !cloud) {
        return;
    }

    // Get scalar field
    cloudViewer::ScalarField* scalarField =
            cloud->getScalarField(scalarFieldIndex);
    if (!scalarField) {
        CVLog::Warning(
                "[VtkVis::addScalarFieldToVTK] Invalid scalar field index");
        return;
    }

    QString sfName = cloud->getScalarFieldName(scalarFieldIndex);
    std::string scalarFieldName = sfName.toStdString();

    // Get actor from cloud actor map
    VtkRendering::CloudActorMap::iterator am_it =
            getCloudActorMap()->find(viewID);
    if (am_it == getCloudActorMap()->end()) {
        return;
    }

    vtkActor* actor = am_it->second.actor;
    if (!actor) {
        return;
    }

    // Get mapper and polydata
    vtkMapper* mapper = actor->GetMapper();
    if (!mapper) {
        return;
    }

    vtkPolyData* polyData = vtkPolyData::SafeDownCast(mapper->GetInput());
    if (!polyData) {
        return;
    }

    vtkPointData* pointData = polyData->GetPointData();
    vtkDataArray* activeScalars = pointData->GetScalars();

    vtkDataArray* existingArray = pointData->GetArray(scalarFieldName.c_str());
    if (existingArray && existingArray->GetNumberOfComponents() == 1) {
        return;
    }

    // NOTE: We no longer remove old scalar field arrays here.
    // This ensures all scalar fields remain available for:
    // 1. Selection/extraction operations (Find Data feature)
    // 2. Tooltip display when switching between different SFs
    // 3. Export operations that need to preserve all field data
    // The small memory overhead of keeping these arrays is acceptable.

    // Extract scalar values directly from ccPointCloud
    vtkIdType numPoints = polyData->GetNumberOfPoints();
    vtkSmartPointer<vtkFloatArray> scalarArray =
            vtkSmartPointer<vtkFloatArray>::New();
    scalarArray->SetName(scalarFieldName.c_str());
    scalarArray->SetNumberOfComponents(1);
    scalarArray->SetNumberOfTuples(numPoints);

    // When SF hiding is active, VTK polydata has fewer points than the cloud.
    // Cc2Vtk::PointCloudToPolyData already built SF arrays with correct
    // indexing for the visible subset — skip redundant (and index-mismatched)
    // work here.
    unsigned cloudSize = cloud->size();
    if (static_cast<vtkIdType>(cloudSize) != numPoints) {
        return;
    }

    for (vtkIdType i = 0; i < numPoints; ++i) {
        float scalarValue = static_cast<float>(
                scalarField->getValue(static_cast<unsigned>(i)));
        scalarArray->SetValue(i, scalarValue);
    }

    // Add array to polydata (but do NOT set as active scalars to avoid
    // overriding rendering) The tooltip can access this array by name without
    // it being active
    pointData->AddArray(scalarArray);
    // NOTE: Do NOT call SetActiveScalars here - it would override PCL's RGB
    // rendering!

    // Add DatasetName to field data for tooltip display (ParaView style)
    vtkFieldData* fieldData = polyData->GetFieldData();
    if (fieldData) {
        vtkStringArray* datasetNameArray = vtkStringArray::SafeDownCast(
                fieldData->GetAbstractArray("DatasetName"));

        if (!datasetNameArray) {
            // DatasetName not yet added, create it
            datasetNameArray = vtkStringArray::New();
            datasetNameArray->SetName("DatasetName");
            datasetNameArray->SetNumberOfTuples(1);

            // Use cloud name as dataset name
            QString cloudName = cloud->getName();
            if (cloudName.isEmpty()) {
                cloudName = QString::fromStdString(viewID);
            }
            datasetNameArray->SetValue(0, cloudName.toStdString());
            fieldData->AddArray(datasetNameArray);
            datasetNameArray->Delete();
        }
    }
}

void VtkVis::syncAllScalarFieldsToVTK(const std::string& viewID,
                                      ccPointCloud* cloud,
                                      int viewport) {
    if (!contains(viewID) || !cloud) {
        return;
    }

    unsigned sfCount = cloud->getNumberOfScalarFields();
    if (sfCount == 0) {
        return;
    }

    // Sync each scalar field
    for (unsigned i = 0; i < sfCount; ++i) {
        addScalarFieldToVTK(viewID, cloud, static_cast<int>(i), viewport);
    }
}

void VtkVis::setCurrentSourceObject(ccHObject* obj, const std::string& viewID) {
    if (obj) {
        m_sourceObjectMap[viewID] = obj;

        // If it's a point cloud, automatically sync all scalar fields to VTK
        ccPointCloud* cloud = getSourceCloud(viewID);
        if (cloud) {
            syncAllScalarFieldsToVTK(viewID, cloud);
        }
    } else {
        // Remove from map if obj is null
        m_sourceObjectMap.erase(viewID);
    }
}

void VtkVis::removeSourceObject(const std::string& viewID) {
    m_sourceObjectMap.erase(viewID);
}

ccHObject* VtkVis::getSourceObject(const std::string& viewID) const {
    auto it = m_sourceObjectMap.find(viewID);
    if (it != m_sourceObjectMap.end()) {
        return it->second;
    }
    return nullptr;
}

ccPointCloud* VtkVis::getSourceCloud(const std::string& viewID) const {
    ccHObject* obj = getSourceObject(viewID);
    if (!obj) return nullptr;

    if (obj->isA(CV_TYPES::POINT_CLOUD)) {
        return static_cast<ccPointCloud*>(obj);
    }
    return nullptr;
}

ccMesh* VtkVis::getSourceMesh(const std::string& viewID) const {
    ccHObject* obj = getSourceObject(viewID);
    if (!obj) return nullptr;

    if (obj->isKindOf(CV_TYPES::MESH)) {
        return static_cast<ccMesh*>(obj);
    }
    return nullptr;
}

bool VtkVis::hasSourceObject(const std::string& viewID) const {
    return m_sourceObjectMap.find(viewID) != m_sourceObjectMap.end();
}

void VtkVis::setScalarFieldName(const std::string& viewID,
                                const std::string& scalarName,
                                int viewport) {
    if (!contains(viewID)) {
        return;
    }

    // Get actor from cloud actor map
    VtkRendering::CloudActorMap::iterator am_it =
            getCloudActorMap()->find(viewID);
    if (am_it == getCloudActorMap()->end()) {
        return;
    }

    vtkActor* actor = am_it->second.actor;
    if (!actor) {
        return;
    }

    // Get mapper and polydata
    vtkMapper* mapper = actor->GetMapper();
    if (!mapper) {
        return;
    }

    vtkPolyData* polyData = vtkPolyData::SafeDownCast(mapper->GetInput());
    if (!polyData) {
        return;
    }

    vtkPointData* pointData = polyData->GetPointData();

    // Try to find an array with the scalar field name (actual scalar values)
    // This should be separate from the RGB array used for rendering
    vtkDataArray* scalarArray = pointData->GetArray(scalarName.c_str());

    if (scalarArray) {
        pointData->SetActiveScalars(scalarName.c_str());
    }
}

void VtkVis::setPointCloudOpacity(double opacity,
                                  const std::string& viewID,
                                  int viewport) {
    if (contains(viewID)) {
        double lastOpacity;
        getPointCloudRenderingProperties(VtkVis::PCL_VISUALIZER_OPACITY,
                                         lastOpacity, viewID);
        if (opacity != lastOpacity) {
            setPointCloudRenderingProperties(VtkVis::PCL_VISUALIZER_OPACITY,
                                             opacity, viewID, viewport);
        }
    }
}

void VtkVis::setShapeOpacity(double opacity,
                             const std::string& viewID,
                             int viewport) {
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const auto group = m_compositeRegistry.groupOfLeaf(viewID);
        if (opacity < 1.0 &&
            group.find("#facet-contour-") != std::string::npos) {
            evictCompositeLeaf(viewID, viewport);
        } else {
            m_compositeRegistry.setLeafOpacity(viewID, opacity);
            return;
        }
    }
    if (contains(viewID)) {
        auto* actor = getActorById(viewID);
        if (actor && actor->GetProperty()->GetOpacity() == opacity) return;
        setShapeRenderingProperties(VtkVis::PCL_VISUALIZER_OPACITY, opacity,
                                    viewID, viewport);
    }
}

void VtkVis::setMeshOpacity(double opacity,
                            const std::string& viewID,
                            int viewport) {
    // Composite leaves: opacity is a per-block display attribute.
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const auto group = m_compositeRegistry.groupOfLeaf(viewID);
        if (opacity < 1.0 && group.find("#facet-") != std::string::npos) {
            // Blended faces require the dedicated translucent ordering path.
            // Rebuild synchronously for property edits followed by Render().
            evictCompositeLeaf(viewID, viewport);
        } else {
            m_compositeRegistry.setLeafOpacity(viewID, opacity);
            return;
        }
    }

    vtkPVLODActor* lodActor = vtkPVLODActor::SafeDownCast(getActorById(viewID));
    vtkActor* actor = lodActor;
    if (!actor) {
        actor = vtkActor::SafeDownCast(getActorById(viewID));
    }
    if (!actor) {
        // An aggregated-evicted leaf owns no dedicated actor until its next
        // draw recreates one (the entity's opacity is re-applied then).
        // Persist the edit on the entity for that recreation instead of
        // warning about the transient state on every slider tick.
        if (ccHObject* obj = getSourceObject(viewID)) {
            obj->setOpacity(static_cast<float>(opacity));
            return;
        }
        CVLog::Warning("[VtkVis::setMeshOpacity] Mesh with id <%s> not found",
                       viewID.c_str());
        return;
    }

    const double prevOpacity = actor->GetProperty()->GetOpacity();
    if (std::abs(prevOpacity - opacity) < 1e-4) {
        return;
    }

    actor->GetProperty()->SetOpacity(opacity);

    if (opacity < 1.0) {
        actor->ForceTranslucentOn();
        actor->ForceOpaqueOff();

        vtkRenderer* renderer = getCurrentRenderer(viewport);
        if (renderer) {
            vtkRenderWindow* renderWindow = renderer->GetRenderWindow();
            if (renderWindow) {
                renderWindow->SetAlphaBitPlanes(1);
                renderWindow->SetMultiSamples(0);
            }
            if (!renderer->GetUseDepthPeeling()) {
                renderer->SetUseDepthPeeling(1);
                renderer->SetMaximumNumberOfPeels(4);
                renderer->SetOcclusionRatio(0.0);
            }
        }
    } else {
        actor->ForceTranslucentOff();
        actor->ForceOpaqueOn();

        vtkRenderer* renderer = getCurrentRenderer(viewport);
        if (renderer && renderer->GetUseDepthPeeling()) {
            bool anyTranslucent = false;
            if (auto* actors = renderer->GetActors()) {
                actors->InitTraversal();
                while (auto* a = actors->GetNextActor()) {
                    if (a != actor && a->GetProperty() &&
                        a->GetProperty()->GetOpacity() < 1.0 - 1e-4) {
                        anyTranslucent = true;
                        break;
                    }
                }
            }
            if (!anyTranslucent) {
                renderer->SetUseDepthPeeling(0);
            }
        }
    }

    actor->Modified();

    if (std::abs(prevOpacity - opacity) > 1e-6) {
        CVLog::PrintDebug("[VtkVis::setMeshOpacity] <%s> opacity: %.3f -> %.3f",
                          viewID.c_str(), prevOpacity, opacity);
    }
}

void VtkVis::rebuildAllLODMappers() {
    const double lodResolution = VtkRendering::GetLODResolution();
    auto rebuildActor = [&](vtkPVLODActor* actor) {
        if (!actor || !actor->GetMapper()) return;
        vtkDataSet* data = vtkDataSet::SafeDownCast(
                actor->GetMapper()->GetInputDataObject(0, 0));
        if (data) {
            VtkRendering::BuildAndAttachLODMapperSync(actor, data,
                                                      lodResolution);
        }
    };

    for (auto& kv : *cloud_actor_map_) {
        rebuildActor(kv.second.actor);
    }
    for (auto& kv : *shape_actor_map_) {
        rebuildActor(vtkPVLODActor::SafeDownCast(kv.second));
    }
    for (auto& kv : *coordinate_actor_map_) {
        rebuildActor(vtkPVLODActor::SafeDownCast(kv.second));
    }
}

void VtkVis::setShapeShadingMode(SHADING_MODE mode,
                                 const std::string& viewID,
                                 int viewport) {
    if (contains(viewID)) {
        setShapeRenderingProperties(VtkVis::PCL_VISUALIZER_SHADING, mode,
                                    viewID, viewport);
    }
}

void VtkVis::setMeshShadingMode(SHADING_MODE mode,
                                const std::string& viewID,
                                int viewport) {
    // Composite leaves share the group actor: a per-entity shading write
    // here would restyle every sibling block (e.g. Render Options applied
    // to one aggregated leaf repainting the whole group). Their
    // interpolation is owned by the (re)block path — always Gouraud — and
    // the entity's normals state is enforced by the aggregation gate,
    // which evicts normals-off leaves to dedicated Flat actors.
    if (m_compositeRegistry.containsLeaf(viewID)) {
        return;
    }
    vtkActor* actor = actorForRenderingProperties(viewID);
    if (!actor) {
        CVLog::Warning(
                "[VtkVis::SetMeshRenderingMode] Requested viewID not found, "
                "please check again...");
        return;
    }

    // Unchanged-interpolation early-out: the draw sync calls this per frame
    // for every dedicated mesh; an unconditional write would Modified() the
    // actor (and re-evaluate shaders) on every pass.
    const int targetInterpolation =
            (mode == SHADING_MODE::ECV_SHADING_FLAT
                     ? VTK_FLAT
                     : (mode == SHADING_MODE::ECV_SHADING_GOURAUD ? VTK_GOURAUD
                                                                  : VTK_PHONG));
    if (actor->GetProperty()->GetInterpolation() == targetInterpolation) {
        return;
    }
    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print("[shading] leaf '%s' interpolation -> %d", viewID.c_str(),
                     targetInterpolation);
    }

    switch (mode) {
        case SHADING_MODE::ECV_SHADING_FLAT: {
            actor->GetProperty()->SetInterpolationToFlat();
            break;
        }
        case SHADING_MODE::ECV_SHADING_GOURAUD: {
            if (!actor->GetMapper()->GetInput()->GetPointData()->GetNormals()) {
                CVLog::Warning(
                        "[VtkVis::setMeshShadingMode] Normals do not exist in "
                        "the dataset, but Gouraud shading was requested. "
                        "Estimating normals...");
                vtkSmartPointer<vtkPolyDataNormals> normals =
                        vtkSmartPointer<vtkPolyDataNormals>::New();
                normals->SetInputConnection(actor->GetMapper()
                                                    ->GetInputAlgorithm()
                                                    ->GetOutputPort());
                vtkDataSetMapper::SafeDownCast(actor->GetMapper())
                        ->SetInputConnection(normals->GetOutputPort());
            }
            actor->GetProperty()->SetInterpolationToGouraud();
            break;
        }
        case SHADING_MODE::ECV_SHADING_PHONG: {
            if (!actor->GetMapper()->GetInput()->GetPointData()->GetNormals()) {
                CVLog::Warning(
                        "[VtkVis::setShapeRenderingProperties] "
                        "Normals do not exist in "
                        "the dataset, but Phong shading was requested. "
                        "Estimating normals...");
                vtkSmartPointer<vtkPolyDataNormals> normals =
                        vtkSmartPointer<vtkPolyDataNormals>::New();
                normals->SetInputConnection(actor->GetMapper()
                                                    ->GetInputAlgorithm()
                                                    ->GetOutputPort());
                vtkDataSetMapper::SafeDownCast(actor->GetMapper())
                        ->SetInputConnection(normals->GetOutputPort());
            }
            actor->GetProperty()->SetInterpolationToPhong();
            break;
        }
    }
    actor->Modified();
}

void VtkVis::setMeshRenderingMode(MESH_RENDERING_MODE mode,
                                  const std::string& viewID,
                                  int viewport) {
    // Composite leaves render through the group's shared SURFACE material:
    // per-block representation does not exist in VTK composite attributes.
    // An unstyled (surface) sync must stay a no-op — resolving the actor
    // here would un-aggregate the leaf for nothing. Only a genuine
    // non-surface per-entity mode un-aggregates it (via
    // actorForRenderingProperties below).
    if (m_compositeRegistry.containsLeaf(viewID) &&
        mode == MESH_RENDERING_MODE::ECV_SURFACE_MODE) {
        return;
    }
    vtkActor* actor = actorForRenderingProperties(viewID);
    if (!actor) {
        CVLog::Warning(
                "[VtkVis::SetMeshRenderingMode] Requested viewID not found, "
                "please check again...");
        return;
    }
    // Early-out when the representation already matches (plain scene redraws
    // call this for every entity; avoid a needless actor->Modified()).
    const int targetRepresentation =
            (mode == MESH_RENDERING_MODE::ECV_POINTS_MODE
                     ? VTK_POINTS
                     : (mode == MESH_RENDERING_MODE::ECV_WIREFRAME_MODE
                                ? VTK_WIREFRAME
                                : VTK_SURFACE));
    if (actor->GetProperty()->GetRepresentation() == targetRepresentation) {
        return;
    }
    switch (mode) {
        case MESH_RENDERING_MODE::ECV_POINTS_MODE: {
            actor->GetProperty()->SetRepresentationToPoints();
            break;
        }
        case MESH_RENDERING_MODE::ECV_WIREFRAME_MODE: {
            actor->GetProperty()->SetRepresentationToWireframe();
            break;
        }
        case MESH_RENDERING_MODE::ECV_SURFACE_MODE: {
            actor->GetProperty()->SetRepresentationToSurface();
            break;
        }
    }
    actor->Modified();
}

void VtkVis::setMeshStippling(bool enabled,
                              const std::string& viewID,
                              int viewport) {
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const auto group = m_compositeRegistry.groupOfLeaf(viewID);
        const bool groupStippled =
                group.find("#facet-stipple-") != std::string::npos;
        if (enabled == groupStippled) return;
        // A per-leaf toggle must never alter the shared shader of siblings.
        evictCompositeLeaf(viewID, viewport);
    }
    vtkActor* actor = actorForRenderingProperties(viewID);
    if (!actor) return;

    ApplyPolygonStippling(
            actor, enabled && actor->GetProperty()->GetRepresentation() ==
                                      VTK_SURFACE);
}

namespace {

struct PGPreset {
    const char* shaderCode;
    float triangleScale;
};

static const PGPreset s_pgPresets[] = {
        // PG_GAUSSIAN_BLUR (0) -- built-in gaussian, nullptr shader
        {nullptr, 3.0f},
        // PG_SPHERE (1)
        {"//VTK::Color::Impl\n"
         "float dist = dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy);\n"
         "if (dist > 1.0) { discard; }\n"
         "else { float scale = (1.0 - dist);\n"
         "  ambientColor *= scale; diffuseColor *= scale; }\n",
         1.0f},
        // PG_BLACK_EDGED_CIRCLE (2)
        {"//VTK::Color::Impl\n"
         "float dist = dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy);\n"
         "if (dist > 1.0) { discard; }\n"
         "else if (dist > 0.8) {\n"
         "  ambientColor = vec3(0.0,0.0,0.0);\n"
         "  diffuseColor = vec3(0.0,0.0,0.0); }\n",
         1.0f},
        // PG_PLAIN_CIRCLE (3)
        {"//VTK::Color::Impl\n"
         "float dist = dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy);\n"
         "if (dist > 1.0) { discard; }\n",
         1.0f},
        // PG_TRIANGLE (4) -- default triangle geometry
        {"//VTK::Color::Impl\n", 1.0f},
        // PG_SQUARE_OUTLINE (5)
        {"//VTK::Color::Impl\n"
         "if (abs(offsetVCVSOutput.x) > 2.2 || "
         "abs(offsetVCVSOutput.y) > 2.2) { discard; }\n"
         "if (abs(offsetVCVSOutput.x) < 1.5 && "
         "abs(offsetVCVSOutput.y) < 1.5) { discard; }\n",
         3.0f},
};

}  // namespace

void VtkVis::setPointGaussianRendering(bool enabled,
                                       double gaussianRadius,
                                       int shaderPreset,
                                       bool emissive,
                                       const char* scaleArray,
                                       const std::string& viewID,
                                       int viewport) {
    vtkActor* actor = getActorById(viewID);
    if (!actor) return;

    vtkMapper* currentMapper = actor->GetMapper();
    if (!currentMapper) return;

    vtkAlgorithmOutput* inputConn = currentMapper->GetInputConnection(0, 0);
    vtkPolyData* polyInput =
            vtkPolyData::SafeDownCast(currentMapper->GetInput());

    if (enabled) {
        int presetIdx = std::max(
                0,
                std::min(shaderPreset,
                         static_cast<int>(ccDrawableObject::PG_PRESET_COUNT) -
                                 1));
        const PGPreset& preset = s_pgPresets[presetIdx];

        auto* existingPG = vtkPointGaussianMapper::SafeDownCast(currentMapper);
        if (existingPG) {
            existingPG->SetScaleFactor(gaussianRadius);
            existingPG->SetSplatShaderCode(preset.shaderCode);
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
            existingPG->SetBoundScale(preset.triangleScale);
#else
            existingPG->SetTriangleScale(preset.triangleScale);
#endif
            // Per-point splat size from a point-data array (e.g. the "Scale"
            // field of imported gaussian splats); only set when non-empty —
            // VTK stores the name in a std::string, so nullptr is UB. When
            // absent the mapper falls back to the uniform ScaleFactor.
            if (scaleArray && *scaleArray) {
                existingPG->SetScaleArray(scaleArray);
            }
            if (emissive) {
                existingPG->EmissiveOn();
            } else {
                existingPG->EmissiveOff();
            }
            existingPG->Modified();
            applyLightPropertiesToActor(actor, viewID);
            return;
        }
        if (!polyInput && !inputConn) return;

        auto pgMapper = vtkSmartPointer<vtkPointGaussianMapper>::New();
        if (inputConn) {
            pgMapper->SetInputConnection(inputConn);
        } else {
            pgMapper->SetInputData(polyInput);
        }
        pgMapper->SetScaleFactor(gaussianRadius);
        pgMapper->SetSplatShaderCode(preset.shaderCode);
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
        pgMapper->SetBoundScale(preset.triangleScale);
#else
        pgMapper->SetTriangleScale(preset.triangleScale);
#endif
        if (scaleArray && *scaleArray) {
            pgMapper->SetScaleArray(scaleArray);
        }
        if (emissive) {
            pgMapper->EmissiveOn();
        } else {
            pgMapper->EmissiveOff();
        }
        if (currentMapper->GetLookupTable()) {
            pgMapper->SetLookupTable(currentMapper->GetLookupTable());
        }
        pgMapper->SetScalarVisibility(currentMapper->GetScalarVisibility());
        pgMapper->SetScalarMode(currentMapper->GetScalarMode());
        actor->SetMapper(pgMapper);
    } else {
        if (!vtkPointGaussianMapper::SafeDownCast(currentMapper)) {
            applyLightPropertiesToActor(actor, viewID);
            return;
        }
        auto stdMapper = vtkSmartPointer<vtkDataSetMapper>::New();
        if (inputConn) {
            stdMapper->SetInputConnection(inputConn);
        } else if (polyInput) {
            stdMapper->SetInputData(polyInput);
        }
        if (currentMapper->GetLookupTable()) {
            stdMapper->SetLookupTable(currentMapper->GetLookupTable());
        }
        stdMapper->SetScalarVisibility(currentMapper->GetScalarVisibility());
        stdMapper->SetScalarMode(currentMapper->GetScalarMode());
        actor->SetMapper(stdMapper);
    }
    applyLightPropertiesToActor(actor, viewID);
    actor->Modified();
}

void VtkVis::setLightMode(const std::string& viewID, int viewport) {
    vtkActor* actor = actorForRenderingProperties(viewID);
    if (actor) {
        // actor->GetProperty()->SetAmbient(1.0);
        actor->GetProperty()->SetLighting(false);
        actor->Modified();
    }
}

void VtkVis::setLineWidth(const unsigned char lineWidth,
                          const std::string& viewID,
                          int viewport) {
    unsigned char width =
            std::max<unsigned char>(1, std::min<unsigned char>(lineWidth, 16));
    if (m_compositeRegistry.containsLeaf(viewID) &&
        m_compositeRegistry.groupOfLeaf(viewID).find("#facet-contour-") !=
                std::string::npos &&
        actorForRenderingProperties(viewID)->GetProperty()->GetLineWidth() !=
                float(width)) {
        evictCompositeLeaf(viewID, viewport);
    }
    vtkActor* actor = actorForRenderingProperties(viewID);
    if (actor) {
        if (actor->GetProperty()->GetLineWidth() == float(width)) return;
        actor->GetProperty()->SetLineWidth(float(width));
        actor->Modified();
    }
}
/******************************** Entities Setting
 * *********************************/

/******************************** Camera Tools
 * *********************************/

namespace {

QJsonArray vec3ToJsonArray(const double v[3]) {
    QJsonArray a;
    a.append(v[0]);
    a.append(v[1]);
    a.append(v[2]);
    return a;
}

void readVec3(const QJsonObject& obj, const char* key, double out[3]) {
    const QJsonArray a = obj[key].toArray();
    if (a.size() >= 3) {
        out[0] = a.at(0).toDouble();
        out[1] = a.at(1).toDouble();
        out[2] = a.at(2).toDouble();
    }
}

}  // namespace

QJsonObject VtkVis::CameraParams::toJson(const CameraParams& p) {
    QJsonObject o;
    o[QStringLiteral("pos")] = vec3ToJsonArray(p.pos);
    o[QStringLiteral("focal")] = vec3ToJsonArray(p.focal);
    o[QStringLiteral("view")] = vec3ToJsonArray(p.view);
    o[QStringLiteral("fovy")] = p.fovy;
    o[QStringLiteral("parallelProjection")] = p.parallelProjection;
    o[QStringLiteral("parallelScale")] = p.parallelScale;
    return o;
}

VtkVis::CameraParams VtkVis::CameraParams::fromJson(const QJsonObject& obj) {
    CameraParams p;
    readVec3(obj, "pos", p.pos);
    readVec3(obj, "focal", p.focal);
    readVec3(obj, "view", p.view);
    if (obj.contains(QStringLiteral("fovy"))) {
        p.fovy = obj[QStringLiteral("fovy")].toDouble(p.fovy);
    }
    if (obj.contains(QStringLiteral("parallelProjection"))) {
        p.parallelProjection = obj[QStringLiteral("parallelProjection")].toBool(
                p.parallelProjection);
    }
    if (obj.contains(QStringLiteral("parallelScale"))) {
        p.parallelScale =
                obj[QStringLiteral("parallelScale")].toDouble(p.parallelScale);
    }
    return p;
}

QJsonObject VtkVis::saveCameraToJson(int viewport) {
    return CameraParams::toJson(getCamera(viewport));
}

bool VtkVis::loadCameraFromJson(const QJsonObject& obj, int viewport) {
    if (obj.isEmpty()) return false;
    CameraParams p = CameraParams::fromJson(obj);
    setCameraPosition(p.pos[0], p.pos[1], p.pos[2], p.focal[0], p.focal[1],
                      p.focal[2], p.view[0], p.view[1], p.view[2], viewport);
    if (p.parallelProjection) {
        setOrthoProjection(viewport);
        setParallelScale(p.parallelScale, viewport);
    } else {
        setPerspectiveProjection(viewport);
        setCameraViewAngle(p.fovy * 180.0 / M_PI, viewport);
    }
    resetCameraClippingRange(viewport);
    UpdateScreen();
    return true;
}

VtkVis::CameraParams VtkVis::getCamera(int viewport) {
    CameraParams camera;
    vtkSmartPointer<vtkCamera> vtkCam = getVtkCamera(viewport);
    if (vtkCam) {
        double pos[3], focal[3], viewUp[3], clipRange[2];
        vtkCam->GetPosition(pos);
        vtkCam->GetFocalPoint(focal);
        vtkCam->GetViewUp(viewUp);
        vtkCam->GetClippingRange(clipRange);

        std::copy(pos, pos + 3, camera.pos);
        std::copy(focal, focal + 3, camera.focal);
        std::copy(viewUp, viewUp + 3, camera.view);
        camera.clip[0] = clipRange[0];
        camera.clip[1] = clipRange[1];
        camera.fovy = vtkCam->GetViewAngle() * M_PI / 180.0;
        camera.parallelProjection = vtkCam->GetParallelProjection() != 0;
        camera.parallelScale = vtkCam->GetParallelScale();
    }
    return camera;
}

vtkSmartPointer<vtkCamera> VtkVis::getVtkCamera(int viewport) {
    vtkRenderer* ren = getCurrentRenderer(viewport);
    return ren ? ren->GetActiveCamera() : nullptr;
}

// ----------------------------------------------------------------
// Camera undo / redo
// ----------------------------------------------------------------

void VtkVis::setUndoManager(ecvUndoManager* mgr) { m_undoManager = mgr; }

void VtkVis::applyCameraState(const ecvCameraState& state, int viewport) {
    vtkRenderer* ren = getCurrentRenderer(viewport);
    if (!ren) return;
    vtkCamera* cam = ren->GetActiveCamera();
    if (!cam) return;
    cam->SetPosition(state.pos);
    cam->SetFocalPoint(state.focal);
    cam->SetViewUp(state.view);
    cam->SetClippingRange(state.clip);
    cam->SetViewAngle(state.fovy);
    if (state.parallelProjection) {
        cam->ParallelProjectionOn();
        cam->SetParallelScale(state.parallelScale);
    } else {
        cam->ParallelProjectionOff();
    }
    ren->ResetCameraClippingRange();
    UpdateScreen();
}

namespace {

inline ecvCameraState cameraParamsToUndoState(const VtkVis::CameraParams& p) {
    ecvCameraState s;
    std::copy(p.pos, p.pos + 3, s.pos);
    std::copy(p.focal, p.focal + 3, s.focal);
    std::copy(p.view, p.view + 3, s.view);
    s.clip[0] = p.clip[0];
    s.clip[1] = p.clip[1];
    // ecvCameraState::fovy is stored in degrees (matches vtkCamera
    // SetViewAngle)
    s.fovy = p.fovy * 180.0 / M_PI;
    s.parallelProjection = p.parallelProjection;
    s.parallelScale = p.parallelScale;
    return s;
}

}  // namespace

void VtkVis::pushCameraState() {
    if (m_inCameraUndoRedo) return;

    vtkSmartPointer<vtkCamera> cam = getVtkCamera(0);
    if (!cam) return;

    CameraParams state = getCamera(0);
    if (!m_cameraUndoStack.empty()) {
        const auto& top = m_cameraUndoStack.back();
        auto eq = [](const double* a, const double* b, int n) {
            for (int i = 0; i < n; ++i)
                if (std::abs(a[i] - b[i]) > 1e-12) return false;
            return true;
        };
        if (eq(top.pos, state.pos, 3) && eq(top.focal, state.focal, 3) &&
            eq(top.view, state.view, 3))
            return;
    }

    const bool hadPrior = !m_cameraUndoStack.empty();
    CameraParams beforeParams{};
    if (hadPrior) beforeParams = m_cameraUndoStack.back();

    m_cameraUndoStack.push_back(state);
    while (static_cast<int>(m_cameraUndoStack.size()) > CAMERA_STACK_DEPTH) {
        m_cameraUndoStack.pop_front();
    }
    m_cameraRedoStack.clear();

    if (m_undoManager && hadPrior) {
        m_inCameraUndoRedo = true;
        ecvCameraState before = cameraParamsToUndoState(beforeParams);
        ecvCameraState after = cameraParamsToUndoState(state);
        m_undoManager->push(new ecvCameraUndoCommand(
                before, after,
                [this](const ecvCameraState& cs) { applyCameraState(cs); },
                QStringLiteral("Camera")));
        m_inCameraUndoRedo = false;
    }
}

bool VtkVis::canCameraUndo() const { return m_cameraUndoStack.size() > 0; }

bool VtkVis::canCameraRedo() const { return !m_cameraRedoStack.empty(); }

static void applyCameraParamsToVtk(vtkCamera* cam,
                                   const VtkVis::CameraParams& state) {
    cam->SetPosition(state.pos);
    cam->SetFocalPoint(state.focal);
    cam->SetViewUp(state.view);
    cam->SetClippingRange(state.clip);
    cam->SetViewAngle(state.fovy * 180.0 / M_PI);
    cam->SetParallelProjection(state.parallelProjection ? 1 : 0);
    cam->SetParallelScale(state.parallelScale);
}

void VtkVis::cameraUndo() {
    if (!canCameraUndo()) return;
    m_inCameraUndoRedo = true;

    m_cameraRedoStack.push_back(getCamera(0));
    CameraParams state = m_cameraUndoStack.back();
    m_cameraUndoStack.pop_back();

    vtkSmartPointer<vtkCamera> cam = getVtkCamera(0);
    if (cam) {
        applyCameraParamsToVtk(cam, state);
        UpdateScreen();
    }
    m_inCameraUndoRedo = false;
}

void VtkVis::cameraRedo() {
    if (!canCameraRedo()) return;
    m_inCameraUndoRedo = true;

    m_cameraUndoStack.push_back(getCamera(0));
    CameraParams state = m_cameraRedoStack.back();
    m_cameraRedoStack.pop_back();

    vtkSmartPointer<vtkCamera> cam = getVtkCamera(0);
    if (cam) {
        applyCameraParamsToVtk(cam, state);
        UpdateScreen();
    }
    m_inCameraUndoRedo = false;
}

void VtkVis::setModelViewMatrix(const ccGLMatrixd& viewMat,
                                int viewport /* = 0*/) {
    getVtkCamera(viewport)->SetModelTransformMatrix(viewMat.data());
}

void VtkVis::setParallelScale(double scale, int viewport) {
    vtkSmartPointer<vtkCamera> cam = getVtkCamera(viewport);
    int flag = cam->GetParallelProjection();
    if (flag) {
        cam->SetParallelScale(scale);
        cam->Modified();
    }
}

double VtkVis::getParallelScale(int viewport) {
    return this->getVtkCamera(viewport)->GetParallelScale();
}

void VtkVis::setOrthoProjection(int viewport) {
    vtkSmartPointer<vtkCamera> cam = getVtkCamera(viewport);
    if (!cam) return;
    int flag = cam->GetParallelProjection();
    if (!flag) {
        cam->SetParallelProjection(true);
        auto* ren = getCurrentRenderer();
        if (ren) ren->SetActiveCamera(cam);
        UpdateScreen();
    }
}

void VtkVis::setPerspectiveProjection(int viewport) {
    vtkSmartPointer<vtkCamera> cam = getVtkCamera(viewport);
    if (!cam) return;
    int flag = cam->GetParallelProjection();
    if (flag) {
        cam->SetParallelProjection(false);
        auto* ren = getCurrentRenderer();
        if (ren) ren->SetActiveCamera(cam);
        UpdateScreen();
    }
}

bool VtkVis::getPerspectiveState(int viewport) {
    return !getVtkCamera(viewport)->GetParallelProjection();
}

/******************************** Camera Tools
 * *********************************/

/******************************** Util Tools *********************************/
void VtkVis::setAreaPickingMode(bool state) {
    if (state) {
        if (m_currentMode == ORIENT_MODE) {
            m_currentMode = SELECT_MODE;
            // Save the point picker
            m_point_picker = static_cast<vtkPointPicker*>(
                    get3DInteractorStyle()->GetInteractor()->GetPicker());
            // Switch for an area picker
            m_area_picker = vtkSmartPointer<vtkAreaPicker>::New();
            get3DInteractorStyle()->GetInteractor()->SetPicker(m_area_picker);
        }
    } else {
        if (m_currentMode == SELECT_MODE) {
            m_currentMode = ORIENT_MODE;
            // Restore point picker
            get3DInteractorStyle()->GetInteractor()->SetPicker(m_point_picker);
        }
    }

    getRendererCollection()->Render();
    get3DInteractorStyle()->GetInteractor()->Render();
}

void VtkVis::toggleAreaPicking() {
    setAreaPickingEnabled(!isAreaPickingEnabled());
    if (this->ThreeDInteractorStyle) {
        if (!this->ThreeDInteractorStyle->GetInteractor() && interactor_) {
            interactor_->SetInteractorStyle(this->ThreeDInteractorStyle);
        }
        this->ThreeDInteractorStyle->toggleAreaPicking();
    }
}

void VtkVis::exitCallbackProcess() {
    if (interactor_) interactor_->ExitCallback();
}
/******************************** Util Tools *********************************/

/********************************MarkerAxes*********************************/
void VtkVis::showPclMarkerAxes(vtkRenderWindowInteractor* interactor) {
    if (!interactor) {
        interactor = getRenderWindowInteractor();
        if (!interactor) return;
    }
    showOrientationMarkerWidgetAxes(interactor);
}

void VtkVis::hidePclMarkerAxes() {
    // removeOrientationMarkerWidgetAxes();
    hideOrientationMarkerWidgetAxes();
    CVLog::PrintVerbose("Hide Orientation Marker Widget Axes!");
}

bool VtkVis::pclMarkerAxesShown() {
    return m_axes_widget != nullptr && m_axes_widget->GetEnabled();
}

void VtkVis::hideOrientationMarkerWidgetAxes() {
    if (m_axes_widget) {
        if (m_axes_widget->GetEnabled()) {
            m_axes_widget->SetEnabled(false);
            if (auto rw = getRenderWindow()) {
                rw->Render();
            }
            UpdateScreen();
        } else {
            CVLog::Warning(
                    "Orientation Widget Axes was already disabled, doing "
                    "nothing.");
        }
    } else {
        CVLog::Warning(
                "Attempted to delete Orientation Widget Axes which does not "
                "exist!");
    }
}

static int cameraOrientationWidgetPixelSize(int /*winW*/,
                                            int /*winH*/,
                                            double devicePixelRatio = 1.0) {
    // vtkCameraOrientationWidget::SetSize() operates in VTK render-window
    // pixels, and with QVTK HiDPI enabled the render window reports *device*
    // pixels on every platform (GetSize() == logical size * dpr on macOS
    // Retina as well). The 100 px design size is logical, so scale it like
    // every other display-space length in this file.
    const double dpr = std::max(1.0, devicePixelRatio);
    return std::max(64, static_cast<int>(std::round(100.0 * dpr)));
}

static void applyOrientationMarkerViewport(vtkOrientationMarkerWidget* widget,
                                           int winW,
                                           int winH,
                                           double dpr = 1.0) {
    if (!widget) return;
    if (winW < 2 || winH < 2) {
        widget->SetViewport(0.0, 0.0, 0.25, 0.25);
        return;
    }
    const int markerPx = cameraOrientationWidgetPixelSize(winW, winH, dpr) + 40;
    const double vx = std::min(0.35, static_cast<double>(markerPx) / winW);
    const double vy = std::min(0.35, static_cast<double>(markerPx) / winH);
    widget->SetViewport(0.0, 0.0, vx, vy);
}

void VtkVis::UpdateOrientationMarkerLayout() {
    if (!m_axes_widget) return;
    auto rw = getRenderWindow();
    if (!rw) return;
    int* winSize = rw->GetSize();
    if (!winSize) return;
    const double dpr = (m_ownerDisplay && m_ownerDisplay->asWidget())
                               ? m_ownerDisplay->asWidget()->devicePixelRatioF()
                               : 1.0;
    applyOrientationMarkerViewport(m_axes_widget, winSize[0], winSize[1], dpr);
}

void VtkVis::showOrientationMarkerWidgetAxes(
        vtkRenderWindowInteractor* interactor) {
    if (!m_axes_widget) {
        vtkSmartPointer<vtkPropAssembly> assembly =
                VtkRendering::CreateCoordinate(1.8, "X", "Y", "Z", "+X", "-X",
                                               "+Y", "-Y", "+Z", "-Z");
        m_axes_widget = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
        m_axes_widget->SetOutlineColor(0.2, 0.2, 0.2);
        m_axes_widget->SetOrientationMarker(assembly);
        m_axes_widget->SetInteractor(interactor);
        int winW = 800;
        int winH = 600;
        if (auto rw = getRenderWindow()) {
            if (int* winSize = rw->GetSize()) {
                winW = winSize[0];
                winH = winSize[1];
            }
        }
        applyOrientationMarkerViewport(m_axes_widget, winW, winH);
        m_axes_widget->SetEnabled(true);
        m_axes_widget->InteractiveOff();
        // Zoom=1.0 ensures the marker fills its viewport at a fixed scale,
        // independent of the main camera's ParallelScale / zoom level
        m_axes_widget->SetZoom(1.0);
    } else {
        m_axes_widget->SetInteractor(interactor);
        UpdateOrientationMarkerLayout();
        m_axes_widget->SetEnabled(true);
        CVLog::PrintVerbose("Show Orientation Marker Widget Axes!");
    }
    if (auto rw = getRenderWindow()) {
        rw->Render();
    }
    UpdateScreen();
}

void VtkVis::toggleOrientationMarkerWidgetAxes() {
    if (m_axes_widget) {
        if (m_axes_widget->GetEnabled()) {
            m_axes_widget->SetEnabled(false);
        } else {
            m_axes_widget->SetEnabled(true);
        }
        if (auto rw = getRenderWindow()) {
            rw->Render();
        }
        UpdateScreen();
    } else {
        CVLog::Warning(
                "Attempted to delete Orientation Widget Axes which does not "
                "exist!");
    }
}
/********************************MarkerAxes*********************************/

/********************************Actor
 * Function*********************************/
vtkRenderer* VtkVis::getCurrentRenderer(int viewport) {
    auto collection = getRendererCollection();
    if (!collection) {
        return nullptr;
    }

    int itemsNumber = collection->GetNumberOfItems();
    if (itemsNumber == 0) {
        return nullptr;
    }

    if (viewport == 0 || viewport + 1 > itemsNumber) {
        return collection->GetFirstRenderer();
    }

    collection->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = collection->GetNextItem())) {
        if (viewport == i) {
            return renderer;
        }
        ++i;
    }

    return collection->GetFirstRenderer();
}

// getPCLInteractorStyle removed - use get3DInteractorStyle() instead

vtkProp* VtkVis::getPropById(const std::string& viewId) {
    // Check to see if this ID entry already exists (has it been already added
    // to the visualizer?) Check to see if the given ID entry exists
    VtkRendering::CloudActorMap::iterator ca_it =
            getCloudActorMap()->find(viewId);
    // Extra step: check if there is a cloud with the same ID
    VtkRendering::ShapeActorMap::iterator am_it =
            getShapeActorMap()->find(viewId);

    bool shape = true;
    // Try to find a shape first
    if (am_it == getShapeActorMap()->end()) {
        // There is no cloud or shape with this ID, so just exit
        if (ca_it == getCloudActorMap()->end()) {
#ifdef QT_DEBUG
            CVLog::Error(
                    "[getActorById] Could not find any PointCloud or Shape "
                    "datasets with id <%s>!",
                    viewId.c_str());
#endif
            return nullptr;
        }

        // Cloud found, set shape to false
        shape = false;
    }

    vtkProp* prop;

    // Remove the pointer/ID pair to the global actor map
    if (shape) {
        prop = vtkPVLODActor::SafeDownCast(am_it->second);
        if (!prop) {
            prop = vtkActor::SafeDownCast(am_it->second);
        }
        if (!prop) {
            prop = vtkPropAssembly::SafeDownCast(am_it->second);
        }
    } else {
        prop = vtkPVLODActor::SafeDownCast(ca_it->second.actor);
        if (!prop) {
            prop = vtkActor::SafeDownCast(ca_it->second.actor);
        }
    }

    // Get the actor pointer

    if (!prop) return nullptr;

    return prop;
}

vtkSmartPointer<vtkPropCollection> VtkVis::getPropCollectionById(
        const std::string& viewId) {
    vtkSmartPointer<vtkPropCollection> collections =
            vtkSmartPointer<vtkPropCollection>::New();
    collections->InitTraversal();
    vtkProp* prop = getPropById(viewId);
    if (prop) {
        prop->InitPathTraversal();
        prop->GetActors(collections);
    }
    return collections;
}

vtkActor* VtkVis::getActorById(const std::string& viewId) {
    // Check to see if this ID entry already exists (has it been already added
    // to the visualizer?)
    // Check to see if the given ID entry exists
    VtkRendering::CloudActorMap::iterator ca_it =
            getCloudActorMap()->find(viewId);
    // Extra step: check if there is a cloud with the same ID
    VtkRendering::ShapeActorMap::iterator am_it =
            getShapeActorMap()->find(viewId);

    bool shape = true;
    // Try to find a shape first
    if (am_it == getShapeActorMap()->end()) {
        // There is no cloud or shape with this ID, so just exit
        if (ca_it == getCloudActorMap()->end()) {
#ifdef QT_DEBUG
            CVLog::Error(
                    "[getActorById] Could not find any PointCloud or Shape "
                    "datasets with id <%s>!",
                    viewId.c_str());
#endif
            return nullptr;
        }

        // Cloud found, set shape to false
        shape = false;
    }

    vtkActor* actor;

    // Remove the pointer/ID pair to the global actor map
    if (shape) {
        actor = vtkPVLODActor::SafeDownCast(am_it->second);
        if (!actor) {
            actor = vtkActor::SafeDownCast(am_it->second);
        }
    } else {
        actor = vtkPVLODActor::SafeDownCast(ca_it->second.actor);
        if (!actor) {
            actor = vtkActor::SafeDownCast(ca_it->second.actor);
        }
    }

    // Get the actor pointer

    if (!actor) return nullptr;

    return actor;
}

std::vector<VtkVis::RepresentationActor> VtkVis::representationActors(
        const std::string& viewId) {
    if (m_compositeRegistry.containsLeaf(viewId)) {
        const auto group = m_compositeRegistry.groupOfLeaf(viewId);
        auto* block = m_compositeRegistry.leafBlock(viewId);
        auto* actor = m_compositeRegistry.groupActor(group);
        return actor && block ? std::vector<RepresentationActor>{{actor, block}}
                              : std::vector<RepresentationActor>{};
    }
    std::vector<RepresentationActor> result;
    if (contains(viewId)) {
        if (auto* actor = getActorById(viewId))
            result.push_back({actor, nullptr});
    }
    for (const auto& group : m_compositeRegistry.groupIdsWithPrefix(viewId)) {
        if (auto* actor = m_compositeRegistry.groupActor(group))
            result.push_back({actor, nullptr});
    }
    return result;
}

std::vector<VtkVis::RepresentationActor> VtkVis::sourceRepresentationActors() {
    std::vector<RepresentationActor> result;
    for (const auto& entry : m_sourceObjectMap) {
        if (!entry.second || !entry.second->isVisible()) continue;
        const auto actors = representationActors(entry.first);
        result.insert(result.end(), actors.begin(), actors.end());
    }
    for (const auto& group : m_compositeRegistry.groupIds()) {
        if (auto* actor = m_compositeRegistry.groupActor(group))
            result.push_back({actor, nullptr});
    }
    return result;
}

vtkAbstractWidget* VtkVis::getWidgetById(const std::string& viewId) {
    // Extra step: check if there is a widget with the same ID
    WidgetActorMap::iterator wa_it = getWidgetActorMap()->find(viewId);
    if (wa_it == getWidgetActorMap()->end()) return nullptr;
    return wa_it->second.widget;
}

std::string VtkVis::getIdByPolyData(vtkPolyData* polyData) {
    if (!polyData) return std::string();

    auto matchPoly = [polyData](vtkPolyData* candidate) {
        if (!candidate) return false;
        if (candidate == polyData) return true;
        return candidate->GetNumberOfCells() == polyData->GetNumberOfCells() &&
               candidate->GetNumberOfPoints() == polyData->GetNumberOfPoints();
    };

    for (const auto& kv : *getCloudActorMap()) {
        vtkActor* reg = vtkActor::SafeDownCast(kv.second.actor);
        if (!reg || !reg->GetMapper()) continue;
        auto* poly = vtkPolyData::SafeDownCast(reg->GetMapper()->GetInput());
        if (matchPoly(poly)) return kv.first;
    }
    for (const auto& kv : *getShapeActorMap()) {
        vtkActor* reg = vtkActor::SafeDownCast(kv.second);
        if (!reg || !reg->GetMapper()) continue;
        auto* poly = vtkPolyData::SafeDownCast(reg->GetMapper()->GetInput());
        if (matchPoly(poly)) return kv.first;
    }
    return std::string();
}

namespace {

// Camera near-plane FACE actors are registered under a "#plane"-suffixed id
// (dedicated actor split from the wireframe for its own 50% opacity). Pick
// resolution maps props back to ENTITY ids, and Qt's toUInt() requires a
// fully-numeric string — the raw suffix would break the DB lookup and make
// cameras unpickable through their most visible geometry.
std::string stripPickSuffix(std::string id) {
    static constexpr char kSuffix[] = "#plane";
    constexpr size_t kSuffixLen = sizeof(kSuffix) - 1;
    if (id.size() > kSuffixLen &&
        id.compare(id.size() - kSuffixLen, kSuffixLen, kSuffix) == 0) {
        id.resize(id.size() - kSuffixLen);
    }
    return id;
}

}  // namespace

std::string VtkVis::selectionSourceId(vtkActor* actor,
                                      unsigned int blockIndex) {
    if (!actor) return {};
    const auto group = m_compositeRegistry.groupIdOfActor(actor);
    if (!group.empty()) {
        return m_compositeRegistry.leafAtFlatIndex(group, blockIndex);
    }
    for (const auto& entry : *getCloudActorMap()) {
        if (entry.second.actor == actor) return entry.first;
    }
    for (const auto& entry : *getShapeActorMap()) {
        if (entry.second == actor) return entry.first;
    }
    return {};
}

bool VtkVis::selectionRepresentation(const std::string& sourceId,
                                     vtkActor*& actor,
                                     vtkPolyData*& polyData,
                                     unsigned int& blockIndex) {
    actor = nullptr;
    polyData = nullptr;
    blockIndex = 0;
    if (m_compositeRegistry.containsLeaf(sourceId)) {
        const auto group = m_compositeRegistry.groupOfLeaf(sourceId);
        actor = m_compositeRegistry.groupActor(group);
        for (vtkIdType b = 0; b < m_compositeRegistry.leafSlotCount(group);
             ++b) {
            if (m_compositeRegistry.leafAtFlatIndex(group, b) != sourceId)
                continue;
            if (!m_compositeRegistry.blockVisible(group, b) ||
                !m_compositeRegistry.blockPickable(group, b))
                return false;
            polyData = vtkPolyData::SafeDownCast(
                    m_compositeRegistry.blockAtFlatIndex(group, b));
            blockIndex = static_cast<unsigned int>(b);
            break;
        }
    } else if (contains(sourceId)) {
        actor = getActorById(sourceId);
        if (actor && actor->GetMapper()) {
            polyData =
                    vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
        }
    }
    auto* renderer = getCurrentRenderer();
    return actor && polyData && actor->GetVisibility() &&
           actor->GetPickable() && renderer && renderer->HasViewProp(actor);
}

std::vector<VtkVis::SelectionDomainBlock> VtkVis::selectionDomain(
        const std::string& sourceId) {
    std::vector<SelectionDomainBlock> result;
    auto* renderer = getCurrentRenderer();
    if (!renderer) return result;
    if (m_compositeRegistry.containsLeaf(sourceId)) {
        const auto group = m_compositeRegistry.groupOfLeaf(sourceId);
        auto* actor = m_compositeRegistry.groupActor(group);
        if (!actor || !actor->GetVisibility() || !actor->GetPickable() ||
            !renderer->HasViewProp(actor))
            return result;
        // The producer owns every leaf slot, not only the hit ones.
        for (vtkIdType b = 0; b < m_compositeRegistry.leafSlotCount(group);
             ++b) {
            if (!m_compositeRegistry.blockVisible(group, b) ||
                !m_compositeRegistry.blockPickable(group, b))
                continue;
            auto* poly = vtkPolyData::SafeDownCast(
                    m_compositeRegistry.blockAtFlatIndex(group, b));
            if (!poly) continue;
            result.push_back({m_compositeRegistry.leafAtFlatIndex(group, b),
                              actor, poly, static_cast<unsigned int>(b)});
        }
        return result;
    }
    vtkActor* actor = nullptr;
    vtkPolyData* polyData = nullptr;
    unsigned int blockIndex = 0;
    if (selectionRepresentation(sourceId, actor, polyData, blockIndex))
        result.push_back({sourceId, actor, polyData, blockIndex});
    return result;
}

std::string VtkVis::getIdByActor(vtkProp* actor) {
    if (!actor) {
        return std::string();
    }

    auto cloudMap = getCloudActorMap();
    if (cloudMap) {
        for (const auto& kv : *cloudMap) {
            vtkProp* prop = kv.second.actor;
            if (prop && prop == actor) {
                return stripPickSuffix(kv.first);
            }
        }
    }

    auto shapeMap = getShapeActorMap();
    if (shapeMap) {
        for (const auto& kv : *shapeMap) {
            vtkProp* prop = kv.second;
            if (prop && prop == actor) {
                return stripPickSuffix(kv.first);
            }
        }
    }

    // Composite group actors: the caller gets the group id; leaf resolution
    // happens through pickLeafViewId's hardware COMPOSITE_INDEX pass.
    const std::string groupId =
            m_compositeRegistry.groupIdOfActor(vtkActor::SafeDownCast(actor));
    if (!groupId.empty()) {
        return groupId;
    }

    // HW selection may return a different vtkProp wrapper for the same dataset.
    vtkActor* pickedActor = vtkActor::SafeDownCast(actor);
    vtkPolyData* pickedPoly = nullptr;
    if (pickedActor && pickedActor->GetMapper()) {
        pickedPoly =
                vtkPolyData::SafeDownCast(pickedActor->GetMapper()->GetInput());
    }
    if (pickedPoly) {
        const std::string byPoly = getIdByPolyData(pickedPoly);
        if (!byPoly.empty()) return stripPickSuffix(byPoly);
    }

    return std::string();
}

bool VtkVis::removeActorFromRenderer(const vtkSmartPointer<vtkProp>& actor,
                                     int viewport) {
    vtkProp* actor_to_remove = vtkProp::SafeDownCast(actor);

    // Initialize traversal
    getRendererCollection()->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = getRendererCollection()->GetNextItem()) != nullptr) {
        if (viewport == 0) {
            renderer->RemoveViewProp(actor);
        } else if (viewport == i) {
            vtkPropCollection* props = renderer->GetViewProps();
            props->InitTraversal();
            vtkProp* current_prop = nullptr;
            while ((current_prop = props->GetNextProp()) != nullptr) {
                if (current_prop != actor_to_remove) continue;
                renderer->RemoveViewProp(actor);
                this->GeometryBoundsDirty = true;
                return true;
            }
        }
        ++i;
    }
    this->GeometryBoundsDirty = true;
    if (viewport == 0) return (true);
    return (false);
}

void VtkVis::addActorToRenderer(const vtkSmartPointer<vtkProp>& actor,
                                int viewport) {
    getRendererCollection()->InitTraversal();
    vtkRenderer* renderer = nullptr;
    int i = 0;
    while ((renderer = getRendererCollection()->GetNextItem()) != nullptr) {
        if (viewport == 0) {
            renderer->AddActor(actor);
        } else if (viewport == i) {
            renderer->AddActor(actor);
        }
        ++i;
    }
    this->GeometryBoundsDirty = true;
}

void VtkVis::UpdateScreen() {
    for (auto* view : ecvViewManager::instance().getAllViews()) {
        auto* glView = dynamic_cast<vtkGLView*>(view);
        if (glView && glView->getVisualizer3D() == this) {
            auto* w = glView->getVtkWidget();
            if (w) {
                w->makeCurrent();
                if (auto rw = w->renderWindow()) {
                    rw->Render();
                }
                w->update();
            }
            return;
        }
    }
    if (getRenderWindow()) {
        getRenderWindow()->Render();
    }
}

void VtkVis::setupInteractor(vtkRenderWindowInteractor* iren,
                             vtkRenderWindow* win) {
    interactor_ = iren;
    win->AlphaBitPlanesOff();
    win->PointSmoothingOff();
    win->LineSmoothingOff();
    win->PolygonSmoothingOff();
    win->SwapBuffersOn();
    win->SetStereoTypeToAnaglyph();

    iren->SetRenderWindow(win);
    if (ThreeDInteractorStyle) {
        iren->SetInteractorStyle(ThreeDInteractorStyle);
        ThreeDInteractorStyle->Initialize();
        ThreeDInteractorStyle->setRendererCollection(rens_);

        auto camUndoCb = vtkSmartPointer<vtkCallbackCommand>::New();
        camUndoCb->SetClientData(this);
        camUndoCb->SetCallback([](vtkObject*, unsigned long, void* cd, void*) {
            auto* self = static_cast<VtkVis*>(cd);
            if (self && !self->m_inCameraUndoRedo) {
                self->pushCameraState();
            }
        });
        ThreeDInteractorStyle->AddObserver(vtkCommand::StartInteractionEvent,
                                           camUndoCb);

        auto lodStartCb = vtkSmartPointer<vtkCallbackCommand>::New();
        lodStartCb->SetClientData(this);
        lodStartCb->SetCallback([](vtkObject*, unsigned long, void* cd, void*) {
            auto* self = static_cast<VtkVis*>(cd);
            if (!self || !self->rens_) return;
            const double geometrySizeMB =
                    VtkRendering::ComputeVisibleDataSizeMB(
                            *self->getCloudActorMap());
            if (VtkRendering::ShouldUseLODRendering(geometrySizeMB)) {
                VtkRendering::EnsureLODMappersForCloudActors(
                        *self->getCloudActorMap());
            }
            self->rens_->InitTraversal();
            vtkRenderer* ren = nullptr;
            while ((ren = self->rens_->GetNextItem()))
                VtkRendering::BeginInteractiveLOD(ren, geometrySizeMB);
        });
        ThreeDInteractorStyle->AddObserver(vtkCommand::StartInteractionEvent,
                                           lodStartCb);

        auto lodEndCb = vtkSmartPointer<vtkCallbackCommand>::New();
        lodEndCb->SetClientData(this);
        lodEndCb->SetCallback([](vtkObject*, unsigned long, void* cd, void*) {
            auto* self = static_cast<VtkVis*>(cd);
            if (!self || !self->rens_) return;
            self->rens_->InitTraversal();
            vtkRenderer* ren = nullptr;
            while ((ren = self->rens_->GetNextItem()))
                VtkRendering::EndInteractiveLOD(ren);
        });
        ThreeDInteractorStyle->AddObserver(vtkCommand::EndInteractionEvent,
                                           lodEndCb);
    }
    iren->SetDesiredUpdateRate(VtkRendering::GetStillUpdateRate());
    iren->Initialize();

    auto pp = vtkSmartPointer<vtkPointPicker>::New();
    // VTK default tolerance (0.025 of the viewport diagonal); inflating it
    // trades pick precision for hit rate — the tolerance-based software pick
    // has no occlusion test, so a wide tolerance returns points far from the
    // clicked pixel. Precision matters here; keep the default.
    iren->SetPicker(pp);
}
/********************************Actor
 * Function*********************************/

/********************************Interactor
 * Function*********************************/

void VtkVis::registerKeyboard() {
    m_cloud_mutex.lock();
    auto cb = vtkSmartPointer<vtkCallbackCommand>::New();
    cb->SetClientData(this);
    cb->SetCallback(&VtkVis::OnKeyPress);
    if (interactor_) interactor_->AddObserver(vtkCommand::KeyPressEvent, cb);
    CVLog::PrintVerbose(
            "[annotation keyboard Event] press Delete to remove annotations");
    m_cloud_mutex.unlock();
}

void VtkVis::registerMouse() {
    m_cloud_mutex.lock();
    auto cb = vtkSmartPointer<vtkCallbackCommand>::New();
    cb->SetClientData(this);
    cb->SetCallback(&VtkVis::OnRightButtonPress);
    if (interactor_)
        interactor_->AddObserver(vtkCommand::RightButtonPressEvent, cb);
    CVLog::PrintVerbose(
            "[annotation mouse Event] click right button to pick annotation");
    m_cloud_mutex.unlock();
}

void VtkVis::registerPointPicking() {
    m_cloud_mutex.lock();
    auto cb = vtkSmartPointer<vtkCallbackCommand>::New();
    cb->SetClientData(this);
    cb->SetCallback(&VtkVis::OnPointPicking);
    if (interactor_) interactor_->AddObserver(vtkCommand::EndPickEvent, cb);
    CVLog::PrintVerbose(
            "[global pointPicking] SHIFT + left click to select a point!");
    m_cloud_mutex.unlock();
}

void VtkVis::registerInteractorStyle(bool useDefault) {
    if (useDefault) {
        if (this->ThreeDInteractorStyle) {
            vtkPVTrackballRotate* manip = vtkPVTrackballRotate::New();
            manip->SetButton(1);
            this->ThreeDInteractorStyle->AddManipulator(manip);
            manip->Delete();

            vtkPVTrackballZoom* manip2 = vtkPVTrackballZoom::New();
            manip2->SetButton(3);
            this->ThreeDInteractorStyle->AddManipulator(manip2);
            manip2->Delete();

            vtkTrackballPan* manip3 = vtkTrackballPan::New();
            manip3->SetButton(2);
            this->ThreeDInteractorStyle->AddManipulator(manip3);
            manip3->Delete();
        } else {
            CVLog::Warning("register default 3D interactor styles failed!");
        }

        if (this->TwoDInteractorStyle) {
            vtkTrackballPan* manip4 = vtkTrackballPan::New();
            manip4->SetButton(1);
            this->TwoDInteractorStyle->AddManipulator(manip4);
            manip4->Delete();

            vtkPVTrackballZoom* manip5 = vtkPVTrackballZoom::New();
            manip5->SetButton(3);
            this->TwoDInteractorStyle->AddManipulator(manip5);
            manip5->Delete();
        } else {
            CVLog::Warning("register default 2D interactor styles failed!");
        }
    } else {
        int manipulators[9];
        // left button
        manipulators[0] = 4;  // no special key -> Rotate
        manipulators[3] = 1;  // shift key -> Pan
        manipulators[6] = 3;  // ctrl key -> Roll(Spin)
        // middle button
        manipulators[1] = 1;  // no special key -> Pan
        manipulators[4] = 4;  // shift key -> Rotate
        manipulators[7] = 3;  // ctrl key -> Roll(Spin)
        // right button
        manipulators[2] = 2;  // no special key -> Zoom
        manipulators[5] = 1;  // shift key -> Pan
        manipulators[8] = 6;  // ctrl key -> Zoom to Mouse
        setCamera3DManipulators(manipulators);

        // left button
        manipulators[0] = 1;  // no special key -> Pan
        manipulators[3] = 2;  // shift key -> Zoom
        manipulators[6] = 3;  // ctrl key -> Roll(Spin)
        // middle button
        manipulators[1] = 3;  // no special key -> Roll(Spin)
        manipulators[4] = 2;  // shift key -> Zoom
        manipulators[7] = 1;  // ctrl key -> Pan
        // right button
        manipulators[2] = 2;  // no special key -> Zoom
        manipulators[5] = 6;  // shift key -> Zoom to Mouse
        manipulators[8] = 4;  // ctrl key -> Rotate
        setCamera2DManipulators(manipulators);
    }
}

void VtkVis::registerAreaPicking() {
    m_cloud_mutex.lock();
    auto cb = vtkSmartPointer<vtkCallbackCommand>::New();
    cb->SetClientData(this);
    cb->SetCallback(&VtkVis::OnAreaPicking);
    if (interactor_) interactor_->AddObserver(vtkCommand::EndPickEvent, cb);
    CVLog::PrintVerbose(
            "[global areaPicking] press A to start or ending picking!");
    m_cloud_mutex.unlock();
}

void VtkVis::OnPointPicking(vtkObject* caller,
                            unsigned long /*event_id*/,
                            void* client_data,
                            void* /*call_data*/) {
    auto* self = static_cast<VtkVis*>(client_data);
    if (!self || !self->m_pointPickingEnabled) return;

    auto* iren = vtkRenderWindowInteractor::SafeDownCast(caller);
    if (!iren) return;

    auto* picker = vtkPointPicker::SafeDownCast(iren->GetPicker());
    if (!picker) return;

    int idx = static_cast<int>(picker->GetPointId());
    if (idx == -1) return;

    double pos[3];
    picker->GetPickPosition(pos);
    CCVector3 picked_pt(static_cast<PointCoordinateType>(pos[0]),
                        static_cast<PointCoordinateType>(pos[1]),
                        static_cast<PointCoordinateType>(pos[2]));
    std::string id = self->pickItem(-1, -1, 3.0, 3.0);
    emit self->interactorPointPickedEvent(picked_pt, idx, id);
}

void VtkVis::OnAreaPicking(vtkObject* caller,
                           unsigned long /*event_id*/,
                           void* client_data,
                           void* /*call_data*/) {
    auto* self = static_cast<VtkVis*>(client_data);
    if (!self || !self->m_areaPickingEnabled) return;

    auto* iren = vtkRenderWindowInteractor::SafeDownCast(caller);
    if (!iren) return;

    auto* picker = vtkAreaPicker::SafeDownCast(iren->GetPicker());
    if (!picker) return;

    self->m_selected_slice.clear();
    auto* extract = picker->GetFrustum();
    if (!extract) return;

    vtkRenderer* ren = self->getRendererCollection()->GetFirstRenderer();
    if (!ren) return;

    auto props = ren->GetViewProps();
    props->InitTraversal();
    while (auto* prop = props->GetNextProp()) {
        auto* actor = vtkActor::SafeDownCast(prop);
        if (!actor || !actor->GetPickable() || !actor->GetVisibility() ||
            !actor->GetMapper())
            continue;
        auto* input = actor->GetMapper()->GetInput();
        if (!input) continue;
        auto* ds = vtkDataSet::SafeDownCast(input);
        if (!ds) continue;
        for (vtkIdType i = 0; i < ds->GetNumberOfPoints(); ++i) {
            double pt[3];
            ds->GetPoint(i, pt);
            if (extract->EvaluateFunction(pt) <= 0) {
                self->m_selected_slice.push_back(static_cast<int>(i));
            }
        }
    }

    if (self->m_selected_slice.empty()) return;
    emit self->interactorAreaPickedEvent(self->m_selected_slice);
}

void VtkVis::OnKeyPress(vtkObject* caller,
                        unsigned long /*event_id*/,
                        void* client_data,
                        void* /*call_data*/) {
    auto* self = static_cast<VtkVis*>(client_data);
    if (!self) return;

    auto* iren = vtkRenderWindowInteractor::SafeDownCast(caller);
    if (!iren) return;

    std::string key = iren->GetKeySym() ? iren->GetKeySym() : "";
    if (!key.empty()) {
        emit self->interactorKeyboardEvent(key);
    }
}

void VtkVis::OnRightButtonPress(vtkObject* caller,
                                unsigned long /*event_id*/,
                                void* client_data,
                                void* /*call_data*/) {
    auto* self = static_cast<VtkVis*>(client_data);
    if (!self || !self->m_actorPickingEnabled) return;

    auto* iren = vtkRenderWindowInteractor::SafeDownCast(caller);
    if (!iren) return;

    int* pos = iren->GetEventPosition();
    vtkActor* pickedActor = self->pickActor(pos[0], pos[1]);
    if (pickedActor) {
        emit self->interactorPickedEvent(pickedActor);
    }
}

vtkActor* VtkVis::pickActor(double x, double y) {
    if (!m_propPicker) {
        m_propPicker = vtkSmartPointer<vtkPropPicker>::New();
    }

    auto* ren = getRendererCollection()->GetFirstRenderer();
    if (!ren) return nullptr;
    m_propPicker->Pick(x, y, 0, ren);
    return m_propPicker->GetActor();
}

vtkActor* VtkVis::actorForRenderingProperties(const std::string& viewID) {
    // Composite leaves resolve to the GROUP actor: the group carries one
    // shared material, and resolving here must never mutate the aggregation
    // (a resolve-time eviction oscillated with drawMesh's re-aggregation —
    // the leaves flipped dedicated/composite every frame). Styled leaves are
    // kept out of the group by drawMesh's aggregation gate instead, so the
    // sync below only ever writes default-valued state for them.
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const std::string groupId = m_compositeRegistry.groupOfLeaf(viewID);
        return m_compositeRegistry.groupActor(groupId);
    }
    return getActorById(viewID);
}

// VTK version guard: the composite pipeline needs VTK >= 9
// (composite polydata mapper + composite selection attributes). On older
// VTK the aggregation gate falls back to the pre-aggregation all-dedicated
// rendering — identical visuals, O(leaves) frame cost.
bool VtkVis::compositeRenderingSupported() {
#if VTK_MAJOR_VERSION >= 9
    return true;
#else
    return false;
#endif
}

void VtkVis::setSensorAggregationSuspended(bool suspended) {
    if (m_sensorAggregationSuspended == suspended) return;
    m_sensorAggregationSuspended = suspended;
    if (!suspended) {
        // Resuming: the next forced draw re-aggregates every visible camera
        // (the dedicated actors are replaced by blocks; hidden-by-state
        // cameras simply stay unregistered until they are shown).
        if (CVLog::diagnosticsEnabled()) {
            CVLog::Print(
                    "[replay] aggregation RESUMED (blocks rebuild on "
                    "next forced draw)");
        }
        return;
    }
    // Evict every camera composite leaf: the group actors would otherwise
    // keep rendering their blocks as ghost wireframes (hidden-by-replay
    // leaves never leave the screen, and the blocks have no face actor —
    // the "cameras are always there / some have no face" pair). Groups die
    // automatically with their last leaf (removeLeaf).
    for (const std::string& groupId : m_compositeRegistry.groupIds()) {
        // Camera-frustum groups are split per line width: "viewId#lwN".
        if (groupId.find("#lw") == std::string::npos) continue;
        const vtkIdType slotCount = m_compositeRegistry.leafSlotCount(groupId);
        for (vtkIdType i = 0; i < slotCount; ++i) {
            const std::string leafId =
                    m_compositeRegistry.leafAtFlatIndex(groupId, i);
            if (!leafId.empty()) {
                removeFromComposite(leafId, 0);
            }
        }
    }
    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print(
                "[replay] camera aggregation suspended -> dedicated actors");
    }
}

void VtkVis::removeCompositeLeafEntity(const std::string& leafId,
                                       int viewport) {
    if (!m_compositeRegistry.containsLeaf(leafId)) {
        return;
    }
    const std::string groupId = m_compositeRegistry.groupOfLeaf(leafId);
    vtkActor* doomedGroupActor =
            groupId.empty() ? nullptr : m_compositeRegistry.groupActor(groupId);
    std::string emptiedGroup;
    m_compositeRegistry.removeLeaf(leafId, &emptiedGroup);
    m_leafGeometryKey.erase(leafId);
    m_objectLightIntensity.erase(leafId);
    if (!emptiedGroup.empty() && doomedGroupActor) {
        removeActorFromRenderer(doomedGroupActor, viewport);
    }
}

void VtkVis::removeCompositeGroupEntity(const std::string& groupId,
                                        int viewport) {
    vtkActor* groupActor = m_compositeRegistry.groupActor(groupId);
    if (!groupActor) {
        return;
    }
    removeActorFromRenderer(groupActor, viewport);
    m_compositeRegistry.destroyGroup(groupId);
}

void VtkVis::removeFromComposite(const std::string& viewID, int viewport) {
    const std::string groupId = m_compositeRegistry.groupOfLeaf(viewID);
    vtkActor* doomedGroupActor =
            groupId.empty() ? nullptr : m_compositeRegistry.groupActor(groupId);
    std::string emptiedGroup;
    m_compositeRegistry.removeLeaf(viewID, &emptiedGroup);
    m_leafGeometryKey.erase(viewID);
    if (!emptiedGroup.empty() && doomedGroupActor) {
        removeActorFromRenderer(doomedGroupActor, viewport);
        // Destroy the EMPTY group's registry record too: the group actor is
        // now OUT of the renderer, and the rebuild path re-adds the actor
        // only when the group is NEW (groupNew == !hasGroup). Keeping the
        // empty record made every post-resume rebuild a silent no-op — the
        // blocks were registered onto an actor that was never in any
        // renderer, so the stopped-state baseline and the slider commits
        // could not bring a single frustum back (the "cameras never come
        // back after replay" regression).
        m_compositeRegistry.destroyGroup(emptiedGroup);
    }
    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print(
                "[composite] leaf '%s' left group '%s' for per-entity "
                "properties",
                viewID.c_str(), groupId.c_str());
    }
}

vtkActor* VtkVis::evictCompositeLeaf(const std::string& viewID, int viewport) {
    // Snapshot the group-level state the leaf was rendering with BEFORE the
    // leaf leaves the group (the group actor dies with its last leaf).
    float evictedLineWidth = 1.0f;
    vtkSmartPointer<vtkProperty> facetProperty;
    bool facetStippled = false;
    bool facetContour = false;
    unsigned contourColor = 0;
    bool leafVisible = true;
    bool leafPickable = true;
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const std::string groupId = m_compositeRegistry.groupOfLeaf(viewID);
        facetContour = groupId.find("#facet-contour-") != std::string::npos;
        if (facetContour) {
            contourColor = m_leafGeometryKey.at(viewID).lineColor;
        }
        if (vtkActor* groupActor = m_compositeRegistry.groupActor(groupId)) {
            evictedLineWidth = static_cast<float>(
                    groupActor->GetProperty()->GetLineWidth());
            if (groupId.find("#facet-") != std::string::npos) {
                facetProperty = vtkSmartPointer<vtkProperty>::New();
                facetProperty->DeepCopy(groupActor->GetProperty());
                facetStippled =
                        groupId.find("#facet-stipple-") != std::string::npos;
                leafVisible = groupActor->GetVisibility() &&
                              m_compositeRegistry.leafVisible(viewID);
                leafPickable = groupActor->GetPickable() &&
                               m_compositeRegistry.leafPickable(viewID);
            }
        }
    }

    removeFromComposite(viewID, viewport);

    // Rebuild the dedicated actor synchronously: camera-only renders do not
    // run the draw tree, so without this the evicted leaf stayed invisible
    // until the next selection/property change.
    if (ccHObject* src = getSourceObject(viewID)) {
        if (ccGenericMesh* mesh = ccHObjectCaster::ToGenericMesh(src)) {
            if (ccPointCloud* pc = ccHObjectCaster::ToPointCloud(
                        const_cast<ccGenericPointCloud*>(
                                mesh->getAssociatedCloud()))) {
                if (auto polydata =
                            Converters::Cc2Vtk::MeshToPolyData(pc, mesh)) {
                    AddPolygonMeshPolyData(polydata, viewID, viewport, this,
                                           cloud_actor_map_);
                    // Carry the leaf's display color: for Color=None leaves
                    // that is the default mesh color (defaultMeshFrontDiff —
                    // the green), matching the composite block pin. Without
                    // this the rebuilt actor keeps the VTK default white and
                    // the first light-intensity edit turned the green mesh
                    // gray.
                    vtkActor* rebuilt = getActorById(viewID);
                    if (rebuilt && !mesh->colorsShown() && !mesh->sfShown() &&
                        !(mesh->hasMaterials() && mesh->materialsShown())) {
                        const ecvColor::Rgbf& def =
                                m_ownerDisplay
                                        ? m_ownerDisplay->getDisplayParameters()
                                                  .meshFrontDiff
                                        : ecvColor::Rgbf(
                                                  ecvColor::
                                                          defaultMeshFrontDiff);
                        rebuilt->GetProperty()->SetColor(def.r, def.g, def.b);
                        if (vtkMapper* mapper = rebuilt->GetMapper()) {
                            mapper->ScalarVisibilityOff();
                        }
                    }
                    if (rebuilt && facetProperty) {
                        rebuilt->GetProperty()->DeepCopy(facetProperty);
                        ApplyPolygonStippling(rebuilt, facetStippled);
                        rebuilt->SetVisibility(leafVisible);
                        rebuilt->SetPickable(leafPickable);
                    }
                }
            }
        } else if (facetContour && src->isA(CV_TYPES::POLY_LINE)) {
            auto* line = static_cast<ccPolyline*>(src);
            if (auto data = Converters::Cc2Vtk::PolylineToPolyData(line)) {
                addPolyline(data, ((contourColor >> 16) & 255) / 255.0,
                            ((contourColor >> 8) & 255) / 255.0,
                            (contourColor & 255) / 255.0, evictedLineWidth,
                            viewID, viewport);
                auto* actor = getActorById(viewID);
                if (!actor || !facetProperty) return actor;
                actor->GetProperty()->DeepCopy(facetProperty);
                actor->GetProperty()->SetColor(
                        ((contourColor >> 16) & 255) / 255.0,
                        ((contourColor >> 8) & 255) / 255.0,
                        (contourColor & 255) / 255.0);
                actor->SetVisibility(leafVisible);
                actor->SetPickable(leafPickable);
            }
        } else if (ccSensor* sensor = ccHObjectCaster::ToSensor(src)) {
            // Camera-frustum leaves evicted by a per-entity light edit:
            // rebuild the dedicated line actor with the same group state
            // (line width from the group property, frame/plane colors from
            // the sensor itself — already encoded in the point scalars) and
            // the resolved sensor pose, so a camera-only Render right after
            // the eviction shows the frustum at its world pose instead of
            // the local-frame origin.
            if (sensor->isA(CV_TYPES::CAMERA_SENSOR)) {
                const auto* camera =
                        reinterpret_cast<const ccCameraSensor*>(sensor);
                const ecvColor::Rgb frameCol = camera->getFrameColor();
                const ecvColor::Rgb planeCol = camera->getPlaneColor();
                if (auto linesData = VtkRendering::CreateCameraSensor(
                            camera, frameCol, planeCol)) {
                    vtkSmartPointer<vtkPVLODActor> linesActor;
                    VtkRendering::CreateActorFromVTKDataSet(linesData,
                                                            linesActor);
                    if (linesActor) {
                        linesActor->GetProperty()->SetRepresentationToSurface();
                        linesActor->GetProperty()->SetLineWidth(
                                evictedLineWidth);
                        addActorToRenderer(linesActor, viewport);
                        (*getShapeActorMap())[viewID] = linesActor;
                        applyLightPropertiesToActor(linesActor, viewID);
                        ccIndexedTransformation sensorPos;
                        if (camera->getActiveAbsoluteTransformation(
                                    sensorPos)) {
                            applyGLTransform(sensorPos, viewID, viewport);
                        }
                    }
                }
            }
        }
    }
    return getActorById(viewID);
}

namespace {

// Slab-test ray vs axis-aligned box. @return true when the ray intersects;
// @param tNear receives the entry distance along the (unnormalized) ray.
bool RayAABB(const double o[3],
             const double d[3],
             const double bmin[3],
             const double bmax[3],
             double& tNear) {
    double t0 = 0.0;
    double t1 = std::numeric_limits<double>::max();
    for (int a = 0; a < 3; ++a) {
        if (std::abs(d[a]) < 1e-15) {
            if (o[a] < bmin[a] || o[a] > bmax[a]) return false;
        } else {
            const double inv = 1.0 / d[a];
            double tn = (bmin[a] - o[a]) * inv;
            double tf = (bmax[a] - o[a]) * inv;
            if (tn > tf) std::swap(tn, tf);
            t0 = std::max(t0, tn);
            t1 = std::min(t1, tf);
            if (t0 > t1) return false;
        }
    }
    tNear = t0;
    return true;
}

// Möller–Trumbore ray vs triangle; @param t receives the hit distance along
// the (unnormalized) ray, valid only when true is returned.
bool RayTriangle(const double o[3],
                 const double d[3],
                 const double v0[3],
                 const double v1[3],
                 const double v2[3],
                 double& t) {
    const double e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
    const double e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
    const double p[3] = {d[1] * e2[2] - d[2] * e2[1],
                         d[2] * e2[0] - d[0] * e2[2],
                         d[0] * e2[1] - d[1] * e2[0]};
    const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (std::abs(det) < 1e-15) return false;
    const double invDet = 1.0 / det;
    const double s[3] = {o[0] - v0[0], o[1] - v0[1], o[2] - v0[2]};
    const double u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * invDet;
    if (u < -1e-9 || u > 1.0 + 1e-9) return false;
    const double q[3] = {s[1] * e1[2] - s[2] * e1[1],
                         s[2] * e1[0] - s[0] * e1[2],
                         s[0] * e1[1] - s[1] * e1[0]};
    const double v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * invDet;
    if (v < -1e-9 || u + v > 1.0 + 1e-9) return false;
    t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * invDet;
    return t > 1e-9;
}

// Closest approach between the ray o+t*d (t >= 0, d need NOT be normalized)
// and the segment [a,b]. @param tHit receives the ray parameter at the
// closest pair, @param dist the world-space distance between the two lines
// at that pair (segment end-clamps applied). Returns false for a degenerate
// segment or a closest approach behind the ray origin.
bool RaySegment(const double o[3],
                const double d[3],
                const double a[3],
                const double b[3],
                double& tHit,
                double& dist) {
    const double e[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double w[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]};
    const double dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const double ee = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    if (ee < 1e-18) return false;
    const double de = d[0] * e[0] + d[1] * e[1] + d[2] * e[2];
    const double dw = d[0] * w[0] + d[1] * w[1] + d[2] * w[2];
    const double ew = e[0] * w[0] + e[1] * w[1] + e[2] * w[2];
    double t = 0.0;
    double s = 0.0;
    const double det = dd * ee - de * de;
    if (std::abs(det) > 1e-15) {
        t = (de * ew - ee * dw) / det;
        s = (dd * ew + de * dw) / det;
    } else {
        t = dd > 1e-18 ? dw / dd : 0.0;  // near-parallel: project on the ray
    }
    if (t < 0.0) t = 0.0;
    s = std::clamp(s, 0.0, 1.0);
    // Re-orthogonalize t against the clamped segment point (s may have been
    // clamped to an endpoint, moving the true closest ray parameter).
    const double q[3] = {a[0] + s * e[0] - o[0], a[1] + s * e[1] - o[1],
                         a[2] + s * e[2] - o[2]};
    t = dd > 1e-18 ? (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) / dd : 0.0;
    if (t < 0.0) t = 0.0;
    const double p[3] = {o[0] + t * d[0] - (a[0] + s * e[0]),
                         o[1] + t * d[1] - (a[1] + s * e[1]),
                         o[2] + t * d[2] - (a[2] + s * e[2])};
    tHit = t;
    dist = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    return true;
}

}  // namespace

std::string VtkVis::cpuPickCompositeLeaf(double x, double y) {
    auto* ren = getRendererCollection()->GetFirstRenderer();
    if (!ren || !ren->GetActiveCamera()) return std::string();

    // World-space pick ray through the display pixel: VTK display→world at
    // z=0 (near plane) and z=1 (far plane), perspective-divided (same pattern
    // as vtkPicker::Pick). Complexity: O(groups × leaves) AABB slab tests,
    // per-triangle work only for AABB candidates — tiny aggregated leaves
    // keep this well under a millisecond.
    auto worldRay = [ren](double px, double py, double outO[3],
                          double outD[3]) -> bool {
        double a[4] = {px, py, 0.0, 1.0};
        double b[4] = {px, py, 1.0, 1.0};
        double w0[4], w1[4];
        ren->SetDisplayPoint(a);
        ren->DisplayToWorld();
        ren->GetWorldPoint(w0);
        ren->SetDisplayPoint(b);
        ren->DisplayToWorld();
        ren->GetWorldPoint(w1);
        if (std::abs(w0[3]) < 1e-12 || std::abs(w1[3]) < 1e-12) return false;
        outO[0] = w0[0] / w0[3];
        outO[1] = w0[1] / w0[3];
        outO[2] = w0[2] / w0[3];
        outD[0] = w1[0] / w1[3] - outO[0];
        outD[1] = w1[1] / w1[3] - outO[1];
        outD[2] = w1[2] / w1[3] - outO[2];
        return true;
    };

    // Neighbor rays (+/-1.5 px) give a small pixel tolerance for thin beams.
    const double offsets[5][2] = {
            {0, 0}, {1.5, 0}, {-1.5, 0}, {0, 1.5}, {0, -1.5}};

    // World width of ONE display pixel at a given camera distance (used by
    // the line-pick tolerance below): perspective = 2*D*tan(fov/2)/winH.
    int winH = 1;
    if (ren->GetRenderWindow()) {
        const int* wsz = ren->GetRenderWindow()->GetSize();
        if (wsz && wsz[1] > 0) {
            winH = wsz[1];
        }
    }
    const double tanHalfFov = std::tan(ren->GetActiveCamera()->GetViewAngle() *
                                       0.5 * M_PI / 180.0);

    std::string bestLeaf;
    double bestT = std::numeric_limits<double>::max();

    vtkNew<vtkGenericCell> cell;
    for (const auto& gid : m_compositeRegistry.groupIds()) {
        vtkActor* groupActor = m_compositeRegistry.groupActor(gid);
        if (!groupActor || !groupActor->GetVisibility() ||
            !groupActor->GetPickable()) {
            continue;
        }
        // Inverse actor matrix: block geometry is stored untransformed, the
        // group actor matrix carries the group-level transform.
        vtkNew<vtkMatrix4x4> inv;
        vtkMatrix4x4::Invert(groupActor->GetMatrix(), inv);

        for (const auto& off : offsets) {
            double o[3], d[3];
            if (!worldRay(x + off[0], y + off[1], o, d)) continue;
            double lo[4] = {o[0], o[1], o[2], 1.0};
            double lf[4] = {o[0] + d[0], o[1] + d[1], o[2] + d[2], 1.0};
            double lrot[4], lft[4];
            inv->MultiplyPoint(lo, lrot);
            inv->MultiplyPoint(lf, lft);
            const double rr[3] = {lrot[0], lrot[1], lrot[2]};
            const double rd[3] = {lft[0] - lrot[0], lft[1] - lrot[1],
                                  lft[2] - lrot[2]};

            const vtkIdType slotCount = m_compositeRegistry.leafSlotCount(gid);
            for (vtkIdType slot = 0; slot < slotCount; ++slot) {
                const std::string leafId =
                        m_compositeRegistry.leafAtFlatIndex(gid, slot);
                if (leafId.empty()) continue;  // reusable hole
                auto* poly = vtkPolyData::SafeDownCast(
                        m_compositeRegistry.blockAtFlatIndex(gid, slot));
                if (!poly) continue;
                if (!m_compositeRegistry.blockVisible(gid, slot) ||
                    !m_compositeRegistry.blockPickable(gid, slot))
                    continue;
                double bb[6];
                poly->GetBounds(bb);
                // VTK bounds are interleaved xmin/xmax/ymin/ymax/zmin/zmax.
                double bmin[3] = {bb[0], bb[2], bb[4]};
                double bmax[3] = {bb[1], bb[3], bb[5]};
                double lineTolerance = 0;
                if (poly->GetNumberOfLines() > 0) {
                    double center[4] = {(bb[0] + bb[1]) / 2,
                                        (bb[2] + bb[3]) / 2,
                                        (bb[4] + bb[5]) / 2, 1};
                    double worldCenter[4];
                    groupActor->GetMatrix()->MultiplyPoint(center, worldCenter);
                    auto* camera = ren->GetActiveCamera();
                    const double distance =
                            std::sqrt(vtkMath::Distance2BetweenPoints(
                                    camera->GetPosition(), worldCenter));
                    const double worldPerPixel =
                            camera->GetParallelProjection()
                                    ? 2 * camera->GetParallelScale() / winH
                                    : 2 * distance * tanHalfFov / winH;
                    lineTolerance =
                            std::max(3.0, 0.5 * groupActor->GetProperty()
                                                          ->GetLineWidth()) *
                            worldPerPixel;
                    // Expand the broad phase by the same pixel halo as the
                    // segment test, including a scaled group transform.
                    for (int axis = 0; axis < 3; ++axis) {
                        double padding = 0;
                        for (int col = 0; col < 3; ++col)
                            padding += std::abs(inv->GetElement(axis, col)) *
                                       lineTolerance;
                        bmin[axis] -= padding;
                        bmax[axis] += padding;
                    }
                }
                double tEntry = 0.0;
                if (!RayAABB(rr, rd, bmin, bmax, tEntry)) continue;
                if (tEntry >= bestT) continue;  // cannot beat the best hit

                const vtkIdType nTris = poly->GetNumberOfCells();
                for (vtkIdType c = 0; c < nTris; ++c) {
                    poly->GetCell(c, cell);
                    // Camera frustum blocks are LINES (near-plane rect + side
                    // beams + arrow + axis): a 2-point cell is ray-tested as a
                    // SEGMENT with a pixel-scale tolerance — a pure triangle
                    // ray-cast skips every line block and the composite hit
                    // degrades to the group id (camera pick regression).
                    if (cell->GetNumberOfPoints() == 2) {
                        double a[4] = {0, 0, 0, 1}, b2[4] = {0, 0, 0, 1};
                        cell->GetPoints()->GetPoint(0, a);
                        cell->GetPoints()->GetPoint(1, b2);
                        double worldA[4], worldB[4];
                        groupActor->GetMatrix()->MultiplyPoint(a, worldA);
                        groupActor->GetMatrix()->MultiplyPoint(b2, worldB);
                        double tHit = 0.0, dist = 0.0;
                        if (!RaySegment(o, d, worldA, worldB, tHit, dist))
                            continue;
                        if (dist < lineTolerance + 1e-9 && tHit < bestT) {
                            bestT = tHit;
                            bestLeaf = leafId;
                        }
                        continue;
                    }
                    if (cell->GetNumberOfPoints() != 3) continue;
                    double a[3], b2[3], cc2[3];
                    cell->GetPoints()->GetPoint(0, a);
                    cell->GetPoints()->GetPoint(1, b2);
                    cell->GetPoints()->GetPoint(2, cc2);
                    double t = 0.0;
                    if (RayTriangle(rr, rd, a, b2, cc2, t) && t < bestT) {
                        bestT = t;
                        bestLeaf = leafId;
                    }
                }
            }
        }
    }
    return bestLeaf;
}

std::string VtkVis::nearestCameraFaceUnderPixel(double x, double y) {
    auto shapeMap = getShapeActorMap();
    auto* ren = getRendererCollection()->GetFirstRenderer();
    if (!shapeMap || !ren || !ren->GetActiveCamera()) return std::string();

    auto worldRay = [ren](double px, double py, double outO[3],
                          double outD[3]) -> bool {
        double a[4] = {px, py, 0.0, 1.0};
        double b[4] = {px, py, 1.0, 1.0};
        double w0[4], w1[4];
        ren->SetDisplayPoint(a);
        ren->DisplayToWorld();
        ren->GetWorldPoint(w0);
        ren->SetDisplayPoint(b);
        ren->DisplayToWorld();
        ren->GetWorldPoint(w1);
        if (std::abs(w0[3]) < 1e-12 || std::abs(w1[3]) < 1e-12) return false;
        outO[0] = w0[0] / w0[3];
        outO[1] = w0[1] / w0[3];
        outO[2] = w0[2] / w0[3];
        outD[0] = w1[0] / w1[3] - outO[0];
        outD[1] = w1[1] / w1[3] - outO[1];
        outD[2] = w1[2] / w1[3] - outO[2];
        return true;
    };

    // Center pixel plus a small ring so a face edge still counts.
    const double offsets[5][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    vtkNew<vtkGenericCell> cell;
    for (const auto& kv : *shapeMap) {
        const std::string& key = kv.first;
        if (key.size() <= 6 || key.compare(key.size() - 6, 6, "#plane") != 0) {
            continue;
        }
        auto* faceActor = vtkActor::SafeDownCast(kv.second);
        // Hidden faces (replay-hidden camera, DB-tree toggle) are not
        // pickable — GetVisibility reflects the reconciled actor state.
        if (!faceActor || !faceActor->GetVisibility()) continue;
        auto* mapper = faceActor->GetMapper();
        auto* poly = mapper ? vtkPolyData::SafeDownCast(
                                      mapper->GetInputDataObject(0, 0))
                            : nullptr;
        if (!poly) continue;
        vtkMatrix4x4* actorMat = faceActor->GetMatrix();

        for (const auto& off : offsets) {
            double o[3], d[3];
            if (!worldRay(x + off[0], y + off[1], o, d)) continue;
            const vtkIdType nCells = poly->GetNumberOfCells();
            for (vtkIdType c = 0; c < nCells; ++c) {
                poly->GetCell(c, cell);
                if (cell->GetNumberOfPoints() != 3) continue;
                double tri[3][3];
                for (int k = 0; k < 3; ++k) {
                    double lp[3];
                    cell->GetPoints()->GetPoint(k, lp);
                    double h[4] = {lp[0], lp[1], lp[2], 1.0};
                    double wOut[4];
                    actorMat->MultiplyPoint(h, wOut);
                    const double invW =
                            std::abs(wOut[3]) < 1e-12 ? 1.0 : 1.0 / wOut[3];
                    tri[k][0] = wOut[0] * invW;
                    tri[k][1] = wOut[1] * invW;
                    tri[k][2] = wOut[2] * invW;
                }
                double t = 0.0;
                if (RayTriangle(o, d, tri[0], tri[1], tri[2], t)) {
                    // The face actor id is "<sensorId>#plane"; the maps'
                    // id conventions strip the suffix back to the camera.
                    return stripPickSuffix(key);
                }
            }
        }
    }
    return std::string();
}

bool VtkVis::pickPointAt(double x,
                         double y,
                         int radiusPix,
                         std::string& viewId,
                         vtkIdType& pointId) {
    viewId.clear();
    pointId = -1;

    auto* ren = getRendererCollection()->GetFirstRenderer();
    if (!ren) return false;

    // One hardware pass: POINT ids are rendered into the ID buffer and the
    // clicked pixel (or, on a miss, the nearest hit within radiusPix via
    // cvHardwareSelector's PointPickingRadius halo — the same behavior as
    // vtkPVHardwareSelector::Select) yields the point that was actually
    // rendered there. Depth tested by construction, so occluded and hidden
    // points can never win.
    vtkSmartPointer<cvHardwareSelector> selector;
    selector.TakeReference(cvHardwareSelector::New());
    selector->SetRenderer(ren);
    selector->SetFieldAssociation(vtkDataObject::FIELD_ASSOCIATION_POINTS);
    selector->SetSelectableProps(cvSelectionPipeline::dataSelectionProps(this));
    if (radiusPix > 0) {
        selector->SetPointPickingRadius(static_cast<unsigned int>(radiusPix));
    }

    const int px = static_cast<int>(x);
    const int py = static_cast<int>(y);
    int region[4] = {px, py, px, py};
    vtkSmartPointer<vtkSelection> selection;
    selection.TakeReference(selector->Select(region));
    if (!selection || selection->GetNumberOfNodes() == 0) return false;

    vtkSelectionNode* node = selection->GetNode(0);
    if (!node) return false;
    vtkActor* actor = vtkActor::SafeDownCast(vtkProp::SafeDownCast(
            node->GetProperties()->Get(vtkSelectionNode::PROP())));
    if (!actor) return false;

    // Clouds only: reverse-map the hit actor through the cloud actor map so
    // mesh/label/overlay actors leave this pick unresolved (the caller falls
    // back to the CPU sweep, keeping the mesh triangle path unchanged).
    auto cloudMap = getCloudActorMap();
    if (!cloudMap) return false;
    for (const auto& entry : *cloudMap) {
        if (entry.second.actor.GetPointer() == actor) {
            viewId = entry.first;
            break;
        }
    }
    if (viewId.empty()) return false;

    // The hardware selector writes the hit ids as a vtkIdTypeArray selection
    // list (vtkSelectionNode stores it as vtkAbstractArray).
    auto* hitIds = vtkIdTypeArray::SafeDownCast(node->GetSelectionList());
    if (!hitIds || hitIds->GetNumberOfTuples() == 0) return false;
    const vtkIdType localId = hitIds->GetValue(0);

    // Remap through vtkOriginalPointIds: Cc2Vtk::PointCloudToPolyData skips
    // points hidden by the visibility table / SF display range, so the VTK
    // point index equals the source cloud index only when no filtering was
    // applied.
    const auto it = cloudMap->find(viewId);
    if (it == cloudMap->end() || !it->second.actor ||
        !it->second.actor->GetMapper()) {
        return false;
    }
    auto* polydata = vtkPolyData::SafeDownCast(
            it->second.actor->GetMapper()->GetInputDataObject(0, 0));
    auto* origIds = polydata ? vtkIdTypeArray::SafeDownCast(
                                       polydata->GetPointData()->GetArray(
                                               "vtkOriginalPointIds"))
                             : nullptr;
    pointId = (origIds && localId < origIds->GetNumberOfTuples())
                      ? origIds->GetValue(localId)
                      : localId;
    return true;
}

std::string VtkVis::pickLeafViewId(double x, double y, vtkActor* hintActor) {
    auto* ren = getRendererCollection()->GetFirstRenderer();
    if (!ren) return std::string();
    const auto t0 = std::chrono::steady_clock::now();

    // GPU picking (ParaView-style): a single hardware pass resolves both the
    // actor and the composite block index. The previous path ran a software
    // propPicker first, which re-renders the whole scene on every pick and
    // stalls on multi-million-point scenes.
    auto runHwPass = [ren](double px,
                           double py) -> vtkSmartPointer<vtkSelection> {
        vtkSmartPointer<vtkHardwareSelector> selector =
                vtkHardwareSelector::New();
        selector->SetRenderer(ren);
        selector->SetArea(static_cast<int>(px), static_cast<int>(py),
                          static_cast<int>(px), static_cast<int>(py));
        selector->SetFieldAssociation(vtkDataObject::FIELD_ASSOCIATION_POINTS);
        vtkSmartPointer<vtkSelection> sel;
        sel.TakeReference(selector->Select());
        return sel;
    };

    // ParaView PrepareSelect note: the selection pass must sample a freshly
    // rendered frame. A retry-with-UpdateScreen was tried here and reverted:
    // the CPU ray-cast fallback below covers the composite-miss case without
    // touching the render pipeline during picking.
    vtkSmartPointer<vtkSelection> selection = runHwPass(x, y);

    // Camera near-plane FACE probe (translucent, skipped by the hardware
    // pass) — a FALLBACK, not a priority: opaque geometry under the cursor
    // (point clouds, meshes) must keep winning over a translucent overlay,
    // or every click near a frustum would hijack the pick away from the
    // cloud behind it. The probe runs only when the hardware pass missed
    // or returned an unresolvable group (the camera wireframe's line-only
    // composite blocks). Point/triangle/label picking (selection tools)
    // never enters this path, so their behavior is untouched.
    auto probeCameraFace = [this, x, y, &t0]() -> std::string {
        const std::string camId = nearestCameraFaceUnderPixel(x, y);
        if (!camId.empty() && CVLog::diagnosticsEnabled()) {
            CVLog::Print("[pick] camera face probe -> '%s' (%.1f ms)",
                         camId.c_str(),
                         std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count());
        }
        return camId;
    };

    if (selection && selection->GetNumberOfNodes() > 0) {
        vtkSelectionNode* node = selection->GetNode(0);
        vtkActor* actor = nullptr;
        if (node && node->GetProperties()->Has(vtkSelectionNode::PROP())) {
            actor = vtkActor::SafeDownCast(vtkProp::SafeDownCast(
                    node->GetProperties()->Get(vtkSelectionNode::PROP())));
        }
        if (actor) {
            const std::string groupId =
                    m_compositeRegistry.groupIdOfActor(actor);
            if (groupId.empty()) {
                const std::string id = getIdByActor(actor);
                if (CVLog::diagnosticsEnabled()) {
                    CVLog::Print("[pick] leaf entity '%s' in %.1f ms",
                                 id.c_str(),
                                 std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - t0)
                                         .count());
                }
                return id;
            }
            const bool hasCompositeIndex = node->GetProperties()->Has(
                    vtkSelectionNode::COMPOSITE_INDEX());
            if (hasCompositeIndex) {
                const vtkIdType compositeIndex = node->GetProperties()->Get(
                        vtkSelectionNode::COMPOSITE_INDEX());
                const std::string leafId = m_compositeRegistry.leafAtFlatIndex(
                        groupId, compositeIndex - 1);
                if (!leafId.empty()) {
                    if (CVLog::diagnosticsEnabled()) {
                        CVLog::Print(
                                "[pick] composite leaf '%s' (block %lld) in "
                                "%.1f ms",
                                leafId.c_str(),
                                static_cast<long long>(compositeIndex - 1),
                                std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count());
                    }
                    return leafId;
                }
                if (CVLog::diagnosticsEnabled()) {
                    CVLog::Print(
                            "[pick-probe] flat index %lld not mapped in group "
                            "'%s' -> cpu ray-cast",
                            static_cast<long long>(compositeIndex - 1),
                            groupId.c_str());
                }
            } else {
                if (CVLog::diagnosticsEnabled()) {
                    CVLog::Print(
                            "[pick-probe] hw hit composite of group '%s' "
                            "without "
                            "COMPOSITE_INDEX -> cpu ray-cast",
                            groupId.c_str());
                }
            }
            // The hw pass confirmed geometry under the cursor but the block
            // index is unusable: resolve the leaf against the registry's own
            // block geometry. Group id stays the last resort (the fragment
            // belongs to this group's meshes).
            {
                const std::string cpuLeaf = cpuPickCompositeLeaf(x, y);
                if (!cpuLeaf.empty()) {
                    if (CVLog::diagnosticsEnabled()) {
                        CVLog::Print("[pick] cpu ray-cast leaf '%s'",
                                     cpuLeaf.c_str());
                    }
                    return cpuLeaf;
                }
            }
            // Line-only camera group: the wireframe is the camera's own
            // geometry — resolve it through the face probe before giving up
            // on the leaf.
            {
                const std::string camId = probeCameraFace();
                if (!camId.empty()) return camId;
            }
            return groupId;
        }
    }

    // Hardware-empty translucent actors retain their dedicated software-hint
    // fallback. A line-only composite hint identifies a container, not a leaf:
    // resolve its geometry before accepting a pick, including background.
    {
        const std::string camId = probeCameraFace();
        if (!camId.empty()) return camId;

        vtkActor* soft = hintActor;
        if (!soft) soft = pickActor(x, y);
        const std::string hintId =
                soft && m_compositeRegistry.groupIdOfActor(soft).empty()
                        ? getIdByActor(soft)
                        : std::string();
        if (!hintId.empty()) {
            if (CVLog::diagnosticsEnabled()) {
                CVLog::Print("[pick] hw-empty -> software hint '%s'",
                             hintId.c_str());
            }
            return hintId;
        }
    }

    // A prop pick's world-space tolerance can hit the group from background
    // pixels. Only a block-geometry hit supplies the original leaf ID.
    {
        const std::string cpuLeaf = cpuPickCompositeLeaf(x, y);
        if (!cpuLeaf.empty()) {
            if (CVLog::diagnosticsEnabled()) {
                CVLog::Print(
                        "[pick] hw miss -> cpu ray-cast leaf '%s' in %.1f ms",
                        cpuLeaf.c_str(),
                        std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count());
            }
            return cpuLeaf;
        }
    }
    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print("[pick] hw miss at (%.0f, %.0f) in %.1f ms", x, y,
                     std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count());
    }
    return std::string();
}

std::string VtkVis::pickItem(double x0 /* = -1*/,
                             double y0 /* = -1*/,
                             double x1 /*= 5.0*/,
                             double y1 /*= 5.0*/) {
    // Timing probe only: the original vtkAreaPicker semantics are kept
    // verbatim because other selection tools depend on its frustum/geometry
    // behavior. Measure first, optimize only what the numbers indict.
    if (!m_area_picker) {
        m_area_picker = vtkSmartPointer<vtkAreaPicker>::New();
    }
    int* pos = getRenderWindowInteractor()->GetEventPosition();

    auto* firstRen = getRendererCollection()->GetFirstRenderer();
    if (!firstRen) return {};
    m_area_picker->AreaPick(pos[0], pos[1], pos[0] + x1, pos[1] + y1, firstRen);
    vtkActor* pickedActor = m_area_picker->GetActor();
    if (pickedActor) {
        return getIdByActor(pickedActor);
    }
    return std::string("-1");
}

QImage VtkVis::renderToImage(int zoomFactor,
                             bool renderOverlayItems,
                             bool silent,
                             int viewport) {
    bool coords_changed = false;
    bool lengend_changed = false;
    bool orient_changed = false;
    bool coords_shown = pclMarkerAxesShown();
    bool orient_shown = IsCameraOrientationWidgetShown();
    bool lengend_shown =
            m_ownerDisplay && m_ownerDisplay->viewContext()
                    ? m_ownerDisplay->viewContext()->displayOverlayEntities
                    : false;
    if (!renderOverlayItems && lengend_shown) {
        if (m_ownerDisplay && m_ownerDisplay->viewContext()) {
            m_ownerDisplay->viewContext()->displayOverlayEntities = false;
        }
        lengend_changed = true;
    }
    if (renderOverlayItems) {
        if (!coords_shown) {
            if (m_ownerDisplay) {
                m_ownerDisplay->toggleOrientationMarker(true);
            }
            coords_changed = true;
        }
        if (!orient_shown) {
            ToggleCameraOrientationWidget(true);
            orient_changed = true;
        }
    } else {
        if (coords_shown) {
            if (m_ownerDisplay) {
                m_ownerDisplay->toggleOrientationMarker(false);
            }
            coords_changed = true;
        }
        if (orient_shown) {
            ToggleCameraOrientationWidget(false);
            orient_changed = true;
        }
    }
    // The overlay flag only gates the next draw pass, so the hot zone /
    // message actors of the previous frame are still in the renderer. Redraw
    // through the owning view to make the suppression take effect.
    if (lengend_changed && m_ownerDisplay) {
        m_ownerDisplay->redraw(false, true);
    }

    vtkSmartPointer<vtkWindowToImageFilter> windowToImageFilter =
            vtkSmartPointer<vtkWindowToImageFilter>::New();
    windowToImageFilter->SetInput(getRenderWindow());
#if VTK_MAJOR_VERSION > 8 || VTK_MAJOR_VERSION == 8 && VTK_MINOR_VERSION >= 1
    windowToImageFilter->SetScale(zoomFactor);  // image quality
#else
    windowToImageFilter->SetMagnification(zoomFactor);  // image quality
#endif
    windowToImageFilter->SetInputBufferTypeToRGBA();  // also record the alpha
                                                      // (transparency) channel
    windowToImageFilter->ReadFrontBufferOff();  // read from the back buffer
    windowToImageFilter->Update();

    vtkImageData* imageData = windowToImageFilter->GetOutput();
    unsigned char* colorsPtr = imageData
                                       ? reinterpret_cast<unsigned char*>(
                                                 imageData->GetScalarPointer())
                                       : nullptr;

    QImage outputImage;
    if (!colorsPtr) {
        if (!silent)
            CVLog::Error(
                    "[VtkVis::renderToImage] invalid vtkImageData or scalar "
                    "pointer!");
    } else {
        int width = imageData->GetDimensions()[0];
        int height = imageData->GetDimensions()[1];

        outputImage = QImage(width, height, QImage::Format_RGB32);
        QRgb* rgbPtr = reinterpret_cast<QRgb*>(outputImage.bits()) +
                       width * (height - 1);

        // Loop over the vtkImageData contents.
        for (int row = 0; row < height; row++) {
            for (int col = 0; col < width; col++) {
                // Swap the vtkImageData RGB values with an equivalent QColor
                *(rgbPtr++) =
                        QColor(colorsPtr[0], colorsPtr[1], colorsPtr[2]).rgb();
                colorsPtr += imageData->GetNumberOfScalarComponents();
            }

            rgbPtr -= width * 2;
        }

        if (outputImage.isNull() && !silent) {
            CVLog::Error(
                    "[VtkVis::renderToImage] Direct screen capture failed! "
                    "(not enough memory?)");
        }
    }

    if (lengend_changed) {
        if (m_ownerDisplay && m_ownerDisplay->viewContext()) {
            m_ownerDisplay->viewContext()->displayOverlayEntities =
                    lengend_shown;
        }
    }

    if (coords_changed) {
        if (m_ownerDisplay) {
            m_ownerDisplay->toggleOrientationMarker(coords_shown);
        }
    }

    if (orient_changed) {
        ToggleCameraOrientationWidget(orient_shown);
    }

    if (lengend_changed && m_ownerDisplay) {
        m_ownerDisplay->redraw(false, true);
    }

    return outputImage;
}

// ============================================================================
// PBR Material Conversion Functions
// ============================================================================

// ============================================================================
// View Properties Implementation (ParaView-compatible)
// ============================================================================

void VtkVis::applyLightPropertiesToActor(vtkActor* actor,
                                         const std::string& viewID) {
    if (!actor) return;
    vtkProperty* prop = actor->GetProperty();
    if (!prop) return;

    // Facet contours use their final display color, like drawPolygon's
    // dedicated polyline. Group/global light edits must preserve that
    // contract on both representations.
    const auto* source = getSourceObject(viewID);
    const auto* facet = ccFacet::FromComponent(source);
    if (viewID.find("#facet-contour-") != std::string::npos ||
        (facet && facet->getContour() == source)) {
        prop->LightingOff();
        return;
    }

    const double intensity = getObjectLightIntensity(viewID);

    // Enable lighting on the actor
    prop->SetLighting(true);

    // Determine if the actor is a point cloud or a mesh
    bool isPointCloud = false;
    vtkMapper* mapper = actor->GetMapper();
    if (mapper) {
        vtkPolyData* polydata = vtkPolyData::SafeDownCast(mapper->GetInput());
        if (polydata) {
            vtkIdType numPoints = polydata->GetNumberOfPoints();
            vtkIdType numCells = polydata->GetNumberOfCells();
            isPointCloud = (numCells == 0) || (numCells >= numPoints * 0.9);
        }
    }

    if (isPointCloud) {
        double ambient = 0.1 + intensity * 0.5;
        double diffuse = 0.3 + intensity * 0.5;
        prop->SetAmbient(ambient);
        prop->SetDiffuse(diffuse);
        prop->SetSpecular(0.1);
    } else {
        double ambient = 0.1 + intensity * 0.2;
        double diffuse = intensity * 0.7;
        double specular = intensity * 0.2;
        prop->SetAmbient(ambient);
        prop->SetDiffuse(diffuse);
        prop->SetSpecular(specular);
        prop->SetSpecularColor(m_meshSpecularColor[0], m_meshSpecularColor[1],
                               m_meshSpecularColor[2]);
    }

    actor->Modified();
}

void VtkVis::setObjectLightIntensity(const std::string& viewID,
                                     double intensity,
                                     int viewport,
                                     bool triggerRender) {
    Q_UNUSED(viewport);
    intensity = std::max(0.0, std::min(1.0, intensity));

    // Update each composite actor's shared material in place. Dedicated
    // facet actors below this owner inherit the same value unless they have
    // an explicit override.
    const auto groups = m_compositeRegistry.groupIdsWithPrefix(viewID);
    m_objectLightIntensity[viewID] = intensity;
    for (const auto& group : groups) {
        m_objectLightIntensity[group] = intensity;
        applyLightPropertiesToActor(m_compositeRegistry.groupActor(group),
                                    group);
    }
    if (!getActorById(viewID) && !m_compositeRegistry.containsLeaf(viewID)) {
        for (const auto& [id, cloudActor] : *cloud_actor_map_) {
            const auto* owner = ccFacet::PolygonGroup(getSourceObject(id));
            if (owner && owner->getViewId().toStdString() == viewID &&
                !m_objectLightIntensity.count(id)) {
                applyLightPropertiesToActor(cloudActor.actor, id);
            }
        }
    }

    // Per-entity lighting: the override belongs to the LEAF entity (the
    // caller applies it to exactly the selected entity's subtree). Aggregated
    // leaves have no dedicated actor and VTK composite mappers expose one
    // material per group, so a leaf with its own intensity must leave the
    // group; the next draw builds it a dedicated actor carrying the override.
    // Equal-to-group guard: requesting exactly the group's resolved intensity
    // must NOT evict the leaf. Eviction is one-way for the session (a stored
    // override blocks re-aggregation in drawMesh), so a redundant equal-value
    // apply would permanently downgrade O(1) group rendering back to 287
    // standalone actors.
    if (m_compositeRegistry.containsLeaf(viewID)) {
        const std::string groupId = m_compositeRegistry.groupOfLeaf(viewID);
        auto git = m_objectLightIntensity.find(groupId);
        const double resolved = git != m_objectLightIntensity.end()
                                        ? git->second
                                        : m_lightIntensity;
        if (std::abs(resolved - intensity) < 1e-9) {
            m_objectLightIntensity.erase(viewID);
            if (triggerRender) {
                UpdateScreen();
                if (auto rw = getRenderWindow()) {
                    rw->Render();
                }
            }
            return;
        }
    }

    vtkActor* actor = getActorById(viewID);
    if (actor) {
        // A previously evicted leaf: per-entity override applies to its own
        // actor directly (no composite state involved).
        applyLightPropertiesToActor(actor, viewID);
    } else if (m_compositeRegistry.containsLeaf(viewID)) {
        // Genuine per-entity intensity on an aggregated leaf: the group
        // carries one material, so the leaf must leave the group. One-way
        // for the session (pre-existing semantics).
        vtkActor* rebuilt = evictCompositeLeaf(viewID, viewport);
        if (rebuilt) {
            applyLightPropertiesToActor(rebuilt, viewID);
        }
    }

    if (triggerRender) {
        UpdateScreen();
        if (auto rw = getRenderWindow()) {
            rw->Render();
        }
    }
}

double VtkVis::getObjectLightIntensity(const std::string& viewID) const {
    auto it = m_objectLightIntensity.find(viewID);
    if (it != m_objectLightIntensity.end()) {
        return it->second;
    }
    if (m_compositeRegistry.containsLeaf(viewID)) {
        it = m_objectLightIntensity.find(
                m_compositeRegistry.groupOfLeaf(viewID));
        return it != m_objectLightIntensity.end() ? it->second
                                                  : m_lightIntensity;
    }
    if (const auto* owner = ccFacet::PolygonGroup(getSourceObject(viewID))) {
        it = m_objectLightIntensity.find(owner->getViewId().toStdString());
        if (it != m_objectLightIntensity.end()) return it->second;
    }
    return m_lightIntensity;  // Fall back to global default
}

void VtkVis::setLightIntensity(double intensity) {
    // Clamp intensity to valid range (0.0-1.0), matching ParaView
    m_lightIntensity = std::max(0.0, std::min(1.0, intensity));

    // Get the renderer
    vtkRenderer* renderer = getCurrentRenderer();
    if (!renderer) {
        CVLog::Warning("[VtkVis] No renderer available for light control");
        return;
    }

    // IMPORTANT: Do NOT call renderer->RemoveAllLights() here!
    // VTK's vtkRenderer stores an internal CreatedLight raw pointer. Calling
    // RemoveAllLights() destroys that light but leaves the dangling pointer,
    // which causes a segfault on the next Render() cycle.

    // Disable automatic light creation so VTK won't interfere
    renderer->AutomaticLightCreationOff();

    // Find or create the headlight
    vtkLightCollection* lights = renderer->GetLights();
    vtkLight* headlight = nullptr;
    if (lights) {
        lights->InitTraversal();
        vtkLight* light = nullptr;
        while ((light = lights->GetNextItem())) {
            if (light->GetLightType() == VTK_LIGHT_TYPE_HEADLIGHT) {
                headlight = light;
                break;
            }
        }
    }

    if (!headlight) {
        vtkSmartPointer<vtkLight> newLight = vtkSmartPointer<vtkLight>::New();
        newLight->SetLightTypeToHeadlight();
        newLight->SetColor(1.0, 1.0, 1.0);
        newLight->SwitchOn();
        renderer->AddLight(newLight);
        headlight = newLight;
    }

    // Update headlight intensity
    headlight->SetIntensity(m_lightIntensity);
    renderer->LightFollowCameraOn();

    // Global lighting change: composite group actors bake ambient/diffuse
    // from the resolved intensity at apply time, so re-apply to every group
    // (their blocks are unaffected; this is an O(groups) property update).
    for (const std::string& gid : m_compositeRegistry.groupIds()) {
        if (vtkActor* groupActor = m_compositeRegistry.groupActor(gid)) {
            applyLightPropertiesToActor(groupActor, gid);
        }
    }

    if (cloud_actor_map_) {
        for (auto& kv : *cloud_actor_map_) {
            if (auto* actor = vtkActor::SafeDownCast(kv.second.actor)) {
                applyLightPropertiesToActor(actor, kv.first);
            }
        }
    }
    if (shape_actor_map_) {
        for (auto& kv : *shape_actor_map_) {
            if (auto* actor = vtkActor::SafeDownCast(kv.second)) {
                applyLightPropertiesToActor(actor, kv.first);
            }
        }
    }

    UpdateScreen();
    if (auto rw = getRenderWindow()) {
        rw->Render();
    }
}

double VtkVis::getLightIntensity() const { return m_lightIntensity; }

void VtkVis::applyDisplaySettingsLighting(const CC_DRAW_CONTEXT& context) {
    vtkRenderer* renderer = getCurrentRenderer();
    if (!renderer) return;

    renderer->SetTwoSidedLighting(context.lightDoubleSided);

    vtkLightCollection* lights = renderer->GetLights();
    vtkLight* headlight = nullptr;
    if (lights) {
        lights->InitTraversal();
        vtkLight* light = nullptr;
        while ((light = lights->GetNextItem())) {
            if (light->GetLightType() == VTK_LIGHT_TYPE_HEADLIGHT) {
                headlight = light;
                break;
            }
        }
    }

    if (headlight) {
        headlight->SetDiffuseColor(context.lightDiffuseColor.r,
                                   context.lightDiffuseColor.g,
                                   context.lightDiffuseColor.b);
        headlight->SetAmbientColor(context.lightAmbientColor.r,
                                   context.lightAmbientColor.g,
                                   context.lightAmbientColor.b);
        headlight->SetSpecularColor(context.lightSpecularColor.r,
                                    context.lightSpecularColor.g,
                                    context.lightSpecularColor.b);
    }

    m_meshSpecularColor[0] = context.defaultMeshSpecular.r;
    m_meshSpecularColor[1] = context.defaultMeshSpecular.g;
    m_meshSpecularColor[2] = context.defaultMeshSpecular.b;
}

// ============================================================================
// Axes Grid and Camera Orientation Widget (ParaView-compatible)
// ============================================================================

namespace {

void SetGridAxesActorBounds(vtkGridAxesActor3D* actor,
                            double bounds[6],
                            bool customBounds) {
    if (!actor) return;

    if (auto* pvActor = vtkPVGridAxes3DActor::SafeDownCast(actor)) {
        pvActor->SetUseModelTransform(false);
        if (customBounds) {
            pvActor->SetUseCustomTransformedBounds(true);
            pvActor->SetCustomTransformedBounds(bounds);
        } else {
            pvActor->SetUseCustomTransformedBounds(false);
            pvActor->SetTransformedBounds(bounds);
        }
    }

    actor->SetGridBounds(bounds);
}

void GetGridAxesActorBounds(vtkGridAxesActor3D* actor, double bounds[6]) {
    if (!actor) return;

    if (auto* pvActor = vtkPVGridAxes3DActor::SafeDownCast(actor)) {
        double* source = pvActor->GetUseCustomTransformedBounds()
                                 ? pvActor->GetCustomTransformedBounds()
                                 : pvActor->GetTransformedBounds();
        std::copy(source, source + 6, bounds);
        return;
    }

    actor->GetGridBounds(bounds);
}

}  // namespace

void VtkVis::SetDataAxesGridProperties(const std::string& viewID,
                                       const AxesGridProperties& props) {
    vtkRenderer* renderer = getCurrentRenderer();
    if (!renderer) {
        CVLog::Warning("[VtkVis] No renderer available for Data Axes Grid");
        return;
    }

    vtkSmartPointer<vtkGridAxesActor3D>& dataAxesGrid =
            m_dataAxesGridMap[viewID];

    if (!dataAxesGrid) {
        auto pvGridActor = vtkSmartPointer<vtkPVGridAxes3DActor>::New();
        pvGridActor->SetDataBoundsScaleFactor(1.0008);
        dataAxesGrid = pvGridActor;

        dataAxesGrid->SetFaceMask(
                vtkGridAxesHelper::MIN_YZ | vtkGridAxesHelper::MIN_ZX |
                vtkGridAxesHelper::MIN_XY | vtkGridAxesHelper::MAX_YZ |
                vtkGridAxesHelper::MAX_ZX | vtkGridAxesHelper::MAX_XY);
        dataAxesGrid->SetLabelMask(0x3f);
        dataAxesGrid->SetLabelUniqueEdgesOnly(true);
        dataAxesGrid->SetGenerateGrid(false);
        dataAxesGrid->SetGenerateEdges(true);
        dataAxesGrid->SetGenerateTicks(true);
        dataAxesGrid->SetForceOpaque(true);

        vtkNew<vtkProperty> gridProperty;
        gridProperty->SetRepresentationToWireframe();
        gridProperty->SetBackfaceCulling(false);
        gridProperty->SetFrontfaceCulling(true);
        dataAxesGrid->SetProperty(gridProperty);

        for (int i = 0; i < 3; i++) {
            if (auto* titleProp = dataAxesGrid->GetTitleTextProperty(i)) {
                titleProp->SetColor(1.0, 1.0, 1.0);
                titleProp->SetFontFamilyToArial();
                titleProp->SetFontSize(12);
                titleProp->SetBold(0);
                titleProp->SetItalic(0);
                titleProp->SetShadow(0);
            }
            if (auto* labelProp = dataAxesGrid->GetLabelTextProperty(i)) {
                labelProp->SetColor(1.0, 1.0, 1.0);
                labelProp->SetFontFamilyToArial();
                labelProp->SetFontSize(12);
                labelProp->SetBold(0);
                labelProp->SetItalic(0);
                labelProp->SetShadow(0);
            }
        }

        renderer->AddViewProp(dataAxesGrid);
    }

    // ============ Apply All Properties from struct ============

    // 1. Visibility
    dataAxesGrid->SetVisibility(props.visible ? 1 : 0);

    // 2. Axis Titles (Qt QString → std::string)
    dataAxesGrid->SetXTitle(props.xTitle.toStdString().c_str());
    dataAxesGrid->SetYTitle(props.yTitle.toStdString().c_str());
    dataAxesGrid->SetZTitle(props.zTitle.toStdString().c_str());

    // 3. Colors and line width via one shared vtkProperty on all 6 faces.
    // vtkGridAxesActor3D::GetProperty() returns face 0's property; mutating it
    // alone leaves the remaining face actors with stale colors.
    vtkNew<vtkProperty> gridProperty;
    if (auto* currentProp = dataAxesGrid->GetProperty()) {
        VtkUtils::copyPropertyAppearance(gridProperty, currentProp);
    }
    double colorR = props.color.x / 255.0;
    double colorG = props.color.y / 255.0;
    double colorB = props.color.z / 255.0;
    gridProperty->SetColor(colorR, colorG, colorB);
    gridProperty->SetLineWidth(props.lineWidth);
    gridProperty->SetOpacity(props.opacity);
    gridProperty->SetRepresentationToWireframe();
    gridProperty->SetBackfaceCulling(false);
    gridProperty->SetFrontfaceCulling(true);
    dataAxesGrid->SetProperty(gridProperty);

    // 4. Labels visibility via LabelMask (0x3f = all 6 faces, matching
    // ParaView)
    dataAxesGrid->SetLabelMask(props.showLabels ? 0x3f : 0);

    // 5. Grid lines visibility
    dataAxesGrid->SetFaceMask(
            vtkGridAxesHelper::MIN_YZ | vtkGridAxesHelper::MIN_ZX |
            vtkGridAxesHelper::MIN_XY | vtkGridAxesHelper::MAX_YZ |
            vtkGridAxesHelper::MAX_ZX | vtkGridAxesHelper::MAX_XY);
    dataAxesGrid->SetGenerateGrid(props.showGrid);
    dataAxesGrid->SetGenerateEdges(true);
    dataAxesGrid->SetGenerateTicks(props.showLabels);

    // 6. Bounds (custom or from actor or from ccHObject)
    if (props.useCustomBounds) {
        double bounds[6] = {props.xMin, props.xMax, props.yMin,
                            props.yMax, props.zMin, props.zMax};
        SetGridAxesActorBounds(dataAxesGrid, bounds, true);
    } else {
        // Get bounds from the specific actor associated with this viewID
        vtkActor* actor = getActorById(viewID);
        if (actor) {
            double bounds[6];
            actor->GetBounds(bounds);
            if (bounds[1] > bounds[0] && bounds[3] > bounds[2] &&
                bounds[5] > bounds[4]) {
                SetGridAxesActorBounds(dataAxesGrid, bounds, false);
            } else {
                CVLog::Warning(
                        "[VtkVis] Invalid bounds for Data Axes Grid, axes may "
                        "not display correctly");
            }
        } else {
            // If no actor found, try to get bounds from ccHObject
            // This is especially useful for parent nodes/folders that contain
            // multiple children
            ccHObject* obj = getSourceObject(viewID);

            // If not in source object map, try to find it in the scene DB
            // This handles parent nodes/folders that aren't registered in
            // m_sourceObjectMap
            if (!obj) {
                ccHObject* sceneRoot =
                        m_ownerDisplay ? m_ownerDisplay->getSceneDB() : nullptr;
                if (sceneRoot) {
                    QString viewIDStr = QString::fromStdString(viewID);
                    // Recursively search for object with matching viewID
                    std::function<ccHObject*(ccHObject*)> findByViewID =
                            [&findByViewID,
                             &viewIDStr](ccHObject* node) -> ccHObject* {
                        if (!node) return nullptr;
                        if (node->getViewId() == viewIDStr) {
                            return node;
                        }
                        for (unsigned i = 0; i < node->getChildrenNumber();
                             ++i) {
                            ccHObject* found = findByViewID(node->getChild(i));
                            if (found) return found;
                        }
                        return nullptr;
                    };
                    obj = findByViewID(sceneRoot);
                }
            }

            if (obj) {
                // Calculate overall bbox including all children recursively
                ccBBox overallBBox = obj->getDisplayBB_recursive(false);
                if (overallBBox.isValid()) {
                    CCVector3 minCorner = overallBBox.minCorner();
                    CCVector3 maxCorner = overallBBox.maxCorner();
                    double bounds[6] = {minCorner.x, maxCorner.x, minCorner.y,
                                        maxCorner.y, minCorner.z, maxCorner.z};
                    if (bounds[1] > bounds[0] && bounds[3] > bounds[2] &&
                        bounds[5] > bounds[4]) {
                        SetGridAxesActorBounds(dataAxesGrid, bounds, false);
                    } else {
                        CVLog::Warning(
                                "[VtkVis] Invalid bounds calculated from "
                                "ccHObject for Data Axes Grid");
                    }
                } else {
                    CVLog::Warning(
                            QString("[VtkVis] Invalid bbox for viewID: %1, "
                                    "axes grid bounds not set")
                                    .arg(QString::fromStdString(viewID)));
                }
            } else {
                CVLog::Warning(QString("[VtkVis] No actor or source object "
                                       "found for viewID: %1, axes grid bounds "
                                       "not set")
                                       .arg(QString::fromStdString(viewID)));
            }
        }
    }

    dataAxesGrid->Modified();

    // Low-frequency probe (checkbox clicks): final actor state after the
    // property write — distinguishes bounds-resolution failures from
    // visibility/renderer issues in one log line.
    {
        double gb[6] = {0, 0, 0, 0, 0, 0};
        dataAxesGrid->GetGridBounds(gb);
        if (CVLog::diagnosticsEnabled()) {
            CVLog::Print(
                    "[axesGrid] viewID='%s' visible=%d gridBounds=[%.2f %.2f "
                    "%.2f | %.2f %.2f %.2f]",
                    viewID.c_str(), dataAxesGrid->GetVisibility() ? 1 : 0,
                    gb[0], gb[2], gb[4], gb[1], gb[3], gb[5]);
        }
    }

    UpdateScreen();
    if (auto rw = getRenderWindow()) {
        rw->Render();
    }
}

void VtkVis::GetDataAxesGridProperties(const std::string& viewID,
                                       AxesGridProperties& props) const {
    auto it = m_dataAxesGridMap.find(viewID);
    if (it == m_dataAxesGridMap.end() || !it->second) {
        // Return default values
        props = AxesGridProperties();
        return;
    }

    const vtkSmartPointer<vtkGridAxesActor3D>& dataAxesGrid = it->second;

    props.visible = (dataAxesGrid->GetVisibility() != 0);

    if (auto* prop = dataAxesGrid->GetProperty()) {
        double vtkColor[3];
        prop->GetColor(vtkColor);
        props.color = CCVector3(static_cast<float>(vtkColor[0] * 255.0),
                                static_cast<float>(vtkColor[1] * 255.0),
                                static_cast<float>(vtkColor[2] * 255.0));
        props.lineWidth = prop->GetLineWidth();
        props.opacity = prop->GetOpacity();
    }

    props.spacing = 1.0;
    props.subdivisions = 10;
    props.showLabels = (dataAxesGrid->GetLabelMask() != 0);
    props.showGrid = dataAxesGrid->GetGenerateGrid();

    props.xTitle = QString::fromStdString(dataAxesGrid->GetTitle(0));
    props.yTitle = QString::fromStdString(dataAxesGrid->GetTitle(1));
    props.zTitle = QString::fromStdString(dataAxesGrid->GetTitle(2));

    props.xUseCustomLabels = false;
    props.yUseCustomLabels = false;
    props.zUseCustomLabels = false;

    if (auto* pvActor = vtkPVGridAxes3DActor::SafeDownCast(dataAxesGrid)) {
        props.useCustomBounds = pvActor->GetUseCustomTransformedBounds();
    } else {
        props.useCustomBounds = false;
    }

    double bounds[6];
    GetGridAxesActorBounds(dataAxesGrid, bounds);
    props.xMin = bounds[0];
    props.xMax = bounds[1];
    props.yMin = bounds[2];
    props.yMax = bounds[3];
    props.zMin = bounds[4];
    props.zMax = bounds[5];
}

// ============================================================================
// Camera Orientation Widget (ParaView-compatible)
// ============================================================================

// VTK's vtkCameraOrientationWidget::EndSelectAction orientates the camera
// (focal + distance preserving) and then calls ParentRenderer->ResetCamera(),
// which refits the scene and destroys the user's zoom level. Snapshot the
// zoom state when the gizmo interaction starts and restore it along the new
// orientation when the interaction ends, matching the zoom-preserving view
// presets (toolbar buttons / Ctrl+Alt+1..6).
void VtkVis::onOrientWidgetInteraction(vtkObject* caller,
                                       unsigned long eventId,
                                       void* /*callData*/) {
    auto* widget = vtkCameraOrientationWidget::SafeDownCast(caller);
    vtkRenderer* ren = widget ? widget->GetParentRenderer() : nullptr;
    vtkCamera* cam = ren ? ren->GetActiveCamera() : nullptr;
    if (!cam) return;

    if (eventId == vtkCommand::StartInteractionEvent) {
        cam->GetFocalPoint(m_orientWidgetZoomFocal);
        m_orientWidgetZoomDistance = cam->GetDistance();
        m_orientWidgetZoomParallelScale = cam->GetParallelScale();
        m_orientWidgetZoomValid = true;
    } else if (eventId == vtkCommand::EndInteractionEvent &&
               m_orientWidgetZoomValid) {
        m_orientWidgetZoomValid = false;
        // ResetCamera kept the new orientation but moved focal/distance and
        // rescaled parallel projection. Re-apply the snapshot along the
        // current view plane normal (focal -> camera direction).
        double vpn[3];
        cam->GetViewPlaneNormal(vpn);
        double pos[3];
        for (int i = 0; i < 3; ++i) {
            pos[i] = m_orientWidgetZoomFocal[i] +
                     vpn[i] * m_orientWidgetZoomDistance;
        }
        cam->SetFocalPoint(m_orientWidgetZoomFocal);
        cam->SetPosition(pos);
        cam->SetParallelScale(m_orientWidgetZoomParallelScale);
        ren->ResetCameraClippingRange();
    }
}

void VtkVis::ToggleCameraOrientationWidget(bool show) {
    vtkRenderer* renderer = getCurrentRenderer();
    vtkRenderWindowInteractor* interactor = getRenderWindowInteractor();

    if (!renderer || !interactor) {
        CVLog::Warning(
                "[VtkVis] No renderer or interactor available for Camera "
                "Orientation Widget");
        return;
    }

    // vtkCameraOrientationWidget uses an internal renderer at layer 1; the
    // orientation marker may also use layer 1. ParaView vtkPVRenderView sets
    // NumberOfLayers to 3 before enabling overlay widgets.
    if (auto renderWindow = getRenderWindow()) {
        constexpr int minLayers = 3;
        if (renderWindow->GetNumberOfLayers() < minLayers) {
            renderWindow->SetNumberOfLayers(minLayers);
        }
    }

    // Create Camera Orientation Widget if it doesn't exist (ParaView-style)
    if (!m_cameraOrientationWidget) {
        m_cameraOrientationWidget =
                vtkSmartPointer<vtkCameraOrientationWidget>::New();

        // Set parent renderer (the main 3D view renderer)
        m_cameraOrientationWidget->SetParentRenderer(renderer);

        // Set interactor for event handling
        m_cameraOrientationWidget->SetInteractor(interactor);
        m_cameraOrientationWidget->SetPriority(1.0);

        // ParaView disables animation when using QVTKOpenGLWidget
        m_cameraOrientationWidget->SetAnimate(false);

        // Create default representation if not already created
        m_cameraOrientationWidget->CreateDefaultRepresentation();

        // Preserve zoom across gizmo clicks (VTK resets the camera after
        // orienting it; see onOrientWidgetInteraction).
        auto zoomObs = vtkSmartPointer<vtkMemberFunctionCommand<VtkVis>>::New();
        zoomObs->SetCallback(*this, &VtkVis::onOrientWidgetInteraction);
        m_cameraOrientationWidget->AddObserver(
                vtkCommand::StartInteractionEvent, zoomObs);
        m_cameraOrientationWidget->AddObserver(vtkCommand::EndInteractionEvent,
                                               zoomObs);

        // Configure representation (ParaView defaults from
        // views_remotingviews.xml)
        auto* rep = vtkCameraOrientationRepresentation::SafeDownCast(
                m_cameraOrientationWidget->GetRepresentation());
        if (rep) {
            int winW = 800;
            int winH = 600;
            if (auto rw = getRenderWindow()) {
                if (int* winSize = rw->GetSize()) {
                    winW = winSize[0];
                    winH = winSize[1];
                }
            }
            const double dpr =
                    (m_ownerDisplay && m_ownerDisplay->asWidget())
                            ? m_ownerDisplay->asWidget()->devicePixelRatioF()
                            : 1.0;
            const int widgetSize =
                    cameraOrientationWidgetPixelSize(winW, winH, dpr);
            rep->SetSize(widgetSize, widgetSize);
            rep->AnchorToUpperRight();
            if (auto* orientRep =
                        vtkCameraOrientationRepresentation::SafeDownCast(rep)) {
                // Keep VTK's raster font size (128): the label texture is
                // stretched onto a fixed-size handle, so a smaller font only
                // lowers its resolution (blurry letters on HiDPI screens).
                vtkTextProperty* labels[] = {
                        orientRep->GetXPlusLabelProperty(),
                        orientRep->GetYPlusLabelProperty(),
                        orientRep->GetZPlusLabelProperty(),
                        orientRep->GetXMinusLabelProperty(),
                        orientRep->GetYMinusLabelProperty(),
                        orientRep->GetZMinusLabelProperty()};
                for (auto* tp : labels) {
                    if (!tp) continue;
                    tp->SetFontFamilyToArial();
                    tp->BoldOn();
                    tp->SetJustificationToCentered();
                    tp->SetVerticalJustificationToCentered();
                }
                orientRep->Modified();
            }
            m_cameraOrientationWidget->SquareResize();
        }

        CVLog::PrintVerbose("[VtkVis] Camera Orientation Widget created");
    } else {
        m_cameraOrientationWidget->SetParentRenderer(renderer);
        m_cameraOrientationWidget->SetInteractor(interactor);
        m_cameraOrientationWidget->SetPriority(1.0);
        if (show) {
            if (auto* rep = vtkCameraOrientationRepresentation::SafeDownCast(
                        m_cameraOrientationWidget->GetRepresentation())) {
                int winW = 800;
                int winH = 600;
                if (auto rw = getRenderWindow()) {
                    if (int* winSize = rw->GetSize()) {
                        winW = winSize[0];
                        winH = winSize[1];
                    }
                }
                const double dpr =
                        (m_ownerDisplay && m_ownerDisplay->asWidget())
                                ? m_ownerDisplay->asWidget()
                                          ->devicePixelRatioF()
                                : 1.0;
                const int widgetSize =
                        cameraOrientationWidgetPixelSize(winW, winH, dpr);
                rep->SetSize(widgetSize, widgetSize);
                rep->AnchorToUpperRight();
            }
            m_cameraOrientationWidget->SquareResize();
        }
    }

    // Update visibility and observer state.  vtkCameraOrientationWidget wires
    // its picking/event observers in On()/Off(); changing the representation
    // visibility alone leaves the corner marker visible but non-interactive.
    auto* rep = m_cameraOrientationWidget->GetRepresentation();
    if (rep) {
        rep->SetVisibility(show);
    }

    // Guard against re-enabling the interactor while the owning view is in
    // signal-only mode (e.g. segment tool active).
    const bool signalOnly =
            m_ownerDisplay && (m_ownerDisplay->getInteractionMode() ==
                               ecvGenericGLDisplay::INTERACT_SEND_ALL_SIGNALS);

    if (show) {
        if (!signalOnly) {
            interactor->Enable();
        }
        m_cameraOrientationWidget->SetProcessEvents(!signalOnly);
        m_cameraOrientationWidget->On();
        m_cameraOrientationWidget->SquareResize();
    } else {
        m_cameraOrientationWidget->Off();
        m_cameraOrientationWidget->SetProcessEvents(false);
        if (rep) {
            rep->SetVisibility(false);
        }
    }

    UpdateScreen();
    if (auto rw = getRenderWindow()) {
        rw->Render();
    }
}

void VtkVis::RefreshOverlayWidgets() {
    vtkRenderer* renderer = getCurrentRenderer();
    vtkRenderWindowInteractor* interactor = getRenderWindowInteractor();
    auto rw = getRenderWindow();
    if (!renderer || !interactor || !rw) return;

    constexpr int minLayers = 3;
    if (rw->GetNumberOfLayers() < minLayers) {
        rw->SetNumberOfLayers(minLayers);
    }

    if (m_cameraOrientationWidget) {
        auto* rep = m_cameraOrientationWidget->GetRepresentation();
        const bool shouldShow = rep && rep->GetVisibility();
        m_cameraOrientationWidget->SetParentRenderer(renderer);
        m_cameraOrientationWidget->SetInteractor(interactor);
        if (shouldShow) {
            if (auto* orientRep =
                        vtkCameraOrientationRepresentation::SafeDownCast(rep)) {
                int winW = 800;
                int winH = 600;
                if (int* winSize = rw->GetSize()) {
                    winW = winSize[0];
                    winH = winSize[1];
                }
                const double dpr =
                        (m_ownerDisplay && m_ownerDisplay->asWidget())
                                ? m_ownerDisplay->asWidget()
                                          ->devicePixelRatioF()
                                : 1.0;
                const int widgetSize =
                        cameraOrientationWidgetPixelSize(winW, winH, dpr);
                orientRep->SetSize(widgetSize, widgetSize);
                orientRep->AnchorToUpperRight();
                orientRep->Modified();
            }
            const bool signalOnly =
                    m_ownerDisplay &&
                    (m_ownerDisplay->getInteractionMode() ==
                     ecvGenericGLDisplay::INTERACT_SEND_ALL_SIGNALS);
            if (!signalOnly) {
                interactor->Enable();
            }
            m_cameraOrientationWidget->SetProcessEvents(!signalOnly);
            m_cameraOrientationWidget->On();
            m_cameraOrientationWidget->SquareResize();
        }
    }

    if (m_axes_widget && m_axes_widget->GetEnabled()) {
        m_axes_widget->SetInteractor(interactor);
        UpdateOrientationMarkerLayout();
        m_axes_widget->SetEnabled(true);
    }

    rw->Modified();
    UpdateScreen();
}

vtkCameraOrientationWidget* VtkVis::getCameraOrientationWidget() const {
    return m_cameraOrientationWidget;
}

bool VtkVis::IsCameraOrientationWidgetShown() const {
    if (!m_cameraOrientationWidget) {
        return false;
    }

    auto* rep = m_cameraOrientationWidget->GetRepresentation();
    return rep ? (rep->GetVisibility() != 0) : false;
}

void VtkVis::EnsureCameraOrientationWidgetProcessEvents() {
    if (!m_cameraOrientationWidget || !IsCameraOrientationWidgetShown()) return;

    vtkRenderWindowInteractor* interactor = getRenderWindowInteractor();
    if (!interactor) return;

    if (m_cameraOrientationWidget->GetInteractor() != interactor) {
        m_cameraOrientationWidget->SetInteractor(interactor);
    }
    if (!m_cameraOrientationWidget->GetEnabled()) {
        m_cameraOrientationWidget->On();
    }
    m_cameraOrientationWidget->SetProcessEvents(true);
}

bool VtkVis::EnsureCameraOrientationWidgetInteractive() {
    if (!m_cameraOrientationWidget || !IsCameraOrientationWidgetShown())
        return false;

    vtkRenderWindowInteractor* interactor = getRenderWindowInteractor();
    vtkRenderer* renderer = getCurrentRenderer();
    auto rw = getRenderWindow();
    if (!interactor || !renderer || !rw) return false;

    int* winSize = rw->GetSize();
    if (!winSize || winSize[0] <= 0 || winSize[1] <= 0) return false;

    constexpr int minLayers = 3;
    if (rw->GetNumberOfLayers() < minLayers) {
        rw->SetNumberOfLayers(minLayers);
    }

    m_cameraOrientationWidget->SetParentRenderer(renderer);

    if (m_cameraOrientationWidget->GetInteractor() != interactor) {
        m_cameraOrientationWidget->SetInteractor(interactor);
    }

    // If the widget's renderer was disconnected from the render window
    // (e.g. by stripExtraRenderers), force a full re-enable cycle.
    auto* widgetRen = m_cameraOrientationWidget->GetDefaultRenderer();
    if (widgetRen) {
        auto* coll = rw->GetRenderers();
        bool found = false;
        if (coll) {
            coll->InitTraversal();
            while (auto* r = coll->GetNextItem()) {
                if (r == widgetRen) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            m_cameraOrientationWidget->Off();
        }
    }

    if (!m_cameraOrientationWidget->GetEnabled()) {
        m_cameraOrientationWidget->On();
    }
    m_cameraOrientationWidget->SetProcessEvents(true);

    if (auto* orientRep = vtkCameraOrientationRepresentation::SafeDownCast(
                m_cameraOrientationWidget->GetRepresentation())) {
        const double dpr =
                (m_ownerDisplay && m_ownerDisplay->asWidget())
                        ? m_ownerDisplay->asWidget()->devicePixelRatioF()
                        : 1.0;
        const int widgetSize =
                cameraOrientationWidgetPixelSize(winSize[0], winSize[1], dpr);
        orientRep->SetSize(widgetSize, widgetSize);
        orientRep->AnchorToUpperRight();
    }
    m_cameraOrientationWidget->SquareResize();
    return true;
}

bool VtkVis::IsMouseOverCameraOrientationWidget(int qtX, int qtY) const {
    if (!IsCameraOrientationWidgetShown() || !m_cameraOrientationWidget ||
        !interactor_)
        return false;

    auto* rep = vtkCameraOrientationRepresentation::SafeDownCast(
            m_cameraOrientationWidget->GetRepresentation());
    auto* ren = const_cast<VtkVis*>(this)->getCurrentRenderer();
    auto* rw = interactor_->GetRenderWindow();
    if (!rep || !ren || !rw) return false;

    int* winSize = rw->GetSize();
    if (!winSize || winSize[0] <= 0 || winSize[1] <= 0) return false;

    const double dpr =
            (m_ownerDisplay && m_ownerDisplay->asWidget())
                    ? ecvDisplayCoordinates::dprOf(m_ownerDisplay->asWidget())
                    : 1.0;
    const double dispX = ecvDisplayCoordinates::toPhysicalF(qtX, dpr);
    const double dispY =
            winSize[1] - 1.0 - ecvDisplayCoordinates::toPhysicalF(qtY, dpr);

    auto* widget = const_cast<vtkCameraOrientationWidget*>(
            m_cameraOrientationWidget.GetPointer());
    if (widget && widget->GetDefaultRenderer() &&
        widget->GetDefaultRenderer()->IsInViewport(static_cast<int>(dispX),
                                                   static_cast<int>(dispY))) {
        return true;
    }

    int size[2] = {100, 100};
    rep->GetSize(size);

    double vp[4];
    ren->GetViewport(vp);
    const double renX1 = vp[2] * winSize[0];
    const double renY1 = vp[3] * winSize[1];
    const double x0 = renX1 - size[0];
    const double y0 = renY1 - size[1];
    const double pad = std::max(8.0, static_cast<double>(size[0]) * 0.15);
    return dispX >= x0 - pad && dispX <= renX1 + pad && dispY >= y0 - pad &&
           dispY <= renY1 + pad;
}

void VtkVis::RemoveDataAxesGrid(const std::string& viewID) {
    auto it = m_dataAxesGridMap.find(viewID);
    if (it == m_dataAxesGridMap.end()) {
        return;
    }

    vtkRenderer* renderer = getCurrentRenderer();
    if (renderer && it->second) {
        renderer->RemoveViewProp(it->second);
    }

    m_dataAxesGridMap.erase(it);
}

}  // namespace Visualization
