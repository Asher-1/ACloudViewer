// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// VTK's GL loader must precede Qt's OpenGL headers.
#include <vtkVersion.h>
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
#include <vtk_glad.h>
#else
#include <vtk_glew.h>
#endif

#include <CVLog.h>
#include <VTKExtensions/Views/GridAxes/vtkGridAxesActor3D.h>
#include <VTKExtensions/Views/vtkPVLODActor.h>
#include <ecvBBox.h>
#include <ecvDisplayCoordinates.h>
#include <ecvDisplayTypes.h>
#include <ecvDrawContext.h>
#include <ecvGenericDisplayTools.h>
#include <ecvGenericPointCloud.h>
#include <ecvGenericVisualizer3D.h>
#include <ecvHObject.h>
#include <ecvHObjectCaster.h>
#include <ecvRenderingTools.h>
#include <ecvRepresentationManager.h>
#include <ecvUndoManager.h>
#include <ecvViewManager.h>
#include <ecvViewRepresentation.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkBoundingBox.h>
#include <vtkCallbackCommand.h>
#include <vtkCamera.h>
#include <vtkCameraPass.h>
#include <vtkCompositeDataDisplayAttributes.h>
#include <vtkCompositeDataIterator.h>
#include <vtkCompositeDataSet.h>
#include <vtkCompositePolyDataMapper.h>
#include <vtkOutlineSource.h>

#include "vtkGLView.h"

#if VTK_VERSION_NUMBER < VTK_VERSION_CHECK(9, 5, 0)
#include <vtkCompositePolyDataMapper2.h>
#endif
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 6, 0)
#include <vtkUniformGridAMRIterator.h>
#endif
#include <vtkCutter.h>
#include <vtkDataObjectTreeIterator.h>
#include <vtkDataSet.h>
#include <vtkDefaultPass.h>
#include <vtkEDLShading.h>
#include <vtkTransform.h>
#include <vtkTransformFilter.h>

class vtkEDLShadingCustom : public vtkEDLShading {
public:
    static vtkEDLShadingCustom* New() {
        auto* p = new vtkEDLShadingCustom;
        p->InitializeObjectBase();
        return p;
    }
    vtkTypeMacro(vtkEDLShadingCustom, vtkEDLShading);

    void SetLowResFactor(int f) {
        EDLLowResFactor = (f < 1) ? 1 : f;
        this->Modified();
    }
    int GetLowResFactor() const { return EDLLowResFactor; }
};
#include <ecvViewTitleRegistry.h>
#include <vtkCollection.h>
#include <vtkDataSetMapper.h>
#include <vtkFieldData.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkImplicitPlaneRepresentation.h>
#include <vtkImplicitPlaneWidget2.h>
#include <vtkLightsPass.h>
#include <vtkMapper.h>
#include <vtkMath.h>
#include <vtkMatrix4x4.h>
#include <vtkNew.h>
#include <vtkOpaquePass.h>
#include <vtkOpenGLFXAAPass.h>
#include <vtkOverlayPass.h>
#include <vtkPlane.h>
#include <vtkPlaneCollection.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkRenderPass.h>
#include <vtkRenderPassCollection.h>
#include <vtkRenderStepsPass.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkScalarsToColors.h>
#include <vtkSequencePass.h>
#include <vtkStringArray.h>
#include <vtkTextProperty.h>
#include <vtkTranslucentPass.h>
#include <vtkVolumetricPass.h>

#include <Eigen/Core>
#include <QSettings>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <unordered_map>

#include "ImageVis.h"
#include "Tools/Common/ecvTools.h"
#include "VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h"
#include "VTKExtensions/InteractionStyle/vtkPVTrackballRotate.h"
#include "VTKExtensions/Widgets/QVTKWidgetCustom.h"
#include "VtkDisplayTools.h"
#include "VtkUtils/vtkutils.h"
#include "VtkVis.h"

namespace {

// Rodrigues rotation: rotate vector v around unit axis k by angle theta
// (radians)
static CCVector3d rodriguesRotate(const CCVector3d& v,
                                  const CCVector3d& k,
                                  double theta) {
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    return v * ct + k.cross(v) * st + k * (k.dot(v)) * (1.0 - ct);
}

// CloudCompare-compatible locked rotation: builds absolute view orientation
// from accumulated azimuth and elevation angles, then applies to VTK camera.
// This matches ccGLUtils::GenerateViewMat(vertDir, vertAngle, orthoAngle).
static void applyLockedRotationToVtkCamera(vtkCamera* camera,
                                           const CCVector3d& lockedAxis,
                                           double azimuthRad,
                                           double elevationRad,
                                           const CCVector3d& pivot,
                                           double dist) {
    if (!camera || dist <= 1.0e-12) return;

    // CloudCompare's GenerateViewMat logic:
    // viewMat = horizRot * baseFrame * vertRot
    // Where:
    //   vertRot = rotation by azimuth about lockedAxis
    //   baseFrame = FromViewDirAndUpDir(orthoDir, lockedAxis)
    //   horizRot = rotation by elevation about local X axis (world +X after
    //   base transform)
    //
    // The view matrix transforms world → camera space. Camera looks along -Z,
    // up is +Y. Extract camera params: forward = -row2, up = row1

    CCVector3d axis = lockedAxis;
    axis.normalize();
    CCVector3d orthoDir = axis.orthogonal();
    orthoDir.normalize();

    // Base frame: camera looks along orthoDir, up = axis
    // side = orthoDir x axis
    CCVector3d side = orthoDir.cross(axis);
    side.normalize();
    // Recompute up = side x orthoDir
    CCVector3d up = side.cross(orthoDir);
    up.normalize();

    // After base frame: forward = orthoDir, up = up (≈axis), side = side
    // Apply vertRot (azimuth): rotate the forward direction around the locked
    // axis
    CCVector3d fwd = rodriguesRotate(orthoDir, axis, azimuthRad);
    fwd.normalize();
    // Side also rotates with azimuth
    CCVector3d sideRotated = rodriguesRotate(side, axis, azimuthRad);
    sideRotated.normalize();

    // Apply horizRot (elevation): rotate forward and up around the rotated side
    // axis This matches CloudCompare's horizRot about the local X axis (which
    // is 'side')
    CCVector3d fwdFinal = rodriguesRotate(fwd, sideRotated, elevationRad);
    fwdFinal.normalize();
    CCVector3d upFinal = rodriguesRotate(axis, sideRotated, elevationRad);
    upFinal.normalize();

    // VTK camera: position = pivot - forward*dist, focal = pivot, viewUp = up
    camera->SetFocalPoint(pivot.x, pivot.y, pivot.z);
    camera->SetPosition(pivot.x - fwdFinal.x * dist,
                        pivot.y - fwdFinal.y * dist,
                        pivot.z - fwdFinal.z * dist);
    camera->SetViewUp(upFinal.x, upFinal.y, upFinal.z);
    camera->OrthogonalizeViewUp();
}

}  // namespace

int vtkGLView::s_nextWindowID = 1000;

vtkGLView::vtkGLView(QMainWindow* parent) : QObject(parent) {
    m_uniqueID = ++s_nextWindowID;
    m_viewTypeKey = QStringLiteral("Render View");
    m_title = ecvViewTitleRegistry::instance().allocate(m_viewTypeKey);
    m_ctx.viewportParams.viewMat.toIdentity();
    m_ctx.viewportParams.setCameraCenter(CCVector3d(0.0, 0.0, 1.0));
    m_ctx.lockedRotationBaseMat.toIdentity();

    m_ctx.viewMatd.toIdentity();
    m_ctx.projMatd.toIdentity();
    m_timer.start();
}

void vtkGLView::setViewXmlLabel(const QString& xmlLabel) {
    if (xmlLabel.isEmpty() || xmlLabel == m_viewTypeKey) return;
    if (!m_viewTypeKey.isEmpty() && !m_title.isEmpty()) {
        ecvViewTitleRegistry::instance().release(m_viewTypeKey, m_title);
    }
    m_viewTypeKey = xmlLabel;
    m_title = ecvViewTitleRegistry::instance().allocate(m_viewTypeKey);
}

void vtkGLView::shutdown() {
    if (m_shutdownDone) return;
    m_shutdownDone = true;

    blockSignals(true);
    m_deferredPickingTimer.stop();
    disconnect(this, nullptr, nullptr, nullptr);

    if (m_visualizer3D) {
        disconnect(m_visualizer3D.get(), nullptr, this, nullptr);
        if (m_displayTools) {
            disconnect(m_visualizer3D.get(), nullptr, m_displayTools, nullptr);
        }
    }

    disableContext2DOverlay();
    removeSlicePlane();
    if (m_slicePlaneWidget) {
        m_slicePlaneWidget->Off();
        m_slicePlaneWidget = nullptr;
    }
    m_slicePlane = nullptr;
    if (m_visualizer3D && m_visualizer3D->getCurrentRenderer()) {
        auto* renderer = m_visualizer3D->getCurrentRenderer();
        for (const auto& actor : m_multiSliceActors)
            renderer->RemoveActor(actor);
        if (m_sliceCubeAxes) renderer->RemoveViewProp(m_sliceCubeAxes);
    }
    m_multiSliceActors.clear();
    m_sliceCubeAxes = nullptr;

    if (m_vtkWidget) {
        m_vtkWidget->blockSignals(true);
        m_vtkWidget->setOwnerView(nullptr);
        if (auto* rw = m_vtkWidget->renderWindow()) {
            if (auto* iren = rw->GetInteractor()) {
                iren->Disable();
                iren->TerminateApp();
            }
            rw->Finalize();
        }
    }

    m_visualizer3D.reset();
    m_displayTools = nullptr;
}

vtkGLView::~vtkGLView() {
    shutdown();

    if (!m_viewTypeKey.isEmpty() && !m_title.isEmpty()) {
        ecvViewTitleRegistry::instance().release(m_viewTypeKey, m_title);
    }
    emit aboutToClose(this);

    if (m_globalDBRoot) {
        m_globalDBRoot->removeFromDisplay_recursive(this);
    }

    ecvRepresentationManager::instance().removeRepresentationsForView(this);
    ecvViewManager::instance().unregisterView(this);

    // The owner unregisters what Create() registered: the destroyed() hook
    // is not guaranteed (vtkComparativeViewWidget::destroyRenderSubViews()
    // disconnects the widget before deleting the view), and a stale entry
    // makes a later widget at the same address look like a render view.
    // No setParent(nullptr): reparenting a QOpenGLWidget to a new top-level
    // window recreates its GL context (~1 s).
    if (m_vtkWidget) {
        ecvGenericGLDisplay::UnregisterGLDisplay(m_vtkWidget);
        delete m_vtkWidget;
        m_vtkWidget = nullptr;
    }

    delete m_hotZone;
    m_hotZone = nullptr;

    delete m_rectPickingPoly;
    m_rectPickingPoly = nullptr;

    if (m_winDBRoot) {
        delete m_winDBRoot;
        m_winDBRoot = nullptr;
    }
}

namespace {
ecvGenericGLDisplay* vtkGLViewFactory(QWidget* parent,
                                      bool silentInit,
                                      bool offscreen) {
    Q_UNUSED(offscreen);
    QMainWindow* mw = qobject_cast<QMainWindow*>(parent);
    return vtkGLView::Create(mw, false, !silentInit);
}

bool s_factoryRegistered = false;
}  // namespace

vtkGLView* vtkGLView::Create(QMainWindow* parent,
                             bool stereoMode,
                             bool loadDefaultPerspective) {
    if (!s_factoryRegistered) {
        ecvGenericGLDisplay::SetViewFactory(vtkGLViewFactory);
        s_factoryRegistered = true;
    }

    auto* view = new vtkGLView(parent);
    view->initVtkPipeline(parent, stereoMode, loadDefaultPerspective);

    view->m_winDBRoot =
            new ccHObject(QString("DB.GLView_%1").arg(view->m_uniqueID));

    ecvGenericGLDisplay::RegisterGLDisplay(view->m_vtkWidget, view);
    ecvViewManager::instance().registerView(view);

    view->setPickingMode(DEFAULT_PICKING);
    view->setInteractionMode(MODE_TRANSFORM_CAMERA);

    if (Visualization::VtkVis* vis = view->getVisualizer3D()) {
        vis->setUndoManager(ecvViewManager::instance().undoManager());
    }

    // Initial updateScene to ensure scale bar and other widgets display
    // correctly after view creation (especially in orthographic mode which is
    // the default)
    QTimer::singleShot(200, view, [view]() {
        if (view && view->m_vtkWidget) {
            view->updateScene();
        }
    });

    return view;
}

void vtkGLView::initVtkPipeline(QMainWindow* parent,
                                bool stereoMode,
                                bool loadDefaultPerspective) {
    m_displayTools = static_cast<Visualization::VtkDisplayTools*>(
            ecvViewManager::instance().displayTools());
    m_vtkWidget = new QVTKWidgetCustom(parent, m_displayTools, stereoMode);
    m_vtkWidget->setOwnerView(this);
    m_vtkWidget->connectSignalsTo(m_displayTools);
    connect(m_vtkWidget, &QObject::destroyed, this, [this]() {
        ecvGenericGLDisplay::UnregisterGLDisplay(m_vtkWidget);
        m_vtkWidget = nullptr;
    });

    auto renderer = vtkSmartPointer<vtkRenderer>::New();
    auto renderWindow = vtkSmartPointer<vtkGenericOpenGLRenderWindow>::New();
    renderWindow->AddRenderer(renderer);

    auto interactorStyle =
            vtkSmartPointer<VTKExtensions::vtkCustomInteractorStyle>::New();

    m_visualizer3D = std::make_shared<Visualization::VtkVis>(
            renderer, renderWindow, interactorStyle, m_title.toStdString(),
            false);
    m_visualizer3D->setOwnerDisplay(this);

    m_vtkWidget->SetRenderWindow(renderWindow);
    m_visualizer3D->setupInteractor(m_vtkWidget->GetInteractor(),
                                    m_vtkWidget->GetRenderWindow());
    m_vtkWidget->initVtk(m_visualizer3D->getRenderWindowInteractor(), false);
    m_vtkWidget->setCustomInteractorStyle(
            m_visualizer3D->get3DInteractorStyle());
    m_visualizer3D->initialize();

    // CloudCompare model: each ccGLWindow owns its projection mode; QSettings
    // only seeds the first/primary view. Additional views inherit from their
    // source view via copyPrimaryViewConfig(), not the global default.
    if (loadDefaultPerspective) {
        bool savedPerspectiveView = false;
        bool savedObjectCenteredView = true;
        {
            QSettings settings;
            settings.beginGroup("ACVWindow");
            savedPerspectiveView =
                    settings.value("perspectiveView", false).toBool();
            // Match CC: object-centered is always forced on load
            savedObjectCenteredView = true;
            settings.endGroup();
        }
        setPerspectiveState(savedPerspectiveView, savedObjectCenteredView,
                            true);
    } else {
        setPerspectiveState(m_ctx.viewportParams.perspectiveView,
                            m_ctx.viewportParams.objectCenteredView, false);
    }

    if (ecvDisplayTools::USE_2D) {
        m_visualizer2D = std::make_shared<Visualization::ImageVis>(
                m_title.toStdString() + "_2D", false);
        m_visualizer2D->setRender(m_vtkWidget->getVtkRender());
        m_visualizer2D->setupInteractor(m_vtkWidget->GetInteractor(),
                                        m_vtkWidget->GetRenderWindow());
        m_visualizer3D->setInteractionModeChangedCallback([this](int mode) {
            if (m_visualizer2D) {
                m_visualizer2D->setImageInteractionMode(
                        mode == Visualization::VtkVis::INTERACTION_MODE_2D);
            }
        });
        m_visualizer2D->setImageInteractionMode(
                m_visualizer3D->getInteractionMode() ==
                Visualization::VtkVis::INTERACTION_MODE_2D);
    }

    connect(m_visualizer3D.get(),
            &ecvGenericVisualizer3D::interactorPointPickedEvent, m_displayTools,
            &ecvDisplayTools::onPointPicking, Qt::UniqueConnection);

    if (!m_hotZone && m_vtkWidget) {
        m_hotZone = new ecvHotZone(m_vtkWidget);
    }

    m_deferredPickingTimer.setSingleShot(true);
    m_deferredPickingTimer.setInterval(100);
    connect(&m_deferredPickingTimer, &QTimer::timeout, this, [this]() {
        // No forced Render() here: the interaction render loop already keeps
        // the on-screen frame current, and the selection passes re-render
        // with their own buffer capture. A full scene render per click on a
        // 286-camera / multi-million-point scene stalled every pick by
        // hundreds of milliseconds.
        syncVtkCameraToContext();

        m_displayTools->setPickingTargetView(this);
        m_displayTools->doPicking();
    });

    // Relay picking signals from the singleton ecvDisplayTools to this
    // per-view vtkGLView.  Plugins connect to signalSource() (== this),
    // but ProcessPickingResult() emits from the singleton.  Without this
    // relay, embedded views (e.g. qBroom) never receive itemPicked.
    // The filter ensures only the view that initiated the pick re-emits.
    connect(m_displayTools, &ecvDisplayTools::itemPicked, this,
            [this](ccHObject* entity, unsigned subEntityID, int x, int y,
                   const CCVector3& P) {
                if (m_displayTools->m_pickingTargetView == this) {
                    emit itemPicked(entity, subEntityID, x, y, P);
                }
            });
    connect(m_displayTools, &ecvDisplayTools::itemPickedFast, this,
            [this](ccHObject* entity, int subEntityID, int x, int y) {
                if (m_displayTools->m_pickingTargetView == this) {
                    emit itemPickedFast(entity, subEntityID, x, y);
                }
            });

    connect(
            &ecvRepresentationManager::instance(),
            &ecvRepresentationManager::representationChanged, this,
            [this](ecvViewRepresentation* rep) {
                if (rep && rep->getView() == this) {
                    redraw(false, true);
                }
            },
            Qt::QueuedConnection);
    connect(
            &ecvRepresentationManager::instance(),
            &ecvRepresentationManager::representationRemoved, this,
            [this](ccHObject*, ecvGenericGLDisplay* view) {
                if (view == this && !m_shutdownDone &&
                    (m_sliceMode || !m_multiSliceActors.empty()))
                    updateScene();
            },
            Qt::QueuedConnection);
}

// ================================================================
// Core overrides (existing)
// ================================================================

void vtkGLView::redraw(bool only2D, bool forceRedraw) {
    // Bottleneck probe: interactive redraws (rotate/zoom) must stay within
    // the frame budget; stalls show up here first. Threshold-gated.
    QElapsedTimer redrawTimer;
    redrawTimer.start();
    if (m_shutdownDone || !m_visualizer3D || !m_vtkWidget) return;

    // Prevent re-entrant redraws.  VTK's vtkRenderWindow::Render() is
    // not re-entrant; calling it while already inside a render causes
    // deadlocks or corrupted state.  This can happen when:
    //   - ensureRepresentation() emits representationChanged during draw
    //   - ecvRedrawScope destructor triggers redraw inside updateLabel()
    //   - any signal handler calls redraw() during the draw pipeline
    if (m_insideRedraw) {
        CVLog::Warning(
                "[vtkGLView::redraw] RE-ENTRANT redraw blocked (view %d)",
                m_uniqueID);
        m_shouldBeRefreshed = true;
        return;
    }
    m_insideRedraw = true;

    // Ensure effectiveCtx() resolves to THIS view's context for the
    // entire duration of drawing. Without this guard, any code calling
    // effectiveCtx() during a direct redraw (Qt resize, interaction)
    // would get the primary view's context, causing wrong viewport
    // dimensions for widgets/overlays in split windows.
    ecvViewManager::ScopedRenderOverride viewGuard(this);

    // Sync per-view glViewport from the actual widget so that
    // ComputeActualPixelSize() (which reads effectiveCtx().glViewport)
    // returns correct dimensions for this sub-window.
    const double dpr = ecvDisplayCoordinates::dprOf(m_vtkWidget);
    m_ctx.glViewport = QRect(
            0, 0, ecvDisplayCoordinates::toPhysical(m_vtkWidget->width(), dpr),
            ecvDisplayCoordinates::toPhysical(m_vtkWidget->height(), dpr));

    // --- Build draw context from per-view state ---
    CC_DRAW_CONTEXT context;
    getContext(context);
    context.forceRedraw = forceRedraw;
    const auto tDrawTree = std::chrono::steady_clock::now();
    auto* probeDt =
            dynamic_cast<Visualization::VtkDisplayTools*>(m_displayTools);
    if (probeDt) probeDt->resetDrawProbe();
    ccHObject::resetDrawSelfProbe();

    // --- Background ---
    context.drawingFlags = CC_DRAW_2D;
    if (m_ctx.interactionFlags &
        ecvGenericGLDisplay::INTERACT_TRANSFORM_ENTITIES) {
        context.drawingFlags |= CC_VIRTUAL_TRANS_ENABLED;
    }

    const ecvGui::ParamStruct& displayParams = getDisplayParameters();
    if (displayParams.drawBackgroundGradient) {
        const ecvColor::Rgbub& bkgCol2 = displayParams.backgroundCol;
        ecvColor::Rgbub bkgCol1;
        bkgCol1.r = 255 - displayParams.textDefaultCol.r;
        bkgCol1.g = 255 - displayParams.textDefaultCol.g;
        bkgCol1.b = 255 - displayParams.textDefaultCol.b;
        context.backgroundCol = bkgCol1;
        context.backgroundCol2 = bkgCol2;
        context.drawBackgroundGradient = true;
    } else {
        const ecvColor::Rgbub& bkgCol = displayParams.backgroundCol;
        context.backgroundCol = bkgCol;
        context.backgroundCol2 = bkgCol;
        context.drawBackgroundGradient = false;
    }

    m_vtkWidget->setBackgroundColor(
            ecvTools::TransFormRGB(context.backgroundCol),
            ecvTools::TransFormRGB(context.backgroundCol2),
            context.drawBackgroundGradient);

    // Sync VTK camera → m_ctx matrices so getGLCameraParameters()
    // returns valid projection/modelview for 2D label positioning.
    syncVtkCameraToContext();

    // --- 3D pass ---
    // CC_LIGHT_ENABLED is always set for VTK views because VTK handles
    // lighting in its own pipeline. Without this flag, normals display
    // is blocked by the MACRO_LightIsEnabled check in drawMeOnly.
    if (!only2D && m_globalDBRoot) {
        context.drawingFlags = CC_DRAW_3D | CC_DRAW_FOREGROUND |
                               CC_LIGHT_ENABLED | CC_DRAW_MESH_SYNC;
        context.visible = true;
        QElapsedTimer globalTreeTimer;
        globalTreeTimer.start();
        m_globalDBRoot->draw(context);
        const qint64 gMs = globalTreeTimer.elapsed();
        if (gMs > 50 && CVLog::diagnosticsEnabled()) {
            CVLog::Print("[redraw] global-tree pass took %lld ms",
                         static_cast<long long>(gMs));
        }
    }
    if (!only2D && m_winDBRoot) {
        context.drawingFlags = CC_DRAW_3D | CC_DRAW_FOREGROUND |
                               CC_LIGHT_ENABLED | CC_DRAW_MESH_SYNC;
        context.visible = true;
        context.skipDisplayCheck = true;
        m_winDBRoot->draw(context);
        const double drawMs =
                std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tDrawTree)
                        .count();
        if (drawMs > 50.0 && CVLog::diagnosticsEnabled()) {
            CVLog::Print("[redraw] draw-tree pass took %.1f ms", drawMs);
        }
        if (probeDt) probeDt->logDrawProbe(forceRedraw ? "force" : "plain");
        ccHObject::logDrawSelfProbe();

        context.skipDisplayCheck = false;
    }

    if (!only2D && m_visualizer3D) m_visualizer3D->endMeshSync();

    // --- 2D foreground pass ---
    // Reset context.visible: the 3D pass may leave it false (e.g. when the
    // last traversed entity was hidden), which would cascade through the
    // ancestorVisible logic and hide actors that were just shown in 3D.
    context.visible = true;
    context.drawingFlags = CC_DRAW_2D | CC_DRAW_FOREGROUND;
    if (m_ctx.interactionFlags &
        ecvGenericGLDisplay::INTERACT_TRANSFORM_ENTITIES) {
        context.drawingFlags |= CC_VIRTUAL_TRANS_ENABLED;
    }
    if (m_globalDBRoot) m_globalDBRoot->draw(context);
    if (m_winDBRoot) {
        context.skipDisplayCheck = true;
        m_winDBRoot->draw(context);
        context.skipDisplayCheck = false;
    }

    // --- Color ramp ---
    ccRenderingTools::DrawColorRamp(context);

    // --- Scale bar ---
    if (m_vtkWidget) {
        m_vtkWidget->setScaleBarVisible(m_ctx.displayOverlayEntities &&
                                        !m_ctx.viewportParams.perspectiveView);
    }

    // --- Messages overlay (per-view) ---
    if (!m_messagesToDisplay.empty()) {
        int currentTime = m_timer.elapsed() / 1000;

        // Remove expired messages and clean up their VTK text actors
        for (auto it = m_messagesToDisplay.begin();
             it != m_messagesToDisplay.end();) {
            if (currentTime > it->messageValidity_sec) {
                WIDGETS_PARAMETER rmParam(WIDGETS_TYPE::WIDGET_T2D,
                                          it->message);
                rmParam.context.display = this;
                removeWidgets(rmParam);
                it = m_messagesToDisplay.erase(it);
            } else {
                ++it;
            }
        }

        if (!m_ctx.displayOverlayEntities) {
            // Overlays off: drop the text actors but keep the messages so they
            // come back when overlays are enabled again.
            for (const auto& message : m_messagesToDisplay) {
                WIDGETS_PARAMETER rmParam(WIDGETS_TYPE::WIDGET_T2D,
                                          message.message);
                rmParam.context.display = this;
                removeWidgets(rmParam);
            }
        } else if (!m_messagesToDisplay.empty()) {
            QFont font = m_font;
            QFontMetrics fm(font);
            int margin = fm.height() / 4;
            int ll_currentHeight = m_ctx.glViewport.height() - 10;
            int uc_currentHeight = 10;

            for (const auto& message : m_messagesToDisplay) {
                switch (message.position) {
                    case ecvGenericGLDisplay::LOWER_LEFT_MESSAGE: {
                        ecvDisplayTools::RenderText(
                                10, ll_currentHeight, message.message, font,
                                ecvColor::defaultLabelBkgColor, "", this);
                        int messageHeight = fm.height();
                        ll_currentHeight -= (messageHeight + margin);
                    } break;
                    case ecvGenericGLDisplay::UPPER_CENTER_MESSAGE: {
                        QRect rect = fm.boundingRect(message.message);
                        int x = (m_ctx.glViewport.width() - rect.width()) / 2;
                        int y = uc_currentHeight + rect.height();
                        ecvDisplayTools::RenderText(
                                x, y, message.message, font,
                                ecvColor::defaultLabelBkgColor, "", this);
                        uc_currentHeight += (rect.height() + margin);
                    } break;
                    case ecvGenericGLDisplay::SCREEN_CENTER_MESSAGE: {
                        QFont newFont(font);
                        int fontSize =
                                ecvDisplayTools::GetOptimizedFontSize(12);
                        newFont.setPointSize(fontSize);
                        QRect rect = QFontMetrics(newFont).boundingRect(
                                message.message);
                        ecvDisplayTools::RenderText(
                                (m_ctx.glViewport.width() - rect.width()) / 2,
                                (m_ctx.glViewport.height() - rect.height()) / 2,
                                message.message, newFont,
                                ecvColor::defaultLabelBkgColor, "", this);
                    } break;
                }
            }
        }
    }

    // --- Hot zone / clickable items (Phase M4: direct parameterized call) ---
    if (m_ctx.displayOverlayEntities) {
        m_clickableItems.clear();
        int yStart = 0;
        ecvDisplayTools::DrawClickableItems(0, yStart, m_hotZone,
                                            m_clickableItems, this);
    } else {
        // Overlays off must also drop the actors drawn by the previous frame,
        // otherwise they stay in the renderer and leak into snapshots.
        m_clickableItems.clear();
        ecvDisplayTools::ClearBubbleView(this);
    }

    // The draw pass may have changed source visibility, transforms or native
    // aggregation. Refresh derived geometry from those final owner states.
    updateSlicePlane();
    updateMultiSlices();
    if (m_vtkWidget) {
        m_vtkWidget->makeCurrent();
        if (auto* rw = m_vtkWidget->GetRenderWindow()) {
            const auto tRender = std::chrono::steady_clock::now();
            rw->Render();
            const double renderMs =
                    std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tRender)
                            .count();
            if (renderMs > 100.0 && CVLog::diagnosticsEnabled()) {
                CVLog::Print("[redraw] GPU Render took %.1f ms", renderMs);
            }
        }
        m_vtkWidget->update();
    }

    m_insideRedraw = false;

    // Interactive-redraw probe (threshold-gated): stalls in rotate/zoom show
    // up here first.
    const qint64 redrawMs = redrawTimer.elapsed();
    if (redrawMs > 100 && CVLog::diagnosticsEnabled()) {
        CVLog::Print("[redraw] full redraw took %lld ms",
                     static_cast<long long>(redrawMs));
    }

    // If a redraw was requested while we were inside this redraw (e.g.
    // from representationChanged or ecvRedrawScope during the draw pipeline),
    // schedule it now via a queued single-shot so VTK finishes cleanly first.
    if (m_shouldBeRefreshed) {
        m_shouldBeRefreshed = false;
        QTimer::singleShot(0, this, [this]() { redraw(false, true); });
    } else {
        m_shouldBeRefreshed = false;
    }
}

void vtkGLView::refresh(bool only2D) {
    if (m_shouldBeRefreshed) {
        redraw(only2D);
    }
}

void vtkGLView::toBeRefreshed() { m_shouldBeRefreshed = true; }

const ecvViewportParameters& vtkGLView::getViewportParameters() const {
    // Sync VTK camera state to CC-compatible viewport parameters before
    // returning, so callers (e.g. viewport save) always get current state.
    if (m_visualizer3D) {
        if (vtkCamera* cam = m_visualizer3D->getVtkCamera()) {
            double pos[3], foc[3], up[3];
            cam->GetPosition(pos);
            cam->GetFocalPoint(foc);
            cam->GetViewUp(up);

            auto& vp = const_cast<ecvViewportParameters&>(m_ctx.viewportParams);

            CCVector3d vtkPos(pos[0], pos[1], pos[2]);
            CCVector3d vtkFoc(foc[0], foc[1], foc[2]);
            CCVector3d vtkUp(up[0], up[1], up[2]);

            vp.focal = vtkFoc;
            vp.up = vtkUp;

            CCVector3d forward = vtkFoc - vtkPos;
            double dist = forward.norm();
            if (dist > 1.0e-12) forward /= dist;

            CCVector3d right = forward.cross(vtkUp);
            double rlen = right.norm();
            if (rlen > 1.0e-12) right /= rlen;

            CCVector3d trueUp = right.cross(forward);

            // viewMat is a pure rotation (CC convention):
            //   row0 = right, row1 = up, row2 = -forward
            double* M = vp.viewMat.data();
            M[0] = right.x;
            M[4] = right.y;
            M[8] = right.z;
            M[1] = trueUp.x;
            M[5] = trueUp.y;
            M[9] = trueUp.z;
            M[2] = -forward.x;
            M[6] = -forward.y;
            M[10] = -forward.z;
            M[3] = 0;
            M[7] = 0;
            M[11] = 0;
            M[12] = 0;
            M[13] = 0;
            M[14] = 0;
            M[15] = 1;

            {
                const CCVector3d& pivot =
                        vp.objectCenteredView ? vp.getPivotPoint() : vtkPos;
                // CC convention: pos = pivot + R^T * (cameraCenter - pivot)
                // So: cameraCenter = pivot + R * (pos - pivot)
                CCVector3d diff = vtkPos - pivot;
                CCVector3d ccDiff;
                ccDiff.x = M[0] * diff.x + M[4] * diff.y + M[8] * diff.z;
                ccDiff.y = M[1] * diff.x + M[5] * diff.y + M[9] * diff.z;
                ccDiff.z = M[2] * diff.x + M[6] * diff.y + M[10] * diff.z;
                CCVector3d cc = pivot + ccDiff;

                vp.setCameraCenter(cc, false);
                vp.setFocalDistance(dist);
            }

            if (cam->GetParallelProjection()) {
                int h = m_vtkWidget ? ecvDisplayCoordinates::toPhysical(
                                              m_vtkWidget->height(),
                                              ecvDisplayCoordinates::dprOf(
                                                      m_vtkWidget))
                                    : 1;
                double ps = cam->GetParallelScale();
                if (h > 0) {
                    vp.pixelSize = static_cast<float>(ps * 2.0 / h);
                }
            }
        }
    }
    return m_ctx.viewportParams;
}

void vtkGLView::setViewportParameters(const ecvViewportParameters& params) {
    m_ctx.viewportParams = params;

    if (!m_visualizer3D) return;
    vtkCamera* cam = m_visualizer3D->getVtkCamera();
    if (!cam) return;

    ccGLMatrixd invMv = params.computeViewMatrix();
    invMv.invert();
    const CCVector3d pos = invMv.getTranslationAsVec3D();
    const CCVector3d upDir = params.getUpDir();
    const CCVector3d viewDir = params.getViewDir();

    CCVector3d foc;
    if (m_ctx.bubbleViewModeEnabled) {
        foc = pos + viewDir * 1.0;
    } else if (params.objectCenteredView) {
        foc = params.getPivotPoint();
    } else {
        double dist = params.getFocalDistance();
        if (dist <= 1.0e-12) dist = 1.0;
        foc = pos + viewDir * dist;
    }

    m_ctx.viewportParams.up = upDir;
    m_ctx.viewportParams.focal = foc;

    cam->SetPosition(pos.x, pos.y, pos.z);
    cam->SetFocalPoint(foc.x, foc.y, foc.z);
    cam->SetViewUp(upDir.x, upDir.y, upDir.z);

    if (params.perspectiveView) {
        cam->SetParallelProjection(false);
        const float fov_deg = m_ctx.bubbleViewModeEnabled
                                      ? m_ctx.bubbleViewFov_deg
                                      : params.fov_deg;
        cam->SetViewAngle(static_cast<double>(fov_deg));
    } else {
        cam->SetParallelProjection(true);
        int h = m_vtkWidget ? ecvDisplayCoordinates::toPhysical(
                                      m_vtkWidget->height(),
                                      ecvDisplayCoordinates::dprOf(m_vtkWidget))
                            : 1;
        double ps = static_cast<double>(params.pixelSize) * h * 0.5;
        if (ps > 0) cam->SetParallelScale(ps);
    }

    if (vtkRenderer* ren = m_visualizer3D->getCurrentRenderer()) {
        ren->ResetCameraClippingRange();
        if (m_ctx.minVtkNearClip > 0.0) {
            double clip[2] = {0.0, 0.0};
            cam->GetClippingRange(clip);
            if (clip[0] < m_ctx.minVtkNearClip) {
                cam->SetClippingRange(
                        m_ctx.minVtkNearClip,
                        std::max(clip[1], m_ctx.minVtkNearClip * 10.0));
            }
        }
    }
}

void vtkGLView::enableEDL(bool enable) {
    if (m_edlEnabled == enable) return;
    m_edlEnabled = enable;

    if (!m_visualizer3D) return;
    auto* renderer = m_visualizer3D->getCurrentRenderer();
    if (!renderer) return;

    if (enable) {
        vtkNew<vtkRenderStepsPass> basicPasses;

        auto* edlPass = vtkEDLShadingCustom::New();
        edlPass->SetDelegatePass(basicPasses);
        edlPass->SetLowResFactor(m_edlLowResFactor);
        m_edlPass = edlPass;
        edlPass->Delete();

        if (m_edlFXAAEnabled) {
            vtkNew<vtkOpenGLFXAAPass> fxaaPass;
            fxaaPass->SetDelegatePass(m_edlPass);
            renderer->SetPass(fxaaPass);
        } else {
            renderer->SetPass(m_edlPass);
        }
    } else {
        renderer->SetPass(nullptr);
        m_edlPass = nullptr;
    }
    updateScene();
}

void vtkGLView::setEDLLowResFactor(int factor) {
    m_edlLowResFactor = (factor < 1) ? 1 : factor;
    auto* edl = vtkEDLShadingCustom::SafeDownCast(m_edlPass);
    if (edl) {
        edl->SetLowResFactor(m_edlLowResFactor);
        updateScene();
    }
}

void vtkGLView::setEDLFXAAEnabled(bool enable) {
    if (m_edlFXAAEnabled == enable) return;
    m_edlFXAAEnabled = enable;
    if (m_edlEnabled) {
        m_edlEnabled = false;
        enableEDL(true);
    }
}

namespace {

vtkMapper* sliceSourceMapper(vtkActor* actor) {
    // vtkPVLODActor::GetMapper() returns the currently selected LOD mapper.
    // Slice geometry and scalar state must come from the full-resolution input.
    if (auto* lod = vtkPVLODActor::SafeDownCast(actor)) {
        if (auto* full = lod->GetFullResolutionMapper()) return full;
    }
    return actor->GetMapper();
}

struct SliceSource {
    vtkActor* actor;
    // Whole native groups inherit renderer state when no per-view override
    // exists. Explicitly hidden representations always exclude their scope.
    std::unordered_set<vtkDataObject*> blocks;
    std::unordered_set<vtkDataObject*> excludedBlocks;
    bool whole = false;
    bool excluded = false;
};

std::vector<SliceSource> sliceSources(vtkGLView* view,
                                      const QStringList& entityViewIds = {}) {
    std::vector<SliceSource> result;
    auto* vis = view->getVisualizer3D();
    auto* renderer = vis ? vis->getCurrentRenderer() : nullptr;
    if (!renderer) return result;
    std::unordered_map<vtkActor*, size_t> indices;
    auto add = [&](const Visualization::VtkVis::RepresentationActor& source,
                   bool visible) {
        auto* actor = source.actor;
        if (!actor || !actor->GetVisibility() || !sliceSourceMapper(actor) ||
            !renderer->HasViewProp(actor))
            return;
        auto entry = indices.emplace(actor, result.size());
        if (entry.second) result.push_back({actor, {}, {}, false, false});
        auto& resolved = result[entry.first->second];
        if (source.block) {
            if (visible)
                resolved.blocks.insert(source.block);
            else
                resolved.excludedBlocks.insert(source.block);
        } else if (visible) {
            resolved.whole = true;
        } else {
            resolved.excluded = true;
        }
    };
    // Existing source registration and native aggregation are rendering
    // owners: unedited entities need not have representation records at all.
    if (entityViewIds.isEmpty()) {
        for (const auto& source : vis->sourceRepresentationActors())
            add(source, true);
    } else {
        for (const auto& id : entityViewIds)
            for (const auto& source :
                 vis->representationActors(id.toStdString()))
                add(source, true);
    }
    for (auto* rep :
         ecvRepresentationManager::instance().getRepresentationsForView(view)) {
        if (!rep->getEntity() || (!entityViewIds.isEmpty() && rep->isVisible()))
            continue;
        for (const auto& source : vis->representationActors(
                     rep->getEntity()->getViewId().toStdString()))
            add(source, rep->isVisible());
    }
    result.erase(
            std::remove_if(result.begin(), result.end(),
                           [](const SliceSource& s) { return s.excluded; }),
            result.end());
    return result;
}

vtkCompositeDataDisplayAttributes* sliceBlockAttributes(vtkMapper* mapper) {
#if VTK_VERSION_NUMBER < VTK_VERSION_CHECK(9, 5, 0)
    if (auto* composite = vtkCompositePolyDataMapper2::SafeDownCast(mapper))
        return composite->GetCompositeDataDisplayAttributes();
#endif
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 3, 0)
    if (auto* composite = vtkCompositePolyDataMapper::SafeDownCast(mapper))
        return composite->GetCompositeDataDisplayAttributes();
#endif
    return nullptr;
}

// Scalar state is copied by value down the tree. Geometry, display attributes
// and LUTs stay borrowed/read-only; only final cut mappers own mutable copies.
struct SliceBlockState {
    bool visible = true;
    bool colorOverride = false;
    double color[3] = {1, 1, 1};
    double opacity;
    int scalarVisibility, scalarMode, colorMode;
    int arrayAccessMode, arrayId, arrayComponent;
    vtkIdType fieldDataTupleId;
    std::string arrayName;
    double scalarRange[2];
    int useLookupTableScalarRange, interpolateScalarsBeforeMapping;
    vtkScalarsToColors* lookupTable;

    explicit SliceBlockState(vtkActor* actor) {
        auto* mapper = sliceSourceMapper(actor);
        opacity = actor->GetProperty()->GetOpacity();
        scalarVisibility = mapper->GetScalarVisibility();
        scalarMode = mapper->GetScalarMode();
        colorMode = mapper->GetColorMode();
        arrayAccessMode = mapper->GetArrayAccessMode();
        arrayId = mapper->GetArrayId();
        arrayComponent = mapper->GetArrayComponent();
        fieldDataTupleId = mapper->GetFieldDataTupleId();
        if (mapper->GetArrayName()) arrayName = mapper->GetArrayName();
        mapper->GetScalarRange(scalarRange);
        useLookupTableScalarRange = mapper->GetUseLookupTableScalarRange();
        interpolateScalarsBeforeMapping =
                mapper->GetInterpolateScalarsBeforeMapping();
        lookupTable = mapper->GetLookupTable();
    }

    void inherit(vtkCompositeDataDisplayAttributes* attrs,
                 vtkDataObject* object,
                 bool extendedScalars) {
        if (!attrs) return;
        // Nearest explicit override wins, like the composite renderer's
        // attribute stack (a child can explicitly re-enable a hidden branch).
        if (attrs->HasBlockVisibility(object))
            visible = attrs->GetBlockVisibility(object);
        if (attrs->HasBlockOpacity(object))
            opacity = attrs->GetBlockOpacity(object);
        if (attrs->HasBlockColor(object)) {
            attrs->GetBlockColor(object, color);
            colorOverride = true;
        }
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 3, 0)
        // Only the newer composite mapper consumes per-block scalar state;
        // Mapper2 uses the representation's scalar state and block colors.
        if (extendedScalars) {
            if (attrs->HasBlockScalarVisibility(object))
                scalarVisibility = attrs->GetBlockScalarVisibility(object);
            if (attrs->HasBlockScalarMode(object))
                scalarMode = attrs->GetBlockScalarMode(object);
            if (attrs->HasBlockColorMode(object))
                colorMode = attrs->GetBlockColorMode(object);
            if (attrs->HasBlockArrayAccessMode(object))
                arrayAccessMode = attrs->GetBlockArrayAccessMode(object);
            if (attrs->HasBlockArrayId(object))
                arrayId = attrs->GetBlockArrayId(object);
            if (attrs->HasBlockArrayName(object))
                arrayName = attrs->GetBlockArrayName(object);
            if (attrs->HasBlockArrayComponent(object))
                arrayComponent = attrs->GetBlockArrayComponent(object);
            if (attrs->HasBlockFieldDataTupleId(object))
                fieldDataTupleId = attrs->GetBlockFieldDataTupleId(object);
            if (attrs->HasBlockScalarRange(object)) {
                auto range = attrs->GetBlockScalarRange(object);
                scalarRange[0] = range[0];
                scalarRange[1] = range[1];
            }
            if (attrs->HasBlockLookupTable(object))
                lookupTable = attrs->GetBlockLookupTable(object);
            if (attrs->HasBlockUseLookupTableScalarRange(object))
                useLookupTableScalarRange =
                        attrs->GetBlockUseLookupTableScalarRange(object);
            if (attrs->HasBlockInterpolateScalarsBeforeMapping(object))
                interpolateScalarsBeforeMapping =
                        attrs->GetBlockInterpolateScalarsBeforeMapping(object);
        }
#else
        (void)extendedScalars;
#endif
    }

    void apply(vtkMapper* mapper,
               vtkProperty* property,
               bool extendedScalars) const {
        if (colorOverride) {
            property->SetAmbientColor(color);
            property->SetDiffuseColor(color);
            property->SetSpecularColor(color);
        }
        property->SetOpacity(opacity);
        mapper->SetScalarVisibility(
                colorOverride && !extendedScalars ? false : scalarVisibility);
        mapper->SetScalarMode(scalarMode);
        mapper->SetColorMode(colorMode);
        mapper->SetArrayAccessMode(arrayAccessMode);
        mapper->SetArrayId(arrayId);
        mapper->SetArrayName(arrayName.c_str());
        mapper->SetArrayComponent(arrayComponent);
        mapper->SetFieldDataTupleId(fieldDataTupleId);
        mapper->SetScalarRange(scalarRange);
        mapper->SetUseLookupTableScalarRange(useLookupTableScalarRange);
        mapper->SetInterpolateScalarsBeforeMapping(
                interpolateScalarsBeforeMapping);
        // Rendering may set a LUT's range. Never write into a shared source or
        // another view's LUT, especially with different block scalar ranges.
        if (lookupTable) {
            vtkSmartPointer<vtkScalarsToColors> table;
            table.TakeReference(lookupTable->NewInstance());
            table->DeepCopy(lookupTable);
            mapper->SetLookupTable(table);
        }
    }
};

void visitSliceData(
        vtkDataObject* object,
        vtkCompositeDataDisplayAttributes* attrs,
        SliceBlockState state,
        bool extendedScalars,
        const SliceSource& source,
        bool selected,
        const std::function<void(vtkDataSet*, const SliceBlockState&)>& visit) {
    if (!object || source.excludedBlocks.count(object)) return;
    state.inherit(attrs, object, extendedScalars);
    selected = selected || source.blocks.count(object) != 0;
    if (auto* composite = vtkCompositeDataSet::SafeDownCast(object)) {
        vtkSmartPointer<vtkCompositeDataIterator> it;
        it.TakeReference(composite->NewIterator());
        auto* tree = vtkDataObjectTreeIterator::SafeDownCast(it);
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 6, 0)
        // AMR now derives from the tree iterator but requires its default
        // leaf-only, recursive traversal. Ordinary trees are visited levelwise.
        if (vtkUniformGridAMRIterator::SafeDownCast(it)) tree = nullptr;
#endif
        if (tree) {
            tree->VisitOnlyLeavesOff();
            tree->TraverseSubTreeOff();
        }
        for (it->InitTraversal(); !it->IsDoneWithTraversal();
             it->GoToNextItem())
            visitSliceData(it->GetCurrentDataObject(), attrs, state,
                           extendedScalars, source, selected, visit);
    } else if (auto* data = vtkDataSet::SafeDownCast(object)) {
        if (selected && state.visible && data->GetNumberOfCells() > 0)
            visit(data, state);
    }
    // vtkTable, vtkGraph and other non-dataset leaves have no cutter geometry.
}

}  // namespace

std::vector<vtkSmartPointer<vtkActor>>
vtkGLView::createVisibleRepresentationActors(const QStringList& entityViewIds,
                                             bool includeSlices) {
    std::vector<vtkSmartPointer<vtkActor>> result;
    auto* vis = dynamic_cast<Visualization::VtkVis*>(m_visualizer3D.get());
    if (!vis) return result;
    for (const auto& source : sliceSources(this, entityViewIds)) {
        auto* sourceActor = source.actor;
        auto* sourceMapper = sliceSourceMapper(sourceActor);
        sourceMapper->Update();
        auto* input = sourceMapper->GetInputDataObject(0, 0);
        if (!input) continue;
        std::unordered_map<vtkDataObject*, unsigned int> flatIndices;
        if (auto* composite = vtkCompositeDataSet::SafeDownCast(input)) {
            vtkSmartPointer<vtkCompositeDataIterator> it;
            it.TakeReference(composite->NewIterator());
            for (it->InitTraversal(); !it->IsDoneWithTraversal();
                 it->GoToNextItem())
                flatIndices[it->GetCurrentDataObject()] =
                        it->GetCurrentFlatIndex();
        }
        bool extendedScalars = false;
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 3, 0)
        extendedScalars = vtkCompositePolyDataMapper::SafeDownCast(
                                  sourceMapper) != nullptr;
#endif
        vtkNew<vtkTransform> transform;
        transform->SetMatrix(sourceActor->GetMatrix());
        visitSliceData(
                input, sliceBlockAttributes(sourceMapper),
                SliceBlockState(sourceActor), extendedScalars, source,
                source.whole,
                [&](vtkDataSet* data, const SliceBlockState& state) {
                    vtkNew<vtkTransformFilter> world;
                    world->SetTransform(transform);
                    world->SetInputData(data);
                    world->Update();
                    vtkSmartPointer<vtkDataSet> owned;
                    owned.TakeReference(world->GetOutput()->NewInstance());
                    owned->DeepCopy(world->GetOutput());
                    const auto sourceId = vis->selectionSourceId(
                            sourceActor,
                            flatIndices.count(data) ? flatIndices[data] : 0);
                    if (!sourceId.empty()) {
                        vtkNew<vtkStringArray> identity;
                        identity->SetName("__acv_source_id");
                        identity->InsertNextValue(sourceId);
                        owned->GetFieldData()->AddArray(identity);
                    }
                    vtkNew<vtkDataSetMapper> mapper;
                    mapper->SetInputData(owned);
                    vtkNew<vtkPlaneCollection> planes;
                    if (auto* clips = sourceMapper->GetClippingPlanes()) {
                        for (int i = 0; i < clips->GetNumberOfItems(); ++i) {
                            vtkNew<vtkPlane> plane;
                            plane->SetOrigin(clips->GetItem(i)->GetOrigin());
                            plane->SetNormal(clips->GetItem(i)->GetNormal());
                            planes->AddItem(plane);
                        }
                    }
                    mapper->SetClippingPlanes(planes);
                    auto actor = vtkSmartPointer<vtkActor>::New();
                    actor->SetMapper(mapper);
                    // Rendered in the slice / comparative cell's window.
                    VtkUtils::deepCopyProperty(actor->GetProperty(),
                                               sourceActor->GetProperty(),
                                               /*ownTextures=*/true);
                    state.apply(mapper, actor->GetProperty(), extendedScalars);
                    actor->SetPickable(sourceActor->GetPickable());
                    result.push_back(actor);
                });
    }
    if (includeSlices) {
        for (const auto& source : m_multiSliceActors) {
            if (!source || !source->GetVisibility()) continue;
            auto* original = source->GetMapper();
            if (!original) continue;
            original->Update();
            auto* input = original->GetInputDataObject(0, 0);
            if (!input) continue;
            vtkSmartPointer<vtkDataObject> owned;
            owned.TakeReference(input->NewInstance());
            owned->DeepCopy(input);
            vtkSmartPointer<vtkMapper> mapper;
            mapper.TakeReference(original->NewInstance());
            mapper->ShallowCopy(original);
            mapper->SetInputDataObject(0, owned);
            vtkNew<vtkPlaneCollection> planes;
            if (auto* clips = original->GetClippingPlanes()) {
                for (int i = 0; i < clips->GetNumberOfItems(); ++i) {
                    vtkNew<vtkPlane> plane;
                    plane->SetOrigin(clips->GetItem(i)->GetOrigin());
                    plane->SetNormal(clips->GetItem(i)->GetNormal());
                    planes->AddItem(plane);
                }
            }
            mapper->SetClippingPlanes(planes);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->ShallowCopy(source);
            // The legacy actor texture crosses the window too.
            actor->SetTexture(VtkUtils::cloneTexture(source->GetTexture()));
            actor->SetMapper(mapper);
            vtkNew<vtkProperty> property;
            VtkUtils::deepCopyProperty(property, source->GetProperty(),
                                       /*ownTextures=*/true);
            actor->SetProperty(property);
            SliceBlockState(source).apply(mapper, property, false);
            actor->PickableOff();
            result.push_back(actor);
        }
    }
    return result;
}

void vtkGLView::removeSlicePlane() {
    for (const auto& mapper : m_slicePlaneMappers) {
        if (mapper && mapper->GetClippingPlanes() && m_slicePlane &&
            mapper->GetClippingPlanes()->IsItemPresent(m_slicePlane))
            mapper->RemoveClippingPlane(m_slicePlane);
    }
    m_slicePlaneMappers.clear();
}

void vtkGLView::updateSlicePlane() {
    if (!m_sliceMode || !m_slicePlaneWidget || !m_slicePlane || !m_visualizer3D)
        return;
    auto* rep = vtkImplicitPlaneRepresentation::SafeDownCast(
            m_slicePlaneWidget->GetRepresentation());
    if (!rep) return;
    rep->GetPlane(m_slicePlane);
    std::unordered_set<vtkMapper*> current;
    auto attach = [&](vtkMapper* mapper) -> vtkSmartPointer<vtkMapper> {
        if (!mapper) return nullptr;
        vtkSmartPointer<vtkMapper> local = mapper;
        if (!mapper->GetClippingPlanes() ||
            !mapper->GetClippingPlanes()->IsItemPresent(m_slicePlane)) {
            // Actors are per-view; input pipelines and even mappers can be
            // shared. Detach the mapper/plane collection before our mutation.
            local.TakeReference(mapper->NewInstance());
            local->ShallowCopy(mapper);
            local->SetInputConnection(mapper->GetInputConnection(0, 0));
#if VTK_VERSION_NUMBER < VTK_VERSION_CHECK(9, 5, 0)
            // Mapper2 does not copy these in ShallowCopy. Its replacement does.
            if (auto* composite =
                        vtkCompositePolyDataMapper2::SafeDownCast(local)) {
                auto* original =
                        vtkCompositePolyDataMapper2::SafeDownCast(mapper);
                composite->SetCompositeDataDisplayAttributes(
                        original->GetCompositeDataDisplayAttributes());
                composite->SetColorMissingArraysWithNanColor(
                        original->GetColorMissingArraysWithNanColor());
            }
#endif
            vtkNew<vtkPlaneCollection> planes;
            if (auto* existing = mapper->GetClippingPlanes()) {
                for (int i = 0; i < existing->GetNumberOfItems(); ++i)
                    planes->AddItem(existing->GetItem(i));
            }
            planes->AddItem(m_slicePlane);
            local->SetClippingPlanes(planes);
        }
        current.insert(local);
        return local;
    };
    for (const auto& source : sliceSources(this)) {
        if (auto* lod = vtkPVLODActor::SafeDownCast(source.actor)) {
            lod->SetMapper(attach(lod->GetFullResolutionMapper()));
            lod->SetLODMapper(attach(lod->GetLODMapper()));
        } else {
            source.actor->SetMapper(attach(source.actor->GetMapper()));
        }
    }
    // Removed/hidden/rebuilt representations must not retain our plane, even
    // if their old mapper is still held by an external observer.
    for (const auto& mapper : m_slicePlaneMappers) {
        if (mapper && !current.count(mapper) && mapper->GetClippingPlanes() &&
            mapper->GetClippingPlanes()->IsItemPresent(m_slicePlane))
            mapper->RemoveClippingPlane(m_slicePlane);
    }
    m_slicePlaneMappers.clear();
    for (auto* mapper : current) m_slicePlaneMappers.emplace_back(mapper);
}

void vtkGLView::enableSliceMode(bool enable) {
    if (m_sliceMode == enable) return;
    m_sliceMode = enable;

    if (!m_visualizer3D) return;
    auto* renderer = m_visualizer3D->getCurrentRenderer();
    if (!renderer) return;

    if (enable) {
        m_slicePlane = vtkSmartPointer<vtkPlane>::New();
        m_slicePlaneWidget = vtkSmartPointer<vtkImplicitPlaneWidget2>::New();
        vtkNew<vtkImplicitPlaneRepresentation> rep;
        rep->SetPlaceFactor(1.25);
        rep->SetOutlineTranslation(false);
        rep->SetDrawOutline(m_sliceOutlineVisible);

        double bounds[6] = {-1, 1, -1, 1, -1, 1};
        renderer->ComputeVisiblePropBounds(bounds);
        if (bounds[0] > bounds[1]) {
            bounds[0] = -1;
            bounds[1] = 1;
            bounds[2] = -1;
            bounds[3] = 1;
            bounds[4] = -1;
            bounds[5] = 1;
        }
        rep->PlaceWidget(bounds);
        rep->SetNormal(0, 0, 1);

        double origin[3] = {(bounds[0] + bounds[1]) / 2.0,
                            (bounds[2] + bounds[3]) / 2.0,
                            (bounds[4] + bounds[5]) / 2.0};
        rep->SetOrigin(origin);

        m_slicePlaneWidget->SetInteractor(
                m_visualizer3D->getRenderWindow()->GetInteractor());
        m_slicePlaneWidget->SetRepresentation(rep);

        vtkNew<vtkCallbackCommand> callback;
        callback->SetCallback([](vtkObject*, unsigned long, void* data, void*) {
            auto* view = static_cast<vtkGLView*>(data);
            view->renderScene();
        });
        callback->SetClientData(this);
        m_slicePlaneWidget->AddObserver(vtkCommand::InteractionEvent, callback);
        m_slicePlaneWidget->On();

        m_sliceCubeAxes = vtkSmartPointer<vtkGridAxesActor3D>::New();
        m_sliceCubeAxes->SetGridBounds(bounds);
        m_sliceCubeAxes->SetFaceMask(0xff);
        m_sliceCubeAxes->SetLabelMask(0xff);
        m_sliceCubeAxes->SetGenerateGrid(true);
        m_sliceCubeAxes->SetGenerateEdges(true);
        m_sliceCubeAxes->SetGenerateTicks(true);
        m_sliceCubeAxes->SetForceOpaque(true);
        if (auto* tp0 = m_sliceCubeAxes->GetTitleTextProperty(0)) {
            tp0->SetColor(1.0, 0.0, 0.0);
        }
        if (auto* lp0 = m_sliceCubeAxes->GetLabelTextProperty(0)) {
            lp0->SetColor(0.8, 0.8, 0.8);
        }
        if (auto* tp1 = m_sliceCubeAxes->GetTitleTextProperty(1)) {
            tp1->SetColor(0.0, 1.0, 0.0);
        }
        if (auto* lp1 = m_sliceCubeAxes->GetLabelTextProperty(1)) {
            lp1->SetColor(0.8, 0.8, 0.8);
        }
        if (auto* tp2 = m_sliceCubeAxes->GetTitleTextProperty(2)) {
            tp2->SetColor(0.0, 0.0, 1.0);
        }
        if (auto* lp2 = m_sliceCubeAxes->GetLabelTextProperty(2)) {
            lp2->SetColor(0.8, 0.8, 0.8);
        }
        m_sliceCubeAxes->SetXTitle("X");
        m_sliceCubeAxes->SetYTitle("Y");
        m_sliceCubeAxes->SetZTitle("Z");
        renderer->AddViewProp(m_sliceCubeAxes);
    } else {
        if (m_slicePlaneWidget) {
            m_slicePlaneWidget->Off();
            m_slicePlaneWidget = nullptr;
        }
        if (m_sliceCubeAxes) {
            renderer->RemoveViewProp(m_sliceCubeAxes);
            m_sliceCubeAxes = nullptr;
        }
        removeSlicePlane();
        m_slicePlane = nullptr;
    }
    updateScene();
}

void vtkGLView::setMultiSlicePositions(int axis,
                                       const std::vector<double>& positions) {
    if (axis < 0 || axis > 2) return;
    m_multiSlicePos[axis] = positions;
    updateScene();
}

void vtkGLView::updateMultiSlices() {
    if (!m_visualizer3D) return;
    auto* renderer = m_visualizer3D->getCurrentRenderer();
    if (!renderer) return;

    for (auto& a : m_multiSliceActors) {
        if (a) renderer->RemoveActor(a);
    }
    m_multiSliceActors.clear();
    if (m_sliceOutlineActor) renderer->RemoveActor(m_sliceOutlineActor);
    m_sliceOutlineActor = nullptr;
    if (m_multiSlicePos[0].empty() && m_multiSlicePos[1].empty() &&
        m_multiSlicePos[2].empty())
        return;

    const auto sources = sliceSources(this);
    vtkBoundingBox bounds;
    for (const auto& source : sources)
        bounds.AddBounds(source.actor->GetBounds());
    // Ordinary Slice already owns its outline through the plane widget.
    if (bounds.IsValid() && !m_slicePlaneWidget) {
        vtkNew<vtkOutlineSource> outline;
        double worldBounds[6];
        bounds.GetBounds(worldBounds);
        outline->SetBounds(worldBounds);
        vtkNew<vtkPolyDataMapper> outlineMapper;
        outlineMapper->SetInputConnection(outline->GetOutputPort());
        m_sliceOutlineActor = vtkSmartPointer<vtkActor>::New();
        m_sliceOutlineActor->SetMapper(outlineMapper);
        m_sliceOutlineActor->SetVisibility(m_sliceOutlineVisible);
        m_sliceOutlineActor->PickableOff();
        renderer->AddActor(m_sliceOutlineActor);
    }
    double normal[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    for (const auto& source : sources) {
        auto* sourceActor = source.actor;
        auto* sourceMapper = sliceSourceMapper(sourceActor);
        sourceMapper->Update();
        auto* input = sourceMapper->GetInputDataObject(0, 0);
        if (!input) continue;
        bool extendedScalars = false;
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 3, 0)
        extendedScalars = vtkCompositePolyDataMapper::SafeDownCast(
                                  sourceMapper) != nullptr;
#endif
        vtkNew<vtkTransform> transform;
        transform->SetMatrix(sourceActor->GetMatrix());
        // Native registry block transforms are already baked into the current
        // leaf geometry. Apply the group/actor matrix exactly once after that.
        visitSliceData(
                input, sliceBlockAttributes(sourceMapper),
                SliceBlockState(sourceActor), extendedScalars, source,
                source.whole,
                [&](vtkDataSet* data, const SliceBlockState& state) {
                    vtkNew<vtkTransformFilter> worldData;
                    worldData->SetTransform(transform);
                    worldData->SetInputData(data);
                    for (int ax = 0; ax < 3; ++ax) {
                        for (double pos : m_multiSlicePos[ax]) {
                            vtkNew<vtkPlane> plane;
                            plane->SetNormal(normal[ax]);
                            double origin[3] = {0, 0, 0};
                            origin[ax] = pos;
                            plane->SetOrigin(origin);
                            vtkNew<vtkCutter> cutter;
                            cutter->SetCutFunction(plane);
                            cutter->SetInputConnection(
                                    worldData->GetOutputPort());
                            cutter->Update();
                            vtkNew<vtkPolyDataMapper> mapper;
                            mapper->SetInputConnection(cutter->GetOutputPort());
                            // Cut geometry is world-space, like VTK clipping
                            // planes. Borrow the planes, not their collection.
                            vtkNew<vtkPlaneCollection> planes;
                            if (auto* existing =
                                        sourceMapper->GetClippingPlanes()) {
                                for (int i = 0;
                                     i < existing->GetNumberOfItems(); ++i)
                                    planes->AddItem(existing->GetItem(i));
                            }
                            mapper->SetClippingPlanes(planes);
                            auto sliceActor = vtkSmartPointer<vtkActor>::New();
                            sliceActor->SetMapper(mapper);
                            VtkUtils::deepCopyProperty(
                                    sliceActor->GetProperty(),
                                    sourceActor->GetProperty());
                            state.apply(mapper, sliceActor->GetProperty(),
                                        extendedScalars);
                            // Derived cut point/cell ids are not source ids.
                            // Keep overlays out of entity/selection picking.
                            sliceActor->PickableOff();
                            renderer->AddActor(sliceActor);
                            m_multiSliceActors.push_back(sliceActor);
                        }
                    }
                });
    }
}

const std::vector<double>& vtkGLView::getMultiSlicePositions(int axis) const {
    static const std::vector<double> empty;
    if (axis < 0 || axis > 2) return empty;
    return m_multiSlicePos[axis];
}

void vtkGLView::clearMultiSlicePositions() {
    if (!m_visualizer3D) return;
    auto* renderer = m_visualizer3D->getCurrentRenderer();
    for (auto& a : m_multiSliceActors) {
        if (a && renderer) renderer->RemoveActor(a);
    }
    m_multiSliceActors.clear();
    if (m_sliceOutlineActor && renderer)
        renderer->RemoveActor(m_sliceOutlineActor);
    m_sliceOutlineActor = nullptr;
    for (auto& v : m_multiSlicePos) v.clear();
    if (renderer && renderer->GetRenderWindow())
        renderer->GetRenderWindow()->Render();
}

void vtkGLView::setOutlineVisible(bool visible) {
    m_sliceOutlineVisible = visible;
    if (m_slicePlaneWidget) {
        if (auto* rep = vtkImplicitPlaneRepresentation::SafeDownCast(
                    m_slicePlaneWidget->GetRepresentation()))
            rep->SetDrawOutline(visible);
    }
    if (m_sliceOutlineActor) m_sliceOutlineActor->SetVisibility(visible);
    if (m_visualizer3D && m_visualizer3D->getRenderWindow())
        m_visualizer3D->getRenderWindow()->Render();
}

void vtkGLView::setOrthoSliceCamera(OrthoAxis axis) {
    if (!m_visualizer3D) return;
    auto* camera =
            m_visualizer3D->getCurrentRenderer()
                    ? m_visualizer3D->getCurrentRenderer()->GetActiveCamera()
                    : nullptr;
    if (!camera) return;

    setPerspectiveState(false, true);

    double bounds[6] = {-1, 1, -1, 1, -1, 1};
    m_visualizer3D->getCurrentRenderer()->ComputeVisiblePropBounds(bounds);
    double cx = (bounds[0] + bounds[1]) / 2.0;
    double cy = (bounds[2] + bounds[3]) / 2.0;
    double cz = (bounds[4] + bounds[5]) / 2.0;
    double dx = bounds[1] - bounds[0];
    double dy = bounds[3] - bounds[2];
    double dz = bounds[5] - bounds[4];
    double maxDim = std::max({dx, dy, dz});
    if (maxDim < 1e-6) maxDim = 2.0;

    camera->SetFocalPoint(cx, cy, cz);
    switch (axis) {
        case AXIS_XY:
            camera->SetPosition(cx, cy, cz + maxDim * 2);
            camera->SetViewUp(0, 1, 0);
            break;
        case AXIS_XZ:
            camera->SetPosition(cx, cy + maxDim * 2, cz);
            camera->SetViewUp(0, 0, 1);
            break;
        case AXIS_YZ:
            camera->SetPosition(cx + maxDim * 2, cy, cz);
            camera->SetViewUp(0, 0, 1);
            break;
    }
    camera->SetParallelScale(maxDim * 0.6);
    m_visualizer3D->getCurrentRenderer()->ResetCameraClippingRange();
    updateScene();
}

void vtkGLView::setPerspectiveState(bool state,
                                    bool objectCenteredView,
                                    bool persistDefault) {
    const bool ctxChanged =
            (m_ctx.viewportParams.perspectiveView != state) ||
            (m_ctx.viewportParams.objectCenteredView != objectCenteredView);

    m_ctx.viewportParams.perspectiveView = state;
    m_ctx.viewportParams.objectCenteredView = objectCenteredView;

    const int wantParallel = state ? 0 : 1;
    bool vtkOutOfSync = false;
    if (m_visualizer3D) {
        auto* vis = dynamic_cast<Visualization::VtkVis*>(m_visualizer3D.get());
        if (vis) {
            if (vtkCamera* cam = vis->getVtkCamera()) {
                vtkOutOfSync = (cam->GetParallelProjection() != wantParallel);
            }
        }
    }

    // m_ctx may already match (ecvViewportParameters defaults to orthographic)
    // while the VTK camera still uses its factory default (perspective).
    // Must sync VTK even when ctx appears unchanged.
    if (!ctxChanged && !vtkOutOfSync) return;

    // Apply projection change to VTK camera without triggering full scene
    // rebuilds that can cause recursive render loops or freezes.
    if (m_visualizer3D) {
        auto* vis = dynamic_cast<Visualization::VtkVis*>(m_visualizer3D.get());
        if (vis) {
            vtkCamera* cam = vis->getVtkCamera();
            if (cam) {
                const int wasParallel = cam->GetParallelProjection();
                if (wasParallel != wantParallel) {
                    if (wantParallel && !wasParallel) {
                        // Perspective → Orthographic: preserve apparent size
                        const double dist = cam->GetDistance();
                        const double fovRad = vtkMath::RadiansFromDegrees(
                                                      cam->GetViewAngle()) *
                                              0.5;
                        if (dist > 1.0e-6 && fovRad > 1.0e-6) {
                            cam->SetParallelScale(dist * std::tan(fovRad));
                        }
                    }
                    cam->SetParallelProjection(wantParallel);
                    cam->Modified();
                }
                if (auto* ren = vis->getCurrentRenderer()) {
                    ren->ResetCameraClippingRange();
                }
                vis->UpdateScreen();
            }
        }
    }

    if (m_vtkWidget) {
        m_vtkWidget->setScaleBarVisible(!m_ctx.viewportParams.perspectiveView);
    }

    updateScene();
    if (m_vtkWidget && m_vtkWidget->GetRenderWindow()) {
        m_vtkWidget->GetRenderWindow()->Render();
    }

    if (ctxChanged && persistDefault) {
        // Global default for newly created views (CloudCompare ccGLWindow
        // group)
        QSettings settings;
        settings.beginGroup("ACVWindow");
        settings.setValue("perspectiveView",
                          m_ctx.viewportParams.perspectiveView);
        settings.setValue("objectCenteredView",
                          m_ctx.viewportParams.objectCenteredView);
        settings.endGroup();
    }

    emit perspectiveStateChanged();
}

bool vtkGLView::perspectiveView() const {
    return m_ctx.viewportParams.perspectiveView;
}

bool vtkGLView::objectCenteredView() const {
    return m_ctx.viewportParams.objectCenteredView;
}

void vtkGLView::setSceneDB(ccHObject* root) {
    m_globalDBRoot = root;
    auto& vm = ecvViewManager::instance();
    if (!vm.globalDBRoot() && root) {
        vm.setGlobalDBRoot(root);
    }
}

ccHObject* vtkGLView::getSceneDB() { return m_globalDBRoot; }

ccHObject* vtkGLView::getOwnDB() { return m_winDBRoot; }

void vtkGLView::addToOwnDB(ccHObject* obj, bool noDependency) {
    if (!obj || !m_winDBRoot) return;
    if (noDependency) {
        m_winDBRoot->addChild(obj, ccHObject::DP_NONE);
    } else {
        m_winDBRoot->addChild(obj);
    }
    // WARNING: Do NOT call obj->setDisplay(this) here!
    //
    // Unlike CloudCompare's ccGLWindowInterface::addToOwnDB which calls
    // setDisplay(this), we must NOT rebind the entity's display in
    // ACloudViewer.
    //
    // Reason: in comparative / split-view scenarios an entity from the global
    // DB can be temporarily added to a secondary view's ownDB for overlay
    // rendering (e.g. comparative showing).  If we called setDisplay(this),
    // the entity's global display binding would be overwritten to point at the
    // secondary view.  When that secondary view is closed, the entity would
    // lose its valid display reference, causing it to disappear from the
    // primary view's normal draw pass (which checks isDisplayedIn()).
    //
    // The ownDB draw path already sets skipDisplayCheck = true in the draw
    // context, so entities render in this view regardless of their display
    // binding.  Plugins that need an explicit binding (e.g. qBroom's embedded
    // view) should call obj->setDisplay(m_glView) themselves before or after
    // addToOwnDB — that is the caller's responsibility, not ours.
    obj->setRedrawFlagRecursive(true);
    obj->setForceRedrawRecursive(true);
    ecvViewManager::instance().invalidateLabelCache();
}

void vtkGLView::removeFromOwnDB(ccHObject* obj) {
    if (m_winDBRoot) {
        m_winDBRoot->removeChild(obj);
        ecvViewManager::instance().invalidateLabelCache();
    }
}

QWidget* vtkGLView::asWidget() { return m_vtkWidget; }

const QWidget* vtkGLView::asWidget() const { return m_vtkWidget; }

bool vtkGLView::hasOverriddenDisplayParameters() const {
    return m_overriddenDisplayParametersEnabled;
}

void vtkGLView::aboutToBeRemoved(ccDrawableObject* obj) { Q_UNUSED(obj); }

QVTKWidgetCustom* vtkGLView::getVtkWidget() const { return m_vtkWidget.data(); }

Visualization::VtkVis* vtkGLView::getVisualizer3D() const {
    return m_visualizer3D.get();
}

QJsonObject vtkGLView::saveLayoutCameraState() const {
    if (!m_visualizer3D) return {};
    QJsonObject obj = m_visualizer3D->saveCameraToJson(0);
    obj[QStringLiteral("objectCenteredView")] =
            m_ctx.viewportParams.objectCenteredView;
    return obj;
}

void vtkGLView::loadLayoutCameraState(const QJsonObject& cameraJson) {
    if (!m_visualizer3D || cameraJson.isEmpty()) return;
    m_visualizer3D->loadCameraFromJson(cameraJson, 0);

    bool objectCenteredView = m_ctx.viewportParams.objectCenteredView;
    if (cameraJson.contains(QStringLiteral("objectCenteredView"))) {
        objectCenteredView =
                cameraJson[QStringLiteral("objectCenteredView")].toBool(
                        objectCenteredView);
    }

    if (auto* vis =
                dynamic_cast<Visualization::VtkVis*>(m_visualizer3D.get())) {
        if (vtkCamera* cam = vis->getVtkCamera()) {
            const bool isPerspective = (cam->GetParallelProjection() == 0);
            setPerspectiveState(isPerspective, objectCenteredView, false);
        }
    }
}

// ================================================================
// New per-view overrides (Phase 1)
// ================================================================

void vtkGLView::syncVtkCameraToContext() {
    if (!m_visualizer3D) return;
    vtkCamera* cam = m_visualizer3D->getVtkCamera();
    if (!cam) return;
    vtkRenderer* ren = m_visualizer3D->getCurrentRenderer();
    if (!ren) return;

    // Use VTK's composite projection transform matrix with normalized depth
    // range (-1, 1), which is exactly what VTK's WorldToDisplay() uses
    // internally. This guarantees our projection matches VTK's rendering.
    double aspect = ren->GetTiledAspectRatio();
    vtkMatrix4x4* compositeMat =
            cam->GetCompositeProjectionTransformMatrix(aspect, -1, 1);

    // VTK stores row-major. Eigen interprets as column-major → transpose.
    // Then transposeInPlace → back to VTK's row-major form.
    // Our Project() treats matrices as column-major (OpenGL style), accessing
    // m[col*4+row]. After the transpose dance, the Eigen data layout matches
    // what VTK would produce for column-vector math.
    Eigen::Matrix4d composite = Eigen::Matrix4d(compositeMat->GetData());
    composite.transposeInPlace();

    // Store composite as projection, identity as modelview.
    // Project() computes: Proj * MV * P. With MV=I, result = Composite * P.
    ccGLMatrixd identity;
    identity.toIdentity();
    std::memcpy(m_ctx.viewMatd.data(), identity.data(), 16 * sizeof(double));
    std::memcpy(m_ctx.projMatd.data(), composite.data(), 16 * sizeof(double));
    m_ctx.validModelviewMatrix = true;
    m_ctx.validProjectionMatrix = true;

    // Sync viewportParams.viewMat from VTK camera's view transform.
    //
    // VTK's GetViewTransformMatrix() returns the world→camera rotation
    // with camera axes as rows (right, up, backward).  CC's viewMat
    // stores the same layout in column-major order.  This must be kept
    // in sync because:
    //   - qBroom drag uses viewMat.transposed().applyRotation(u) to
    //     convert screen-space displacement to world-space
    //   - getCurrentViewDir() reads viewMat row 2 for the view direction
    //   - setView() relies on viewMat matching the actual VTK camera
    //
    // Without this sync, after any VTK-driven camera rotation the
    // viewMat is stale, causing broom drag to move in wrong directions.
    {
        vtkMatrix4x4* vm = cam->GetViewTransformMatrix();
        double* vd = m_ctx.viewportParams.viewMat.data();
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                vd[col * 4 + row] = vm->GetElement(row, col);
            }
        }
        vd[3] = vd[7] = vd[11] = 0.0;
        vd[12] = vd[13] = vd[14] = 0.0;
        vd[15] = 1.0;
    }

    // Sync camera position, up, and focal from VTK.
    {
        double pos[3], foc[3], up[3];
        cam->GetPosition(pos);
        cam->GetFocalPoint(foc);
        cam->GetViewUp(up);
        m_ctx.viewportParams.setCameraCenter(CCVector3d(pos[0], pos[1], pos[2]),
                                             false);
        m_ctx.viewportParams.up = CCVector3d(up[0], up[1], up[2]);
        m_ctx.viewportParams.focal = CCVector3d(foc[0], foc[1], foc[2]);
    }

    // Sync perspective state
    bool vtkParallel = (cam->GetParallelProjection() != 0);
    m_ctx.viewportParams.perspectiveView = !vtkParallel;
    if (vtkParallel) {
        double ps = cam->GetParallelScale();
        int h = m_vtkWidget ? ecvDisplayCoordinates::toPhysical(
                                      m_vtkWidget->height(),
                                      ecvDisplayCoordinates::dprOf(m_vtkWidget))
                            : ren->GetSize()[1];
        if (h > 0) {
            m_ctx.viewportParams.pixelSize = static_cast<float>(2.0 * ps / h);
        }
    } else {
        m_ctx.viewportParams.fov_deg = static_cast<float>(cam->GetViewAngle());
    }

    // Viewport: always use widget size * DPR for physical pixels.
    // ren->GetSize() may return logical pixels on macOS Retina,
    // causing mismatch with DPR-scaled mouse coords during picking.
    if (m_vtkWidget) {
        const double dpr = ecvDisplayCoordinates::dprOf(m_vtkWidget);
        m_ctx.glViewport = QRect(
                0, 0,
                ecvDisplayCoordinates::toPhysical(m_vtkWidget->width(), dpr),
                ecvDisplayCoordinates::toPhysical(m_vtkWidget->height(), dpr));
        m_ctx.dpr = dpr;
    } else {
        const int* sz = ren->GetSize();
        m_ctx.glViewport = QRect(0, 0, sz[0], sz[1]);
    }
}

void vtkGLView::getGLCameraParameters(ccGLCameraParameters& params) const {
    if (!m_vtkWidget) return;

    // Always re-sync from VTK camera.  The valid flags are set after our
    // own redraw(), but VTK-driven camera changes (e.g. trackball
    // rotation through the VTK interactor) update the VTK camera without
    // calling our redraw().  Without a live sync, the projection matrices
    // are stale and trianglePicking / unproject produce wrong results.
    const_cast<vtkGLView*>(this)->syncVtkCameraToContext();

    const double dpr = ecvDisplayCoordinates::dprOf(m_vtkWidget);
    params.viewport[0] = 0;
    params.viewport[1] = 0;
    params.viewport[2] =
            ecvDisplayCoordinates::toPhysical(m_vtkWidget->width(), dpr);
    params.viewport[3] =
            ecvDisplayCoordinates::toPhysical(m_vtkWidget->height(), dpr);
    params.perspective = m_ctx.viewportParams.perspectiveView;
    params.fov_deg = m_ctx.viewportParams.fov_deg;
    params.pixelSize = m_ctx.viewportParams.pixelSize;
    params.modelViewMat = m_ctx.viewMatd;
    params.projectionMat = m_ctx.projMatd;
}

void vtkGLView::getVisibleObjectsBB(ccBBox& box) const {
    if (m_globalDBRoot) {
        box = m_globalDBRoot->getDisplayBB_recursive(false, this);
    }
    if (m_winDBRoot) {
        ccBBox ownBox = m_winDBRoot->getDisplayBB_recursive(false, this);
        if (ownBox.isValid()) {
            box += ownBox;
        }
    }
}

void vtkGLView::updateConstellationCenterAndZoom(const ccBBox* box) {
    if (box && box->isValid()) {
        CCVector3d center = CCVector3d::fromArray(box->getCenter().u);
        m_ctx.viewportParams.setPivotPoint(center, true);
        if (m_visualizer3D) {
            m_visualizer3D->resetCamera(box);
            if (auto* vis = dynamic_cast<Visualization::VtkVis*>(
                        m_visualizer3D.get())) {
                vis->setCenterOfRotation(center.x, center.y, center.z);
            }
            // Sync VTK camera state back to context after resetCamera
            if (vtkCamera* cam = m_visualizer3D->getVtkCamera()) {
                double pos[3], focal[3];
                cam->GetPosition(pos);
                cam->GetFocalPoint(focal);
                m_ctx.viewportParams.setCameraCenter(
                        CCVector3d(pos[0], pos[1], pos[2]), false);
                m_ctx.viewportParams.focal =
                        CCVector3d(focal[0], focal[1], focal[2]);
            }
            if (m_vtkWidget) {
                if (auto* rw = m_vtkWidget->GetRenderWindow()) rw->Render();
                m_vtkWidget->update();
            }
        }
    } else {
        zoomGlobal();
    }
}

QRect vtkGLView::getGLViewport() const {
    if (m_ctx.glViewport.isValid()) return m_ctx.glViewport;
    if (m_vtkWidget) {
        const double dpr = ecvDisplayCoordinates::dprOf(m_vtkWidget);
        return QRect(
                0, 0,
                ecvDisplayCoordinates::toPhysical(m_vtkWidget->width(), dpr),
                ecvDisplayCoordinates::toPhysical(m_vtkWidget->height(), dpr));
    }
    return QRect();
}

int vtkGLView::glWidth() const { return getGLViewport().width(); }

int vtkGLView::glHeight() const { return getGLViewport().height(); }

int vtkGLView::getDevicePixelRatio() const {
    return m_vtkWidget ? static_cast<int>(m_vtkWidget->devicePixelRatio()) : 1;
}

void vtkGLView::setInteractionMode(INTERACTION_FLAGS flags) {
    if (m_ctx.interactionFlags != flags) {
        const bool wasSignalOnly =
                (m_ctx.interactionFlags == INTERACT_SEND_ALL_SIGNALS);
        const bool isSignalOnly = (flags == INTERACT_SEND_ALL_SIGNALS);

        m_ctx.interactionFlags = flags;

        if (m_visualizer3D) {
            auto style = m_visualizer3D->get3DInteractorStyle();
            if (style) {
                if (isSignalOnly && !wasSignalOnly) {
                    style->RemoveAllManipulators();
                } else if (!isSignalOnly && wasSignalOnly) {
                    // Restore default 3D manipulators
                    int manipulators[9];
                    manipulators[0] = 4;  // Left: Rotate
                    manipulators[3] = 1;  // Left+Shift: Pan
                    manipulators[6] = 3;  // Left+Ctrl: Roll
                    manipulators[1] = 1;  // Middle: Pan
                    manipulators[4] = 4;  // Middle+Shift: Rotate
                    manipulators[7] = 3;  // Middle+Ctrl: Roll
                    manipulators[2] = 2;  // Right: Zoom
                    manipulators[5] = 1;  // Right+Shift: Pan
                    manipulators[8] = 6;  // Right+Ctrl: Zoom to Mouse
                    m_visualizer3D->setCamera3DManipulators(manipulators);

                    // Restore locked axis if still active
                    if (m_ctx.rotationAxisLocked) {
                        auto* manips = style->GetCameraManipulators();
                        if (manips) {
                            manips->InitTraversal();
                            while (auto* obj = manips->GetNextItemAsObject()) {
                                if (auto* rot =
                                            vtkPVTrackballRotate::SafeDownCast(
                                                    obj)) {
                                    rot->SetLockedAxis(
                                            m_ctx.lockedRotationAxis.x,
                                            m_ctx.lockedRotationAxis.y,
                                            m_ctx.lockedRotationAxis.z);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (m_vtkWidget) {
            m_vtkWidget->setMouseTracking(flags & (INTERACT_CLICKABLE_ITEMS |
                                                   INTERACT_SIG_MOUSE_MOVED));
        }

        emit interactionModeChanged(flags);
    }
}

vtkGLView::INTERACTION_FLAGS vtkGLView::getInteractionMode() const {
    return m_ctx.interactionFlags;
}

void vtkGLView::setPickingMode(PICKING_MODE mode) {
    switch (mode) {
        case DEFAULT_PICKING:
            mode = ENTITY_PICKING;
            [[fallthrough]];
        case NO_PICKING:
        case ENTITY_PICKING:
            break;
        case ENTITY_RECT_PICKING:
        case FAST_PICKING:
        case POINT_PICKING:
        case TRIANGLE_PICKING:
        case POINT_OR_TRIANGLE_PICKING:
        case POINT_OR_TRIANGLE_OR_LABEL_PICKING:
        case LABEL_PICKING:
            break;
    }
    if (!m_ctx.pickingModeLocked && m_ctx.pickingMode != mode) {
        m_ctx.pickingMode = mode;
        emit pickingModeChanged(mode);
    }
}

vtkGLView::PICKING_MODE vtkGLView::getPickingMode() const {
    return m_ctx.pickingMode;
}

void vtkGLView::getContext(ccGLDrawContext& context) const {
    ecvViewManager::instance().sharedGetContext(context, m_ctx);
    context.display = const_cast<vtkGLView*>(this);
    if (m_vtkWidget) {
        context.glW = glWidth();
        context.glH = glHeight();
        context.devicePixelRatio =
                static_cast<float>(ecvDisplayCoordinates::dprOf(m_vtkWidget));
    }
}

const ecvGui::ParamStruct& vtkGLView::getDisplayParameters() const {
    if (m_overriddenDisplayParametersEnabled) {
        return m_overriddenDisplayParameters;
    }
    return ecvGui::Parameters();
}

void vtkGLView::setDisplayParameters(const ecvGui::ParamStruct& params,
                                     bool thisWindowOnly) {
    if (thisWindowOnly) {
        m_overriddenDisplayParameters = params;
        m_overriddenDisplayParametersEnabled = true;
    } else {
        m_overriddenDisplayParametersEnabled = false;
        ecvGui::Set(params);
    }
}

void vtkGLView::clearDisplayParametersOverride() {
    m_overriddenDisplayParametersEnabled = false;
}

void vtkGLView::drawClickableItems(int xStart, int& yStart) {
    Q_UNUSED(xStart);
    Q_UNUSED(yStart);
}

void vtkGLView::invalidateViewport() { m_ctx.validProjectionMatrix = false; }

void vtkGLView::deprecate3DLayer() { m_shouldBeRefreshed = true; }

void vtkGLView::displayNewMessage(const QString& message,
                                  MessagePosition pos,
                                  bool append,
                                  int displayMaxDelay_sec,
                                  MessageType type) {
    if (message.isEmpty()) {
        if (!append) {
            for (auto it = m_messagesToDisplay.begin();
                 it != m_messagesToDisplay.end();) {
                if (it->position == pos) {
                    WIDGETS_PARAMETER rmParam(WIDGETS_TYPE::WIDGET_T2D,
                                              it->message);
                    rmParam.context.display = this;
                    removeWidgets(rmParam);
                    it = m_messagesToDisplay.erase(it);
                } else {
                    ++it;
                }
            }
        } else {
            CVLog::Warning(
                    "[ecvDisplayTools::DisplayNewMessage] Appending an empty "
                    "message has no effect!");
        }
        toBeRefreshed();
        return;
    }

    if (!append) {
        if (type != CUSTOM_MESSAGE) {
            for (auto it = m_messagesToDisplay.begin();
                 it != m_messagesToDisplay.end();) {
                if (it->type == type) {
                    WIDGETS_PARAMETER rmParam(WIDGETS_TYPE::WIDGET_T2D,
                                              it->message);
                    rmParam.context.display = this;
                    removeWidgets(rmParam);
                    it = m_messagesToDisplay.erase(it);
                } else {
                    ++it;
                }
            }
        }
    } else if (pos == SCREEN_CENTER_MESSAGE) {
        CVLog::Warning(
                "[ecvDisplayTools::DisplayNewMessage] Append is not "
                "supported for center screen messages!");
    }

    ecvMessageToDisplay msg;
    msg.message = message;
    msg.messageValidity_sec = m_timer.elapsed() / 1000 + displayMaxDelay_sec;
    msg.position = pos;
    msg.type = type;
    m_messagesToDisplay.push_back(msg);
    toBeRefreshed();
}

void vtkGLView::zoomGlobal() {
    if (!m_visualizer3D) return;

    ccBBox bbox;
    getVisibleObjectsBB(bbox);

    if (bbox.isValid()) {
        m_visualizer3D->resetCamera(&bbox);
        CCVector3d center = CCVector3d::fromArray(bbox.getCenter().u);
        m_ctx.viewportParams.setPivotPoint(center, true);
        if (auto* vis = dynamic_cast<Visualization::VtkVis*>(
                    m_visualizer3D.get())) {
            vis->setCenterOfRotation(center.x, center.y, center.z);
        }
    } else {
        m_visualizer3D->resetCamera();
        CCVector3d origin(0, 0, 0);
        m_ctx.viewportParams.setPivotPoint(origin, true);
        if (auto* vis = dynamic_cast<Visualization::VtkVis*>(
                    m_visualizer3D.get())) {
            vis->setCenterOfRotation(0, 0, 0);
        }
    }

    if (m_vtkWidget) {
        if (auto* rw = m_vtkWidget->GetRenderWindow()) rw->Render();
        m_vtkWidget->update();
    }
}

// ================================================================
// Phase 7a: Per-view VTK operation overrides
//
// All delegates route through the singleton's VtkDisplayTools which
// internally calls resolveVisualizer(context.display) to target the
// correct per-view VtkVis.  When Phase 7b removes the singleton,
// these will call m_visualizer3D methods directly.
// ================================================================

void vtkGLView::draw(const ccGLDrawContext& context, const ccHObject* obj) {
    if (m_displayTools) m_displayTools->draw(context, obj);
}

void vtkGLView::drawBBox(const ccGLDrawContext& context, const ccBBox* bbox) {
    if (m_displayTools) m_displayTools->drawBBox(context, bbox);
}

void vtkGLView::drawBBoxBatch(const ccGLDrawContext& context,
                              const std::vector<ccBBox>& boxes) {
    if (m_displayTools) m_displayTools->drawBBoxBatch(context, boxes);
}

void vtkGLView::drawOrientedBBox(const ccGLDrawContext& context,
                                 const ecvOrientedBBox* obb) {
    if (m_displayTools) m_displayTools->drawOrientedBBox(context, obb);
}

void vtkGLView::updateMeshTextures(const ccGLDrawContext& context,
                                   const ccGenericMesh* mesh) {
    if (m_displayTools) m_displayTools->updateMeshTextures(context, mesh);
}

void vtkGLView::drawWidgets(const WIDGETS_PARAMETER& param) {
    if (m_displayTools) m_displayTools->drawWidgets(param);
}

void vtkGLView::removeWidgets(const WIDGETS_PARAMETER& param) {
    if (m_displayTools) m_displayTools->removeWidgets(param);
}

void vtkGLView::setCameraAggregationSuspended(bool suspended) {
    // The active view IS a vtkGLView (ecvViewManager::getActiveView): the
    // replay channel switch must land on THIS view's visualizer, or it
    // silently hits the base no-op and the suspension never happens.
    if (m_visualizer3D) {
        m_visualizer3D->setSensorAggregationSuspended(suspended);
    }
}

bool vtkGLView::hideShowEntities(const ccGLDrawContext& context) {
    if (m_displayTools) return m_displayTools->hideShowEntities(context);
    return true;
}

void vtkGLView::removeEntities(const ccGLDrawContext& context) {
    if (m_displayTools) {
        m_displayTools->removeEntities(context);
    }
}

void vtkGLView::updateApplyViewportPreviewOverlay(unsigned sensorId) {
    if (m_displayTools) {
        m_displayTools->updateApplyViewportPreviewOverlay(this, sensorId);
    }
}

void vtkGLView::removeApplyViewportPreviewOverlay(unsigned sensorId) {
    if (m_displayTools) {
        m_displayTools->removeApplyViewportPreviewOverlay(this, sensorId);
    }
}

void vtkGLView::changeEntityProperties(PROPERTY_PARAM& param) {
    if (m_visualizer3D &&
        param.property == PROPERTY_MODE::ECV_OPACITY_PROPERTY) {
        if (param.entityType == ENTITY_TYPE::ECV_POINT_CLOUD) {
            m_visualizer3D->setPointCloudOpacity(
                    param.opacity, param.viewId.toStdString(), param.viewport);
            return;
        }
        if (param.entityType == ENTITY_TYPE::ECV_MESH) {
            m_visualizer3D->setMeshOpacity(
                    param.opacity, param.viewId.toStdString(), param.viewport);
            return;
        }
        if (param.entityType == ENTITY_TYPE::ECV_SHAPE ||
            param.entityType == ENTITY_TYPE::ECV_LINES_3D) {
            m_visualizer3D->setShapeOpacity(
                    param.opacity, param.viewId.toStdString(), param.viewport);
            return;
        }
    }
    if (m_displayTools) m_displayTools->changeEntityProperties(param);
}

void vtkGLView::updateCamera() {
    if (m_vtkWidget) m_vtkWidget->update();
}

void vtkGLView::updateScene() {
    updateSlicePlane();
    updateMultiSlices();
    if (m_vtkWidget) {
        // updateScene() must call QVTKWidgetCustom::updateScene() to update
        // scale bar NOT QWidget::update() which only schedules a repaint
        m_vtkWidget->updateScene();
    }
}

void vtkGLView::renderScene() {
    updateSlicePlane();
    updateMultiSlices();
    if (m_vtkWidget) {
        if (auto* rw = m_vtkWidget->GetRenderWindow()) {
            rw->Render();
        }
    }
}

// -- Phase M1.3: Per-view picking and rendering --

QString vtkGLView::pick2DLabel(int x, int y) {
    if (m_visualizer2D) {
        return m_visualizer2D->pickItem(x, y).c_str();
    }
    return {};
}

QString vtkGLView::pick3DItem(int x, int y) {
    if (m_visualizer3D) {
        return m_visualizer3D->pickItem(x, y).c_str();
    }
    return {};
}

QString vtkGLView::pickObject(double x, double y) {
    if (m_visualizer3D) {
        double vtkY = y;
        if (m_vtkWidget) {
            int h = m_vtkWidget->height();
            double dpr = getDevicePixelRatio();
            // params.centerX/centerY arrive ALREADY in PHYSICAL pixels
            // (StartPicking converts once at the entry). vtkRenderWindow
            // pixel space is physical too, so only the y-FLIP applies
            // here — multiplying by dpr AGAIN double-scaled every pick
            // on HiDPI (x shifted half a viewport right, y half up).
            vtkY = h * dpr - 1.0 - y;
            // Coordinate probe (ACV_DIAGNOSTICS=1): exposes DPR/flip
            // mismatches between the Qt click position and the VTK pixel
            // space the selector samples. Off by default — per-pick I/O
            // stalls the interaction it measures.
            if (CVLog::diagnosticsEnabled()) {
                CVLog::Print(
                        "[pick-coord] in=(%.0f, %.0f) vtk=(%.0f, %.0f) "
                        "widget=%dx%d dpr=%.2f",
                        x, y, x, vtkY, m_vtkWidget->width(),
                        static_cast<int>(m_vtkWidget->height() * dpr), dpr);
            }
        }
        // Pixel-accurate hardware resolution directly; no propPicker gate.
        // The gate ran a tolerance-based pick whose world-space radius hit
        // the composite group actor from background pixels, so the accurate
        // pass below was either fed wrong pixels or skipped entirely.
        return m_visualizer3D->pickLeafViewId(x, vtkY).c_str();
    }
    return QStringLiteral("-1");
}

bool vtkGLView::pick3DPoint(int x,
                            int y,
                            int pickRadius,
                            ccHObject*& pickedEntity,
                            int& pickedItemIndex) {
    pickedEntity = nullptr;
    pickedItemIndex = -1;
    if (!m_visualizer3D) return false;

    // Physical-pixel click -> VTK pixel space: same y-flip as pickObject
    // (x/y already arrive physical from StartPicking; scaling again would
    // double-apply the DPR).
    double vtkY = y;
    if (m_vtkWidget) {
        const double dpr = getDevicePixelRatio();
        vtkY = m_vtkWidget->height() * dpr - 1.0 - y;
    }

    std::string viewId;
    vtkIdType pointId = -1;
    if (!m_visualizer3D->pickPointAt(x, vtkY, pickRadius, viewId, pointId)) {
        return false;
    }

    const unsigned int selectedID = QString::fromStdString(viewId).toUInt();
    ccHObject* entity = getSceneDB() ? getSceneDB()->find(selectedID) : nullptr;
    if (!entity && getOwnDB()) {
        entity = getOwnDB()->find(selectedID);
    }
    if (!entity || !entity->isKindOf(CV_TYPES::POINT_CLOUD)) return false;

    auto* cloud = ccHObjectCaster::ToGenericPointCloud(entity);
    if (!cloud || pointId < 0 ||
        pointId >= static_cast<vtkIdType>(cloud->size())) {
        return false;
    }

    pickedEntity = entity;
    pickedItemIndex = static_cast<int>(pointId);
    return true;
}

QImage vtkGLView::renderToImage(int zoomFactor,
                                bool renderOverlayItems,
                                bool silent,
                                int viewport) {
    if (m_visualizer3D) {
        return m_visualizer3D->renderToImage(zoomFactor, renderOverlayItems,
                                             silent, viewport);
    }
    if (!silent) CVLog::Error("[vtkGLView::renderToImage] No 3D visualizer");
    return {};
}

void vtkGLView::resetCamera(const ccBBox* bbox) {
    if (m_visualizer3D) {
        m_visualizer3D->resetCamera(bbox);
        if (m_vtkWidget) m_vtkWidget->update();
    }
}

void vtkGLView::resetCamera() {
    if (m_visualizer3D) {
        m_visualizer3D->resetCamera();
        if (m_vtkWidget) m_vtkWidget->update();
    }
}

void vtkGLView::toggle2Dviewer(bool state) {
    if (m_visualizer3D) {
        m_visualizer3D->setInteractionMode(
                state ? Visualization::VtkVis::INTERACTION_MODE_2D
                      : Visualization::VtkVis::INTERACTION_MODE_3D);
    }
    // ImageVis mode sync happens via setInteractionModeChangedCallback.
}

// ================================================================
// Phase 7a wave 2: Additional per-view virtual overrides
// ================================================================

CCVector3d vtkGLView::toVtkCoordinates(int x, int y, int z) {
    int logicalH = m_vtkWidget ? m_vtkWidget->height() : 0;
    CCVector3d p(x * 1.0, (logicalH - 1 - y) * 1.0, z * 1.0);
    p *= getDevicePixelRatio();
    return p;
}

bool vtkGLView::getClick3DPos(int x, int y, CCVector3d& pos) {
    return m_displayTools ? m_displayTools->getClick3DPos(x, y, pos) : false;
}

void vtkGLView::setView(CC_VIEW_ORIENTATION orientation) {
    if (m_displayTools) m_displayTools->setView(orientation);
}

CCVector3d vtkGLView::getCurrentViewDir() const {
    const double* M = m_ctx.viewportParams.viewMat.data();
    CCVector3d axis(-M[2], -M[6], -M[10]);
    axis.normalize();
    return axis;
}

void vtkGLView::setPivotPoint(const CCVector3d& P,
                              bool autoRedraw,
                              bool verbose) {
    Q_UNUSED(verbose);
    m_ctx.viewportParams.setPivotPoint(P, true);
    if (auto* vis =
                dynamic_cast<Visualization::VtkVis*>(m_visualizer3D.get())) {
        vis->setCenterOfRotation(P.x, P.y, P.z);
    }
    emit pivotPointChanged(P);
    if (autoRedraw) {
        redraw(false, false);
    }
}

void vtkGLView::setPivotVisibility(ecvGenericGLDisplay::PivotVisibility vis) {
    m_ctx.pivotVisibility = vis;
    if (m_displayTools) m_displayTools->setPivotVisibility(vis);
}

void vtkGLView::beginPickCenterOfRotation() {
    if (m_vtkWidget) {
        m_vtkWidget->beginPickCenterOfRotation();
    }
}

void vtkGLView::cancelPickCenterOfRotation() {
    if (m_vtkWidget) {
        m_vtkWidget->cancelPickCenterOfRotation();
    }
}

void vtkGLView::resetCenterOfRotation(int viewport) {
    if (!m_displayTools) return;
    m_displayTools->resetCenterOfRotation(viewport);

    auto* vis = dynamic_cast<Visualization::VtkVis*>(m_visualizer3D.get());
    if (vis) {
        double center[3] = {0, 0, 0};
        vis->getCenterOfRotation(center);
        CCVector3d pivot(center[0], center[1], center[2]);
        m_ctx.viewportParams.setPivotPoint(pivot, true);
    }
}

bool vtkGLView::isRotationAxisLocked() const {
    return m_ctx.rotationAxisLocked;
}

void vtkGLView::rotateBaseViewMat(const ccGLMatrixd& rotMat) {
    m_ctx.viewportParams.viewMat = rotMat * m_ctx.viewportParams.viewMat;

    const double* d = m_ctx.viewportParams.viewMat.data();
    CCVector3d upDir(d[1], d[5], d[9]);
    upDir.normalize();
    CCVector3d viewDir(d[2], d[6], d[10]);
    viewDir.normalize();

    if (m_ctx.bubbleViewModeEnabled) {
        // CloudCompare ccGLWindowInterface::rotateBaseViewMat — only viewMat
        // changes; the camera stays at the sensor / pivot.
        const CCVector3d sensorCenter = m_ctx.viewportParams.getPivotPoint();
        const double vtkLookDist = 1.0;
        const CCVector3d focal = sensorCenter + viewDir * vtkLookDist;

        m_ctx.viewportParams.setCameraCenter(sensorCenter, true);
        m_ctx.viewportParams.up = upDir;
        m_ctx.viewportParams.focal = focal;

        if (m_visualizer3D) {
            m_visualizer3D->setCameraPosition(
                    sensorCenter.x, sensorCenter.y, sensorCenter.z, focal.x,
                    focal.y, focal.z, upDir.x, upDir.y, upDir.z, 0);
            if (vtkCamera* cam = m_visualizer3D->getVtkCamera()) {
                cam->SetViewAngle(static_cast<double>(m_ctx.bubbleViewFov_deg));
            }
        }
    } else {
        CCVector3d backward = viewDir;
        CCVector3d pivot = m_ctx.viewportParams.getPivotPoint();
        double distance = 1.0;
        if (m_visualizer3D) {
            if (auto* ren = m_visualizer3D->getCurrentRenderer()) {
                if (auto* cam = ren->GetActiveCamera()) {
                    double* pos = cam->GetPosition();
                    double* foc = cam->GetFocalPoint();
                    distance = std::sqrt((pos[0] - foc[0]) * (pos[0] - foc[0]) +
                                         (pos[1] - foc[1]) * (pos[1] - foc[1]) +
                                         (pos[2] - foc[2]) * (pos[2] - foc[2]));
                    if (distance < 1.0e-6) distance = 1.0;
                    pivot = CCVector3d(foc[0], foc[1], foc[2]);
                }
            }
        }

        CCVector3d camPos = pivot + backward * distance;

        m_ctx.viewportParams.setCameraCenter(camPos);
        m_ctx.viewportParams.up = upDir;
        m_ctx.viewportParams.focal = pivot;
        m_ctx.viewportParams.setPivotPoint(pivot, true);

        if (m_visualizer3D) {
            m_visualizer3D->setCameraPosition(camPos.x, camPos.y, camPos.z,
                                              pivot.x, pivot.y, pivot.z,
                                              upDir.x, upDir.y, upDir.z, 0);
        }
    }

    if (auto* rw = m_vtkWidget ? m_vtkWidget->renderWindow() : nullptr) {
        rw->Render();
    }

    emit baseViewMatChanged(m_ctx.viewportParams.viewMat);
    emit cameraParamChanged();
}

void vtkGLView::lockRotationAxis(bool state, const CCVector3d& axis) {
    m_ctx.rotationAxisLocked = state;
    if (state) {
        m_ctx.lockedRotationAxis = axis;
        const double norm = m_ctx.lockedRotationAxis.norm();
        if (norm <= 1.0e-12 || !std::isfinite(norm)) {
            m_ctx.rotationAxisLocked = false;
            m_ctx.lockedRotationAxis = CCVector3d(0.0, 0.0, 1.0);
            return;
        }
        m_ctx.lockedRotationAxis /= norm;
    }

    if (m_visualizer3D) {
        auto style = m_visualizer3D->get3DInteractorStyle();
        if (style) {
            auto* manips = style->GetCameraManipulators();
            if (manips) {
                manips->InitTraversal();
                while (auto* obj = manips->GetNextItemAsObject()) {
                    if (auto* rot = vtkPVTrackballRotate::SafeDownCast(obj)) {
                        if (state) {
                            rot->SetLockedAxis(m_ctx.lockedRotationAxis.x,
                                               m_ctx.lockedRotationAxis.y,
                                               m_ctx.lockedRotationAxis.z);
                        } else {
                            rot->ClearLockedAxis();
                        }
                    }
                }
            }
        }
    }
}

bool vtkGLView::rotateLockedCamera(int mouseDeltaX,
                                   int mouseDeltaY,
                                   int viewWidth,
                                   int viewHeight,
                                   const CCVector2i& /*mousePos*/) {
    if (!m_ctx.rotationAxisLocked || !m_visualizer3D) {
        return false;
    }

    vtkRenderer* renderer = m_visualizer3D->getCurrentRenderer();
    vtkCamera* camera = renderer ? renderer->GetActiveCamera() : nullptr;
    if (!renderer || !camera) return false;

    CCVector3d lockedAxis = m_ctx.lockedRotationAxis;
    const double axisNorm = lockedAxis.norm();
    if (axisNorm <= 1.0e-12 || !std::isfinite(axisNorm)) return false;
    lockedAxis /= axisNorm;

    const double w = std::max(1, viewWidth);
    const double h = std::max(1, viewHeight);

    const double deltaAzDeg = static_cast<double>(mouseDeltaX) * (360.0 / w);
    const double deltaElDeg = static_cast<double>(mouseDeltaY) * (180.0 / h);

    if (std::abs(deltaAzDeg) < 1.0e-5 && std::abs(deltaElDeg) < 1.0e-5) {
        return true;
    }

    // Use the camera's focal point as the orbit center
    double fp[3], pos[3];
    camera->GetFocalPoint(fp);
    camera->GetPosition(pos);

    CCVector3d focalPt(fp[0], fp[1], fp[2]);
    CCVector3d camPos(pos[0], pos[1], pos[2]);
    CCVector3d offset = camPos - focalPt;
    double dist = offset.norm();
    if (dist < 1.0e-9) dist = 1.0;

    // 1) Azimuth: rotate offset around the locked axis
    double azRad = cloudViewer::DegreesToRadians(deltaAzDeg);
    offset = rodriguesRotate(offset, lockedAxis, azRad);

    // 2) Elevation: rotate offset around camera's local right axis
    //    The right axis is perpendicular to both the locked axis and
    //    the current offset direction.
    CCVector3d offsetDir = offset;
    offsetDir.normalize();
    CCVector3d rightAxis = lockedAxis.cross(offsetDir);
    double rightNorm = rightAxis.norm();
    if (rightNorm > 1.0e-9) {
        rightAxis /= rightNorm;
        double elRad = cloudViewer::DegreesToRadians(deltaElDeg);

        // Clamp elevation to avoid flipping over the poles
        double currentElev = std::asin(
                std::max(-1.0, std::min(1.0, offsetDir.dot(lockedAxis))));
        double newElev = currentElev + elRad;
        const double maxElev = cloudViewer::DegreesToRadians(89.0);
        if (newElev > maxElev)
            elRad = maxElev - currentElev;
        else if (newElev < -maxElev)
            elRad = -maxElev - currentElev;

        offset = rodriguesRotate(offset, rightAxis, elRad);
    }

    // Set new camera position
    CCVector3d newPos = focalPt + offset;
    camera->SetPosition(newPos.x, newPos.y, newPos.z);

    // Keep ViewUp aligned with locked axis
    camera->SetViewUp(lockedAxis.x, lockedAxis.y, lockedAxis.z);
    camera->OrthogonalizeViewUp();

    camera->Modified();
    renderer->ResetCameraClippingRange();
    if (auto* rw = m_vtkWidget ? m_vtkWidget->renderWindow() : nullptr) {
        rw->Render();
    }
    syncVtkCameraToContext();
    return true;
}

void vtkGLView::toggleCameraOrientationWidget(bool state) {
    // Route directly to this view's VtkVis. Comparative sub-views each own an
    // interactor, so using the global display tools can bind the camera widget
    // to the wrong render window.
    if (m_visualizer3D) {
        m_visualizer3D->ToggleCameraOrientationWidget(state);
        if (state) m_visualizer3D->RefreshOverlayWidgets();
    }
}

void vtkGLView::toggleOrientationMarker(bool state) {
    // Route directly to per-view VtkVis to avoid the VtkDisplayTools singleton
    // always operating on the primary visualizer's marker widget.
    if (m_visualizer3D) {
        if (state) {
            m_visualizer3D->showPclMarkerAxes(
                    m_visualizer3D->getRenderWindowInteractor());
        } else {
            m_visualizer3D->hidePclMarkerAxes();
        }
        m_visualizer3D->RefreshOverlayWidgets();
    }
}

void vtkGLView::disableContext2DOverlay() {
    if (m_visualizer2D) {
        m_visualizer2D->removeAllLayers();
        m_visualizer2D.reset();
    }
}

void vtkGLView::disableOverlayEntities() {
    m_ctx.displayOverlayEntities = false;
    delete m_hotZone;
    m_hotZone = nullptr;
}

void vtkGLView::toggleDebugTrace() {
    m_ctx.showDebugTraces = !m_ctx.showDebugTraces;
}

void vtkGLView::update2DLabels(bool immediateUpdate) {
    if (m_displayTools) m_displayTools->update2DLabels(immediateUpdate);
}

bool vtkGLView::renderToFile(const QString& filename,
                             float zoomFactor,
                             bool dontScale,
                             bool renderOverlayItems) {
    // Pass this view explicitly: the display tools are shared by every view,
    // so resolving them again would snapshot whichever view they are bound to.
    return ecvDisplayTools::RenderToFile(filename, zoomFactor, dontScale,
                                         renderOverlayItems, this);
}

void vtkGLView::removeBB(const QString& viewId) {
    if (!m_displayTools) return;
    CC_DRAW_CONTEXT context;
    context.removeViewID = viewId;
    context.display = this;
    m_displayTools->removeBB(context);
}

void vtkGLView::removeBB(const ccGLDrawContext& context) {
    if (m_displayTools) m_displayTools->removeBB(context);
}

void vtkGLView::setExclusiveFullScreenFlag(bool state) {
    m_ctx.exclusiveFullscreen = state;
}

double vtkGLView::getObjectLightIntensity(const QString& viewID) const {
    return m_visualizer3D ? m_visualizer3D->getObjectLightIntensity(
                                    viewID.toStdString())
                          : 1.0;
}

void vtkGLView::setObjectLightIntensity(const QString& viewID,
                                        double intensity,
                                        bool triggerRender) {
    if (m_visualizer3D) {
        m_visualizer3D->setObjectLightIntensity(viewID.toStdString(), intensity,
                                                0, triggerRender);
    }
}

bool vtkGLView::hasCompositeGroup(const QString& viewID) {
    return m_visualizer3D &&
           m_visualizer3D->hasCompositeGroup(viewID.toStdString());
}

bool vtkGLView::isCompositeLeafEntity(const QString& viewID) {
    return m_visualizer3D &&
           m_visualizer3D->isCompositeLeaf(viewID.toStdString());
}

double vtkGLView::getLightIntensity() const {
    return m_displayTools ? m_displayTools->getLightIntensity() : 1.0;
}

void vtkGLView::setLightIntensity(double intensity) {
    if (m_displayTools) m_displayTools->setLightIntensity(intensity);
}

void vtkGLView::getDataAxesGridProperties(const QString& viewID,
                                          AxesGridProperties& props,
                                          int viewport) const {
    if (m_displayTools)
        m_displayTools->getDataAxesGridProperties(viewID, props, viewport);
}

void vtkGLView::setDataAxesGridProperties(const QString& viewID,
                                          const AxesGridProperties& props,
                                          int viewport) {
    if (m_displayTools)
        m_displayTools->setDataAxesGridProperties(viewID, props, viewport);
}

void vtkGLView::filterByEntityType(std::vector<ccHObject*>& entities,
                                   CV_CLASS_ENUM type) {
    if (m_displayTools) m_displayTools->filterByEntityType(entities, type);
}

void vtkGLView::updateActiveItemsList(int x, int y, bool centerItems) {
    if (m_displayTools)
        m_displayTools->updateActiveItemsList(x, y, centerItems);
}

double vtkGLView::computeActualPixelSize() const {
    if (!m_ctx.viewportParams.perspectiveView) {
        return static_cast<double>(m_ctx.viewportParams.pixelSize /
                                   m_ctx.viewportParams.zoom);
    }

    int minScreenDim =
            std::min(m_ctx.glViewport.width(), m_ctx.glViewport.height());
    if (minScreenDim <= 0) return 1.0;

    double zoomEquivalentDist = (m_ctx.viewportParams.getCameraCenter() -
                                 m_ctx.viewportParams.getPivotPoint())
                                        .norm();

    float fov_deg = m_ctx.bubbleViewModeEnabled ? m_ctx.bubbleViewFov_deg
                                                : m_ctx.viewportParams.fov_deg;
    return zoomEquivalentDist *
           std::tan(cloudViewer::DegreesToRadians(
                   std::min(static_cast<double>(fov_deg), 75.0))) /
           minScreenDim;
}

void vtkGLView::updateNamePoseRecursive() {
    if (m_displayTools) m_displayTools->updateNamePoseRecursive();
}

void vtkGLView::showPivotSymbol(bool state) {
    if (state && !m_ctx.pivotSymbolShown &&
        m_ctx.viewportParams.objectCenteredView &&
        m_ctx.pivotVisibility != PIVOT_HIDE) {
        invalidateViewport();
        deprecate3DLayer();
    }
    m_ctx.pivotSymbolShown = state;
}

bool vtkGLView::exclusiveFullScreen() const {
    return m_ctx.exclusiveFullscreen;
}

CCVector3d vtkGLView::convertMousePositionToOrientation(int x, int y) {
    return m_displayTools
                   ? m_displayTools->convertMousePositionToOrientation(x, y)
                   : CCVector3d(0, 0, 0);
}

bool vtkGLView::processClickableItems(int x, int y) {
    if (!m_displayTools) return false;
    return ecvDisplayTools::ProcessClickableItems(m_ctx, x, y);
}

void vtkGLView::updateZoom(float zoomFactor) {
    if (m_displayTools) m_displayTools->updateZoom(zoomFactor);
}

void vtkGLView::resizeGL(int w, int h) {
    // Resize this view's own context: the display tools are shared, so going
    // through them would resize whichever view happens to be active.
    ecvDisplayTools::ResizeGL(m_ctx, w, h);
}

void vtkGLView::setViewportDefaultPointSize(float size) {
    m_ctx.viewportParams.defaultPointSize = size;
}

void vtkGLView::setViewportDefaultLineWidth(float width) {
    m_ctx.viewportParams.defaultLineWidth = width;
}

void vtkGLView::setZNearCoef(double coef) {
    if (m_displayTools) m_displayTools->setZNearCoef(coef);
}

void vtkGLView::setFov(float fov_deg) {
    if (m_displayTools) m_displayTools->setFov(fov_deg);
}

void vtkGLView::setPointSizeOnView(float size) {
    if (m_displayTools) m_displayTools->setPointSizeOnView(size);
}

void vtkGLView::rotateWithAxis(const CCVector2i& mousePos,
                               const CCVector3d& axis,
                               double angle_deg) {
    if (m_visualizer3D) {
        m_visualizer3D->rotateWithAxis(mousePos, axis, angle_deg, 0);
    } else if (m_displayTools) {
        m_displayTools->rotateWithAxis(mousePos, axis, angle_deg, 0);
    }
}

void vtkGLView::startPicking(PICKING_MODE mode, int x, int y, int w, int h) {
    if (m_displayTools) m_displayTools->startPicking(mode, x, y, w, h);
}

void vtkGLView::redraw2DLabel() {
    if (m_displayTools) m_displayTools->redraw2DLabel();
}

void vtkGLView::startDeferredPicking() { m_deferredPickingTimer.start(); }
