// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QVTKOpenGLNativeWidget.h>
#include <ecvFacet.h>
#include <ecvHObject.h>
#include <ecvMesh.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvViewManager.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkCamera.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkVersion.h>
#include <vtkWindowToImageFilter.h>

#include <QApplication>
#include <QElapsedTimer>
#include <QMainWindow>
#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QThread>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

#include "BenchmarkMetrics.h"
#include "Visualization/VtkDisplayTools.h"
#include "Visualization/VtkVis.h"
#include "Visualization/vtkGLView.h"

namespace cloudViewer::benchmarks::vtkengine {
extern int FacetCount;
namespace {
std::vector<unsigned char> Capture(vtkRenderWindow* window) {
    vtkNew<vtkWindowToImageFilter> capture;
    capture->SetInput(window);
    capture->SetInputBufferTypeToRGB();
    capture->ReadFrontBufferOff();
    capture->ShouldRerenderOff();
    capture->Update();
    auto* pixels = static_cast<unsigned char*>(
            capture->GetOutput()->GetScalarPointer());
    return {pixels, pixels + 3 * capture->GetOutput()->GetNumberOfPoints()};
}

struct ViewFixture {
    QMainWindow window;
    ccHObject* previousRoot = ecvViewManager::instance().globalDBRoot();
    std::unique_ptr<vtkGLView> view;
    ViewFixture() {
        auto& manager = ecvViewManager::instance();
        manager.initDisplayTools(new Visualization::VtkDisplayTools(), &window,
                                 false);
        view.reset(vtkGLView::Create(&window, false, false));
    }
    ~ViewFixture() {
        view.reset();
        auto& manager = ecvViewManager::instance();
        manager.releaseDisplayTools();
        manager.setGlobalDBRoot(previousRoot);
    }
};
ccFacet* MakeFacet(const CCVector3& center, const CCVector3& normal) {
    // Render a fixed quad without depending on optional CGAL triangulation.
    auto facet = std::make_unique<ccFacet>();
    auto* vertices = new ccPointCloud("facet vertices");
    facet->addChild(vertices);
    facet->setContourVertices(vertices);
    if (!vertices->reserve(4))
        throw std::runtime_error("Cannot allocate facet");
    vertices->addPoint(CCVector3(1, 1, 0));
    vertices->addPoint(CCVector3(-1, 1, 0));
    vertices->addPoint(CCVector3(-1, -1, 0));
    vertices->addPoint(CCVector3(1, -1, 0));
    vertices->setVisible(false);
    auto* contour = new ccPolyline(vertices);
    vertices->addChild(contour);
    facet->setContour(contour);
    if (!contour->reserve(4) || !contour->addPointIndex(0, 4))
        throw std::runtime_error("Cannot allocate facet contour");
    contour->setClosed(true);
    contour->setVisible(true);
    auto* polygon = new ccMesh(vertices);
    vertices->addChild(polygon);
    facet->setPolygon(polygon);
    if (!polygon->reserve(2))
        throw std::runtime_error("Cannot allocate facet polygon");
    polygon->addTriangle(0, 1, 2);
    polygon->addTriangle(0, 2, 3);
    if (!polygon->computePerTriangleNormals())
        throw std::runtime_error("Cannot compute facet normals");
    polygon->showNormals(true);
    polygon->enableStippling(true);
    polygon->setVisible(true);
    auto u = normal.cross(CCVector3(1, 0, 0));
    if (u.norm() < 1e-6) u = normal.cross(CCVector3(0, 1, 0));
    u.normalize();
    const auto v = normal.cross(u);
    const ccGLMatrix transform(u, v, normal, center);
    facet->applyGLTransformation_recursive(&transform);
    facet->showNormalVector(true);
    facet->setVisible(true);
    facet->setEnabled(true);
    return facet.release();
}
struct Scene {
    // The view must detach before the scene is destroyed.
    ccHObject root{"benchmark facets"};
    ViewFixture fixture;
    vtkRenderer* renderer = nullptr;
    vtkRenderWindow* window = nullptr;
    vtkGenericOpenGLRenderWindow* glWindow = nullptr;
    Scene() {
        root.setVisible(true);
        auto background = std::make_unique<ccPointCloud>("background");
        background->setVisible(true);
        if (!background->reserve(20000))
            throw std::runtime_error("Cannot allocate background cloud");
        for (int i = 0; i < 20000; ++i)
            background->addPoint(CCVector3((i % 100) * .1f,
                                           ((i / 100) % 100) * .1f,
                                           (i / 10000) * .1f));
        root.addChild(background.release());
        const int side = int(std::ceil(std::sqrt(double(FacetCount))));
        for (int i = 0; i < FacetCount; ++i) {
            CCVector3 normal(.1f * (i % 7), .2f * (i % 5), 1);
            normal.normalize();
            root.addChild(MakeFacet(
                    CCVector3((i % side) * .5f, (i / side) * .5f, 0), normal));
        }
        auto* view = fixture.view.get();
        if (!view) throw std::runtime_error("Cannot create VtkEngine view");
        view->setSceneDB(&root);
        ecvViewManager::instance().setActiveView(view);
        fixture.window.setCentralWidget(view->asWidget());
        fixture.window.setAttribute(Qt::WA_ShowWithoutActivating);
        view->asWidget()->show();
        fixture.window.resize(960, 720);
        fixture.window.show();
        auto* vis = view->getVisualizer3D();
        renderer = vis->getCurrentRenderer();
        window = vis->getRenderWindow();
        glWindow = vtkGenericOpenGLRenderWindow::SafeDownCast(window);
        if (!renderer || !glWindow)
            throw std::runtime_error("Missing VTK OpenGL render window");
        QElapsedTimer timer;
        timer.start();
        while (!glWindow->GetReadyForRendering() && timer.elapsed() < 10000) {
            QApplication::processEvents();
            QThread::msleep(1);
        }
        if (!glWindow->GetReadyForRendering() || window->GetSize()[0] <= 0 ||
            window->GetSize()[1] <= 0)
            throw std::runtime_error("VTK OpenGL window did not become ready");
        view->redraw(false, true);
        renderer->ResetCamera();
        view->redraw(false, true);
        window->Render();
        window->WaitForCompletion();
    }
    void VerifyFrame() {
        auto* widget =
                qobject_cast<QVTKOpenGLNativeWidget*>(fixture.view->asWidget());
        if (!widget || !widget->context())
            throw std::runtime_error("Missing Qt OpenGL context");
        widget->makeCurrent();
        auto* gl = widget->context()->functions();
        std::vector<std::pair<vtkActor*, int>> visibility;
        auto* actors = renderer->GetActors();
        actors->InitTraversal();
        while (auto* actor = actors->GetNextActor()) {
            visibility.emplace_back(actor, actor->GetVisibility());
            actor->VisibilityOff();
        }
        window->Render();
        const auto empty = Capture(window);
        for (const auto& entry : visibility)
            entry.first->SetVisibility(entry.second);
        window->Render();
        const auto filled = Capture(window);
        if (empty.size() != filled.size())
            throw std::runtime_error("Inconsistent framebuffer dimensions");
        size_t changed = 0;
        for (size_t i = 0; i + 2 < filled.size(); i += 3) {
            if (std::abs(int(filled[i]) - int(empty[i])) > 8 ||
                std::abs(int(filled[i + 1]) - int(empty[i + 1])) > 8 ||
                std::abs(int(filled[i + 2]) - int(empty[i + 2])) > 8)
                ++changed;
        }
        if (changed <= 100)
            throw std::runtime_error(
                    "Facet geometry did not reach framebuffer");
        std::printf(
                "[vtkengine] Qt=%s VTK=%s GL=%s actors=%d geometryPixels=%zu\n",
                qVersion(), vtkVersion::GetVTKVersion(),
                reinterpret_cast<const char*>(gl->glGetString(GL_RENDERER)),
                actors->GetNumberOfItems(), changed);
    }
    void MakeDedicated() {
        auto* vis = fixture.view->getVisualizer3D();
        for (unsigned i = 0; i < root.getChildrenNumber(); ++i) {
            if (!root.getChild(i)->isA(CV_TYPES::FACET)) continue;
            auto* facet = static_cast<ccFacet*>(root.getChild(i));
            for (const auto& id : {facet->getPolygon()->getViewId(),
                                   facet->getContour()->getViewId()}) {
                if (vis->isCompositeLeaf(id.toStdString()) &&
                    !vis->evictCompositeLeaf(id.toStdString(), 0))
                    throw std::runtime_error("Cannot evict composite facet");
            }
        }
        window->Render();
        window->WaitForCompletion();
    }
};
void MeasureScene(benchmark::State& state, bool sync, bool variant) {
    try {
        Scene scene;
        if (!sync && variant) scene.MakeDedicated();
        // Verify actual OpenGL geometry outside the timed hot path.
        scene.VerifyFrame();
        if (sync) scene.glWindow->SetReadyForRendering(false);
        std::vector<double> samples;
        double renderMs = 0, waitMs = 0;
        for (auto _ : state) {
            const auto start = Clock::now();
            if (sync) {
                scene.fixture.view->redraw(false, variant);
            } else {
                scene.renderer->GetActiveCamera()->Azimuth(1.0);
                const auto renderStart = Clock::now();
                scene.window->Render();
                const auto waitStart = Clock::now();
                renderMs += std::chrono::duration<double, std::milli>(
                                    waitStart - renderStart)
                                    .count();
                scene.window->WaitForCompletion();
                waitMs += Milliseconds(waitStart);
            }
            samples.push_back(Milliseconds(start));
        }
        scene.glWindow->SetReadyForRendering(true);
        if (!samples.empty() && !sync) {
            state.counters["render_call_ms"] = renderMs / samples.size();
            state.counters["completion_wait_ms"] = waitMs / samples.size();
        }
        state.counters["actors"] =
                scene.renderer->GetActors()->GetNumberOfItems();
        RecordSamples(state, samples, FacetCount);
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
    }
}
void BM_VtkEngine_FacetSceneSync_Plain(benchmark::State& state) {
    MeasureScene(state, true, false);
}
void BM_VtkEngine_FacetSceneSync_Force(benchmark::State& state) {
    MeasureScene(state, true, true);
}
void BM_VtkEngine_FacetRenderFrame_Composite(benchmark::State& state) {
    MeasureScene(state, false, false);
}
void BM_VtkEngine_FacetRenderFrame_Dedicated(benchmark::State& state) {
    MeasureScene(state, false, true);
}
BENCHMARK(BM_VtkEngine_FacetSceneSync_Plain)->UseRealTime();
BENCHMARK(BM_VtkEngine_FacetSceneSync_Force)->UseRealTime();
BENCHMARK(BM_VtkEngine_FacetRenderFrame_Composite)->UseRealTime();
BENCHMARK(BM_VtkEngine_FacetRenderFrame_Dedicated)->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::vtkengine
