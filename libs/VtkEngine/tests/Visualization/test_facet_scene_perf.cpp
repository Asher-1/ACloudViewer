// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Controlled performance instrument for large facet scenes (the reported
/// 1142-facet interaction stall). It separates the cost of a pure GPU render
/// frame (rw->Render(), what rotate/pan/zoom drives) from the full DB-tree
/// traversal redraw (what selection / property edits drive), so an
/// optimization can be attributed to the right stage with A/B evidence.
///
/// Heavy: skipped unless CLOUDVIEWER_TEST_RUN_HEAVY=1. Facet count comes from
/// ACV_PERF_FACETS (default 1000). Diagnostics (ACV_DIAGNOSTICS=1) print the
/// per-stage selfProbe / hideShow attribution inside each redraw.
///
/// Owner: CV_db ccFacet scene traversal, exercised through vtkGLView.

#include <QVTKOpenGLNativeWidget.h>
#include <ecvFacet.h>
#include <ecvHObject.h>
#include <ecvPointCloud.h>
#include <ecvViewManager.h>
#include <gtest/gtest.h>
#include <vtkActorCollection.h>
#include <vtkCamera.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>

#include <QApplication>
#include <QElapsedTimer>
#include <QMainWindow>
#include <QSurfaceFormat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

#include "Visualization/VtkDisplayTools.h"
#include "Visualization/vtkGLView.h"

namespace {

struct ViewFixture {
    QMainWindow window;
    ccHObject* previousRoot = ecvViewManager::instance().globalDBRoot();
    std::unique_ptr<vtkGLView> view;
    ViewFixture() {
        ecvViewManager::instance().initDisplayTools(
                new Visualization::VtkDisplayTools(), &window, false);
        view.reset(vtkGLView::Create(&window, false, false));
    }
    ~ViewFixture() {
        view.reset();
        ecvViewManager::instance().releaseDisplayTools();
        ecvViewManager::instance().setGlobalDBRoot(previousRoot);
    }
};

void EnsureGui() {
    static int argc = 1;
    static char name[] = "facet-scene-perf";
    static char* argv[] = {name, nullptr};
    if (QCoreApplication::instance()) return;
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    static QApplication* app = new QApplication(argc, argv);
    Q_UNUSED(app);
}

ccFacet* MakeFacet(const CCVector3& center,
                   const CCVector3& normal,
                   ccPointCloud& cloud) {
    CCVector3 u = normal.cross(CCVector3(1, 0, 0));
    if (u.norm() < 1e-6f) u = normal.cross(CCVector3(0, 1, 0));
    u.normalize();
    CCVector3 v = normal.cross(u);
    cloud.reserve(4);
    cloud.addPoint(center + u + v);
    cloud.addPoint(center + u - v);
    cloud.addPoint(center - u - v);
    cloud.addPoint(center - u + v);
    ccFacet* facet = ccFacet::Create(&cloud);
    if (facet) {
        facet->showNormalVector(true);
        facet->setVisible(true);
        facet->setEnabled(true);
    }
    return facet;
}

double TimeMs(const std::function<void()>& fn, int iters) {
    QElapsedTimer t;
    t.start();
    for (int i = 0; i < iters; ++i) fn();
    return double(t.nsecsElapsed()) / 1e6 / iters;
}

}  // namespace

TEST(FacetScenePerf, InteractionStages) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    if (!std::getenv("CLOUDVIEWER_TEST_RUN_HEAVY"))
        GTEST_SKIP() << "Heavy perf instrument (CLOUDVIEWER_TEST_RUN_HEAVY=1)";
    EnsureGui();
    if (ecvViewManager::instance().displayTools())
        GTEST_SKIP() << "Requires isolated display tools";

    int n = 1000;
    if (const char* e = std::getenv("ACV_PERF_FACETS")) n = std::atoi(e);
    if (n < 1) n = 1;

    ViewFixture fixture;
    auto* view = fixture.view.get();
    ASSERT_NE(nullptr, view);

    ccHObject root("facet-perf-root");
    // A background cloud mimics the source cloud the facets were detected on.
    auto* bigCloud = new ccPointCloud("perf-cloud");
    bigCloud->reserve(50000);
    for (int i = 0; i < 50000; ++i) {
        bigCloud->addPoint(CCVector3((i % 100) * 0.1f, ((i / 100) % 100) * 0.1f,
                                     (i / 10000) * 0.1f));
    }
    root.addChild(bigCloud);

    std::vector<std::unique_ptr<ccPointCloud>> clouds;
    clouds.reserve(n);
    const int side = static_cast<int>(std::ceil(std::sqrt(double(n))));
    for (int i = 0; i < n; ++i) {
        clouds.emplace_back(new ccPointCloud("facet-src"));
        const float x = (i % side) * 0.5f;
        const float y = ((i / side) % side) * 0.5f;
        CCVector3 normal(0.1f * (i % 7), 0.2f * (i % 5), 1.0f);
        normal.normalize();
        ccFacet* facet = MakeFacet(CCVector3(x, y, 0), normal, *clouds.back());
        ASSERT_NE(nullptr, facet);
        root.addChild(facet);
    }

    view->setSceneDB(&root);
    ecvViewManager::instance().setActiveView(view);
    fixture.window.resize(960, 720);
    fixture.window.show();
    QApplication::processEvents();

    auto* vis = view->getVisualizer3D();
    ASSERT_NE(nullptr, vis);
    vtkRenderer* ren = vis->getCurrentRenderer();
    vtkRenderWindow* rw = vis->getRenderWindow();
    ASSERT_NE(nullptr, ren);
    ASSERT_NE(nullptr, rw);

    // Warm up: build all actors / polydata, then fit the camera so every
    // instance is inside the frustum (worst-case render load).
    view->redraw(false, true);
    ren->ResetCamera();
    view->redraw(false, true);
    rw->Render();
    QApplication::processEvents();

    const int actors = ren->GetActors()->GetNumberOfItems();
    const int entities = root.getChildCountRecursive();
    std::printf("[facet-perf] N=%d entities=%d actors=%d\n", n, entities,
                actors);

    const double renderMs = TimeMs([&] { rw->Render(); }, 10);
    // A real interaction frame changes the camera every tick; an unchanged
    // Render() is skipped by VTK and would measure 0ms. Rotate to force work.
    vtkCamera* cam = ren->GetActiveCamera();
    const double renderRotMs = TimeMs(
            [&] {
                cam->Azimuth(1.0);
                ren->ResetCameraClippingRange();
                rw->Render();
            },
            10);
    // Isolate pure GPU draw from the clipping-range recompute: rotate without
    // forcing ResetCameraClippingRange (the pre-render observer still fires).
    const double renderRotNoClipMs = TimeMs(
            [&] {
                cam->Azimuth(1.0);
                rw->Render();
            },
            10);
    const double fullMs = TimeMs([&] { view->redraw(false, true); }, 5);
    const double plainMs = TimeMs([&] { view->redraw(false, false); }, 5);

    ccFacet* firstFacet = nullptr;
    for (unsigned i = 0; i < root.getChildrenNumber(); ++i) {
        if (root.getChild(i)->isKindOf(CV_TYPES::FACET)) {
            firstFacet = static_cast<ccFacet*>(root.getChild(i));
            break;
        }
    }
    double selectMs = 0.0;
    if (firstFacet) {
        selectMs = TimeMs(
                [&] {
                    firstFacet->setSelected(!firstFacet->isSelected());
                    view->redraw(false, true);
                },
                5);
    }

    std::printf(
            "[facet-perf] Render=%.2fms renderRot=%.2fms rotNoClip=%.2fms "
            "fullRedraw=%.2fms plainRedraw=%.2fms select+Redraw=%.2fms\n",
            renderMs, renderRotMs, renderRotNoClipMs, fullMs, plainMs,
            selectMs);
    std::fflush(stdout);

    EXPECT_GT(actors, 0);
}