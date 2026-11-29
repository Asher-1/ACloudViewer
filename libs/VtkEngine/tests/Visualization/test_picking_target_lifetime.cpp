// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Regression gate for the deferred-pick target lifetime.
///
/// ecvDisplayTools keeps a raw pointer to the view that owns the next pick.
/// Closing that view used to leave the pointer dangling, so the 2D-label timer
/// (Update2DLabel -> FilterByEntityType) dereferenced a destroyed display and
/// segfaulted when the user created and closed render windows in turn.
/// ecvViewManager::unregisterView is the single owner of that identity.
///
/// Owner: CV_db ecvViewManager / ecvDisplayTools, exercised through vtkGLView.

#include <QVTKOpenGLNativeWidget.h>
#include <ecvDisplayTools.h>
#include <ecvHObject.h>
#include <ecvViewManager.h>
#include <gtest/gtest.h>

#include <QApplication>
#include <QMainWindow>
#include <QSurfaceFormat>
#include <cstdlib>
#include <memory>

#include "Visualization/VtkDisplayTools.h"
#include "Visualization/vtkGLView.h"

namespace {

// One isolated display-tools singleton per case, mirroring the composite gate.
struct ViewFixture {
    QMainWindow window;
    ccHObject* previousRoot = ecvViewManager::instance().globalDBRoot();
    std::unique_ptr<vtkGLView> view;
    explicit ViewFixture(bool create = true) {
        ecvViewManager::instance().initDisplayTools(
                new Visualization::VtkDisplayTools(), &window, false);
        if (create) view.reset(vtkGLView::Create(&window, false, false));
    }
    ~ViewFixture() {
        view.reset();
        ecvViewManager::instance().releaseDisplayTools();
        ecvViewManager::instance().setGlobalDBRoot(previousRoot);
    }
};

// One process-wide QApplication. It is deliberately never destroyed: Qt's
// exit-time teardown runs after the VTK/DB singletons and crashes there, so
// the application lives for the whole process like a real GUI session.
void EnsureGui() {
    // QApplication keeps a reference to argc, so both it and argv must outlive
    // the call.
    static int argc = 1;
    static char name[] = "picking-lifetime";
    static char* argv[] = {name, nullptr};
    if (QCoreApplication::instance()) return;
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    static QApplication* app = new QApplication(argc, argv);
    Q_UNUSED(app);
}

}  // namespace

TEST(PickingTargetLifetime, ClosingThePickViewDropsTheIdentity) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ASSERT_NE(nullptr,
              qobject_cast<QApplication*>(QCoreApplication::instance()));
    if (ecvViewManager::instance().displayTools())
        GTEST_SKIP() << "Requires isolated display tools";
    ViewFixture fixture;
    auto* view = fixture.view.get();
    ASSERT_NE(nullptr, view);
    auto* tools = ecvViewManager::instance().displayTools();
    ASSERT_NE(nullptr, tools);

    tools->setPickingTargetView(view);
    ASSERT_EQ(view, tools->pickingTargetView());

    // The destructor routes through unregisterView, exactly like closing the
    // window from the multi-view tab does.
    fixture.view.reset();
    EXPECT_EQ(nullptr, tools->pickingTargetView());

    // The timer-driven label refresh must survive the closed pick view.
    ecvDisplayTools::Update2DLabel(false);
}

TEST(PickingTargetLifetime, ClosingAnotherViewKeepsThePickTarget) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    EnsureGui();
    ASSERT_NE(nullptr,
              qobject_cast<QApplication*>(QCoreApplication::instance()));
    if (ecvViewManager::instance().displayTools())
        GTEST_SKIP() << "Requires isolated display tools";
    ViewFixture fixture;
    auto* survivor = fixture.view.get();
    ASSERT_NE(nullptr, survivor);
    auto* tools = ecvViewManager::instance().displayTools();
    ASSERT_NE(nullptr, tools);

    QMainWindow secondWindow;
    std::unique_ptr<vtkGLView> second(
            vtkGLView::Create(&secondWindow, false, false));
    ASSERT_NE(nullptr, second);
    tools->setPickingTargetView(survivor);
    second.reset();
    EXPECT_EQ(survivor, tools->pickingTargetView());

    tools->setPickingTargetView(nullptr);
}
