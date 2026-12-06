// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Links the production VTK library. No application CLI or model assets needed.
#include <Shortcuts/ecvKeySequences.h>
#include <Tools/SelectionTools/cvSelectionHighlighter.h>
#include <Tools/SelectionTools/cvSelectionPropertiesWidget.h>
#include <VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h>
#include <VTKExtensions/Widgets/QVTKWidgetCustom.h>
#include <Visualization/VtkDisplayTools.h>
#include <Visualization/VtkVis.h>
#include <Visualization/vtkGLView.h>
#include <ecvViewManager.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkCamera.h>
#include <vtkCameraOrientationWidget.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkNew.h>
#include <vtkPolyDataMapper.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkSphereSource.h>

#include <QAction>
#include <QApplication>
#include <QColorDialog>
#include <QMainWindow>
#include <QSettings>
#include <QStyle>
#include <QTemporaryDir>
#include <QThread>
#include <QTimer>
#include <QToolButton>
#include <iostream>
#include <utility>

#include "test_utility/QtEvents.h"

using cloudviewer::tests::pressSequence;

TEST(SelectionAppearance, ColorSwatchesUseStyleMetricsBeforeLayout) {
    cvSelectionPropertiesWidget panel;
    cvSelectionHighlighter highlighter;
    auto checkSwatches = [&]() {
        int count = 0;
        for (auto* button : panel.findChildren<QToolButton*>()) {
            if (button->text() != "Selection Color" &&
                button->text() != "Interactive Selection Color") {
                continue;
            }
            ++count;
            const int extent = button->style()->pixelMetric(
                    QStyle::PM_SmallIconSize, nullptr, button);
            EXPECT_EQ(button->iconSize(), QSize(extent, extent));
        }
        EXPECT_EQ(count, 2);
    };
    // No layout/resize event has corrected the provisional button geometry.
    checkSwatches();
    panel.setHighlighter(&highlighter);
    checkSwatches();
    panel.show();
    for (int width : {380, 1500, 600}) {
        panel.resize(width, 700);
        QApplication::processEvents();
        highlighter.setHighlightQColor(QColor(35, 157, 211),
                                       cvSelectionHighlighter::SELECTED);
        checkSwatches();
    }
}

TEST(VtkShortcuts, RepeatedHighlighterAttachmentHasOneForwardingConnection) {
    struct Panel : cvSelectionPropertiesWidget {
        int colorConnections() const {
            return receivers(
                    SIGNAL(highlightColorChanged(double, double, double, int)));
        }
        int opacityConnections() const {
            return receivers(SIGNAL(highlightOpacityChanged(double, int)));
        }
    } panel;
    cvSelectionHighlighter first, second;
    int colorNotifications = 0;
    int opacityNotifications = 0;
    QObject::connect(
            &panel, &cvSelectionPropertiesWidget::highlightColorChanged, &panel,
            [&](double, double, double, int) { ++colorNotifications; });
    QObject::connect(&panel,
                     &cvSelectionPropertiesWidget::highlightOpacityChanged,
                     &panel, [&](double, int) { ++opacityNotifications; });
    int request = 0;
    for (auto* owner : {&first, &first, &second, &second}) {
        panel.setHighlighter(owner);
        EXPECT_EQ(panel.colorConnections(), 2);
        EXPECT_EQ(panel.opacityConnections(), 2);
        for (auto mode : {cvSelectionHighlighter::HOVER,
                          cvSelectionHighlighter::PRESELECTED,
                          cvSelectionHighlighter::SELECTED,
                          cvSelectionHighlighter::BOUNDARY}) {
            const double value = 0.1 + 0.01 * ++request;
            const double previous = (&first == owner ? second : first)
                                            .getHighlightOpacity(mode);
            emit panel.highlightColorChanged(value, 0.2, 0.3, mode);
            emit panel.highlightOpacityChanged(value, mode);
            EXPECT_DOUBLE_EQ(owner->getHighlightColor(mode)[0], value);
            EXPECT_DOUBLE_EQ(owner->getHighlightOpacity(mode), value);
            EXPECT_DOUBLE_EQ((&first == owner ? second : first)
                                     .getHighlightOpacity(mode),
                             previous);
            EXPECT_FALSE(owner->signalsBlocked());
            EXPECT_EQ(colorNotifications, request);
            EXPECT_EQ(opacityNotifications, request);
        }
    }
    const double previous =
            second.getHighlightOpacity(cvSelectionHighlighter::SELECTED);
    panel.setHighlighter(nullptr);
    EXPECT_EQ(panel.colorConnections(), 2);
    EXPECT_EQ(panel.opacityConnections(), 2);
    emit panel.highlightOpacityChanged(0.7, cvSelectionHighlighter::SELECTED);
    EXPECT_EQ(opacityNotifications, request + 1);
    EXPECT_DOUBLE_EQ(
            second.getHighlightOpacity(cvSelectionHighlighter::SELECTED),
            previous);
    panel.setHighlighter(&first);
    emit panel.highlightOpacityChanged(0.8, cvSelectionHighlighter::SELECTED);
    EXPECT_DOUBLE_EQ(
            first.getHighlightOpacity(cvSelectionHighlighter::SELECTED), 0.8);
}

TEST(VtkShortcuts, SharedHighlighterNotifiesAllPanelsWithoutFeedback) {
    cvSelectionHighlighter shared;
    cvSelectionPropertiesWidget editor, observer;
    for (auto* panel : {&editor, &observer}) {
        panel->setHighlighter(&shared);
        panel->setHighlighter(&shared);
    }
    QToolButton* editorSwatch = nullptr;
    QToolButton* observerSwatch = nullptr;
    for (auto* button : editor.findChildren<QToolButton*>()) {
        if (button->text() == "Selection Color") editorSwatch = button;
    }
    for (auto* button : observer.findChildren<QToolButton*>()) {
        if (button->text() == "Selection Color") observerSwatch = button;
    }
    ASSERT_NE(editorSwatch, nullptr);
    ASSERT_NE(observerSwatch, nullptr);
    int colors = 0, opacities = 0, properties = 0, observerWrites = 0;
    QObject::connect(&shared, &cvSelectionHighlighter::colorChanged, &editor,
                     [&](int) { ++colors; });
    QObject::connect(&shared, &cvSelectionHighlighter::opacityChanged, &editor,
                     [&](int) { ++opacities; });
    QObject::connect(&shared, &cvSelectionHighlighter::propertiesChanged,
                     &editor, [&]() { ++properties; });
    QObject::connect(
            &observer, &cvSelectionPropertiesWidget::highlightColorChanged,
            &editor, [&](double, double, double, int) { ++observerWrites; });
    QObject::connect(&observer,
                     &cvSelectionPropertiesWidget::highlightOpacityChanged,
                     &editor, [&](double, int) { ++observerWrites; });
    int edits = 0;
    for (auto mode :
         {cvSelectionHighlighter::HOVER, cvSelectionHighlighter::PRESELECTED,
          cvSelectionHighlighter::SELECTED, cvSelectionHighlighter::BOUNDARY}) {
        const auto editorIcon = editorSwatch->icon().cacheKey();
        const auto observerIcon = observerSwatch->icon().cacheKey();
        emit editor.highlightColorChanged(0.12, 0.34, 0.56, mode);
        emit editor.highlightOpacityChanged(0.37, mode);
        ++edits;
        EXPECT_EQ(colors, edits);
        EXPECT_EQ(opacities, edits);
        EXPECT_EQ(properties, edits * 2);
        EXPECT_EQ(observerWrites, 0);
        if (mode == cvSelectionHighlighter::SELECTED) {
            EXPECT_NE(editorSwatch->icon().cacheKey(), editorIcon);
            EXPECT_NE(observerSwatch->icon().cacheKey(), observerIcon);
        }
        // Identical writes must not issue additional model notifications.
        emit editor.highlightColorChanged(0.12, 0.34, 0.56, mode);
        emit editor.highlightOpacityChanged(0.37, mode);
        EXPECT_EQ(colors, edits);
        EXPECT_EQ(opacities, edits);
        EXPECT_EQ(properties, edits * 2);
    }
    // Respect a block owned by another caller; never unconditionally unblock
    // it.
    shared.blockSignals(true);
    emit editor.highlightColorChanged(0.11, 0.22, 0.33,
                                      cvSelectionHighlighter::SELECTED);
    emit editor.highlightOpacityChanged(0.45, cvSelectionHighlighter::SELECTED);
    EXPECT_TRUE(shared.signalsBlocked());
    EXPECT_EQ(colors, edits);
    EXPECT_EQ(opacities, edits);
    EXPECT_EQ(properties, edits * 2);
    EXPECT_DOUBLE_EQ(
            shared.getHighlightColor(cvSelectionHighlighter::SELECTED)[0],
            0.11);
    EXPECT_DOUBLE_EQ(
            shared.getHighlightOpacity(cvSelectionHighlighter::SELECTED), 0.45);
    shared.blockSignals(false);
    // Editing from the other panel uses the same shared notification path.
    const auto editorIcon = editorSwatch->icon().cacheKey();
    emit observer.highlightColorChanged(0.21, 0.43, 0.65,
                                        cvSelectionHighlighter::SELECTED);
    EXPECT_EQ(colors, edits + 1);
    EXPECT_EQ(observerWrites, 1);
    EXPECT_NE(editorSwatch->icon().cacheKey(), editorIcon);
}

TEST(VtkShortcuts, SelectionColorDialogsRetainApplyAndCancelSemantics) {
    cvSelectionHighlighter first, second;
    cvSelectionPropertiesWidget panel;
    panel.setHighlighter(&first);
    int commands = 0, changes = 0;
    QObject::connect(&panel,
                     &cvSelectionPropertiesWidget::highlightColorChanged,
                     &panel, [&](double, double, double, int) { ++commands; });
    QObject::connect(&first, &cvSelectionHighlighter::colorChanged, &panel,
                     [&](int) { ++changes; });
    QObject::connect(&second, &cvSelectionHighlighter::colorChanged, &panel,
                     [&](int) { ++changes; });
    auto chooseColor = [&](const char* slot, const QColor& color, bool accept) {
        const int previousCommands = commands;
        const int previousChanges = changes;
        bool visited = false;
        QTimer::singleShot(0, &panel, [&]() {
            auto* dialog = qobject_cast<QColorDialog*>(
                    QApplication::activeModalWidget());
            EXPECT_NE(dialog, nullptr);
            if (dialog) {
                visited = true;
                dialog->setCurrentColor(color);
                if (accept)
                    dialog->accept();
                else
                    dialog->reject();
            }
        });
        EXPECT_TRUE(
                QMetaObject::invokeMethod(&panel, slot, Qt::DirectConnection));
        EXPECT_TRUE(visited);
        EXPECT_EQ(commands, previousCommands + (accept ? 1 : 0));
        EXPECT_EQ(changes, previousChanges + (accept ? 1 : 0));
    };
    // Both current ParaView-style actions and all four legacy color slots
    // must still update the active owner, with no change on Cancel.
    int colorIndex = 0;
    for (const auto& entry :
         {std::make_pair("onSelectionColorClicked",
                         cvSelectionHighlighter::SELECTED),
          std::make_pair("onInteractiveSelectionColorClicked",
                         cvSelectionHighlighter::HOVER),
          std::make_pair("onHoverColorClicked", cvSelectionHighlighter::HOVER),
          std::make_pair("onPreselectedColorClicked",
                         cvSelectionHighlighter::PRESELECTED),
          std::make_pair("onSelectedColorClicked",
                         cvSelectionHighlighter::SELECTED),
          std::make_pair("onBoundaryColorClicked",
                         cvSelectionHighlighter::BOUNDARY)}) {
        const QColor applied(42 + colorIndex++, 83, 126);
        chooseColor(entry.first, applied, true);
        EXPECT_EQ(first.getHighlightQColor(entry.second), applied);
        chooseColor(entry.first, QColor(99, 88, 77), false);
        EXPECT_EQ(first.getHighlightQColor(entry.second), applied);
    }
    const auto previousSelected =
            first.getHighlightQColor(cvSelectionHighlighter::SELECTED);
    panel.setHighlighter(&second);
    chooseColor("onSelectionColorClicked", QColor(11, 22, 33), true);
    EXPECT_EQ(second.getHighlightQColor(cvSelectionHighlighter::SELECTED),
              QColor(11, 22, 33));
    EXPECT_EQ(first.getHighlightQColor(cvSelectionHighlighter::SELECTED),
              previousSelected);
    QToolButton* swatch = nullptr;
    for (auto* button : panel.findChildren<QToolButton*>()) {
        if (button->text() == "Selection Color") swatch = button;
    }
    ASSERT_NE(swatch, nullptr);
    const auto originalIcon = swatch->icon().cacheKey();
    first.setHighlightQColor(QColor(55, 66, 77),
                             cvSelectionHighlighter::SELECTED);
    EXPECT_EQ(swatch->icon().cacheKey(), originalIcon)
            << "the detached owner must not update the panel";
    second.setHighlightQColor(QColor(77, 88, 99),
                              cvSelectionHighlighter::SELECTED);
    EXPECT_NE(swatch->icon().cacheKey(), originalIcon)
            << "external changes on the current owner must update the UI";
    const auto currentIcon = swatch->icon().cacheKey();
    panel.setHighlighter(nullptr);
    second.setHighlightQColor(QColor(100, 110, 120),
                              cvSelectionHighlighter::SELECTED);
    EXPECT_EQ(swatch->icon().cacheKey(), currentIcon);
}

TEST(VtkShortcuts, ProductionOperationRemappingAndViewLifetime) {
    QMainWindow window;
    QVTKWidgetCustom widget(&window, nullptr);
    vtkNew<vtkGenericOpenGLRenderWindow> renderWindow;
    vtkNew<vtkRenderer> renderer;
    renderWindow->AddRenderer(renderer);
    widget.setRenderWindow(renderWindow);
    auto* interactor = widget.interactor();
    ASSERT_TRUE(interactor != nullptr) << "production widget interactor exists";
    interactor->SetEnableRender(false);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    interactor->SetInteractorStyle(style);
    widget.initVtk(interactor);
    widget.setCustomInteractorStyle(style);
    auto* action = widget.findChild<QAction*>("vtk_toggle_proj");
    ASSERT_TRUE(action && action->isEnabled())
            << "production widget registers projection command";
    ASSERT_TRUE(action->shortcutContext() == Qt::WidgetShortcut &&
                widget.actions().contains(action))
            << "VTK command associated with actual render widget";
    auto* camera = renderer->GetActiveCamera();
    const int original = camera->GetParallelProjection();
    action->trigger();
    ASSERT_TRUE(camera->GetParallelProjection() != original)
            << "QAction executes actual VTK projection operation";
    auto& registry = ecvKeySequences::instance();
    auto candidate = registry.bindings();
    candidate["vtk_toggle_proj"] = {QKeySequence("Ctrl+K, Ctrl+P"),
                                    QKeySequence("Meta+P")};
    QStringList errors;
    ASSERT_TRUE(registry.applyBindings(candidate, &errors, false))
            << "VTK chord and Meta configuration accepted";
    ASSERT_TRUE(action->shortcuts() == candidate.value("vtk_toggle_proj"))
            << "actual VTK QAction rebound";
    const int beforeOldKey = camera->GetParallelProjection();
    interactor->SetKeyEventInformation(1, 0, 'o', 0, "o");
    interactor->SetAltKey(1);
    interactor->KeyPressEvent();
    interactor->CharEvent();
    ASSERT_TRUE(camera->GetParallelProjection() == beforeOldKey)
            << "raw old VTK default does not execute after remap";
    action->trigger();
    ASSERT_TRUE(camera->GetParallelProjection() != beforeOldKey)
            << "rebound command retains same VTK operation";
    widget.setCustomInteractorStyle(nullptr);
    ASSERT_TRUE(!action->isEnabled())
            << "unavailable VTK style disables executable command";
    QVTKWidgetCustom second(&window, nullptr);
    auto* secondAction = second.findChild<QAction*>("vtk_toggle_proj");
    ASSERT_TRUE(secondAction &&
                secondAction->shortcuts() == candidate.value("vtk_toggle_proj"))
            << "new render widget consumes committed binding";
    ASSERT_TRUE(registry.conflicts(registry.bindings()).isEmpty())
            << "two render widgets do not falsely conflict";
    widget.setCustomInteractorStyle(style);
    if (qEnvironmentVariableIsSet("ACV_SHORTCUT_GRAPHICS_TEST")) {
        // A shown production widget needs its registered display owner; a
        // raw standalone widget intentionally has none during offscreen checks.
        auto& views = ecvViewManager::instance();
        views.initDisplayTools(new Visualization::VtkDisplayTools(), &window);
        auto* view = vtkGLView::Create(&window);
        views.setActiveView(view);
        auto* liveWidget = view->getVtkWidget();
        auto* liveCamera = liveWidget->getVtkRender()->GetActiveCamera();
        window.setCentralWidget(liveWidget);
        window.resize(640, 480);
        window.show();
        liveWidget->show();
        window.activateWindow();
        liveWidget->setFocus();
        for (int i = 0; i < 10; ++i) {
            QApplication::processEvents();
            QThread::msleep(10);
        }
        ASSERT_TRUE(liveWidget->hasFocus())
                << "actual render widget has keyboard focus";
        int projection = liveCamera->GetParallelProjection();
        pressSequence(liveWidget, QKeySequence("Ctrl+Alt+O"));
        ASSERT_TRUE(liveCamera->GetParallelProjection() == projection)
                << "old default key is silent in Qt dispatch";
        pressSequence(liveWidget, QKeySequence("Ctrl+K, Ctrl+P"));
        ASSERT_TRUE(liveCamera->GetParallelProjection() != projection)
                << "chord key executes actual VTK operation";
        projection = liveCamera->GetParallelProjection();
        pressSequence(liveWidget, QKeySequence("Meta+P"));
        ASSERT_TRUE(liveCamera->GetParallelProjection() != projection)
                << "Meta key executes actual VTK operation";
        window.takeCentralWidget();
        liveWidget->hide();
        delete view;
        views.releaseDisplayTools();
    }
}

// Clicking the camera orientation gizmo must preserve the user's zoom:
// VTK's EndSelectAction orients the camera then calls ResetCamera(), and the
// VtkVis observer restores focal/distance/parallel scale afterwards.
TEST(VtkShortcuts, OrientationGizmoObserverPreservesZoom) {
    auto& views = ecvViewManager::instance();
    const bool ownTools = (views.displayTools() == nullptr);
    QMainWindow window;
    if (ownTools) {
        views.initDisplayTools(new Visualization::VtkDisplayTools(), &window);
    }
    auto* view = vtkGLView::Create(&window);
    ASSERT_TRUE(view != nullptr);
    auto* vis = view->getVisualizer3D();
    ASSERT_TRUE(vis != nullptr);
    vis->ToggleCameraOrientationWidget(true);
    auto* gizmo = vis->getCameraOrientationWidget();
    ASSERT_TRUE(gizmo != nullptr);
    auto* ren = vis->getCurrentRenderer();
    ASSERT_TRUE(ren != nullptr);
    auto* cam = ren->GetActiveCamera();

    // Zoomed-in state around an arbitrary focal point.
    cam->SetParallelProjection(1);
    cam->SetFocalPoint(10, 20, 30);
    cam->SetPosition(10, 20, 35);  // distance 5
    cam->SetViewUp(0, 1, 0);
    cam->SetParallelScale(2.5);

    // Geometry far from the focal point so ResetCamera would refit.
    vtkNew<vtkSphereSource> sphere;
    sphere->SetRadius(50);
    sphere->SetCenter(-100, -100, -100);
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputConnection(sphere->GetOutputPort());
    vtkNew<vtkActor> actor;
    actor->SetMapper(mapper);
    ren->AddActor(actor);

    gizmo->InvokeEvent(vtkCommand::StartInteractionEvent);
    // Reproduce vtkCameraOrientationWidget::EndSelectAction: orient the
    // camera (focal preserving) then ResetCamera (the destructive refit).
    cam->SetPosition(15, 20, 30);  // look from +X, distance 5
    cam->SetViewUp(0, 1, 0);
    ren->ResetCamera();
    gizmo->InvokeEvent(vtkCommand::EndInteractionEvent);

    EXPECT_DOUBLE_EQ(cam->GetDistance(), 5.0);
    EXPECT_DOUBLE_EQ(cam->GetParallelScale(), 2.5);
    double f[3];
    cam->GetFocalPoint(f);
    EXPECT_DOUBLE_EQ(f[0], 10);
    EXPECT_DOUBLE_EQ(f[1], 20);
    EXPECT_DOUBLE_EQ(f[2], 30);
    double vpn[3];
    cam->GetViewPlaneNormal(vpn);
    EXPECT_NEAR(vpn[0], 1.0, 1e-6) << "new orientation is kept";

    ren->RemoveActor(actor);
    window.takeCentralWidget();
    view->asWidget()->hide();
    delete view;
    if (ownTools) views.releaseDisplayTools();
}

int main(int argc, char** argv) {
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    QApplication app(argc, argv);
    QTemporaryDir settings;
    if (!settings.isValid()) return 1;
    QCoreApplication::setOrganizationName("ShortcutVtkIntegration");
    QCoreApplication::setApplicationName("Isolated");
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settings.path());
    QSettings::setPath(QSettings::IniFormat, QSettings::SystemScope,
                       settings.path());
    QSettings checker;
    checker.setFallbacksEnabled(false);
    if (!checker.fileName().startsWith(settings.path() + "/")) return 1;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}