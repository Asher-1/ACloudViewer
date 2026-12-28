// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Scene-studio staging regression: setScene paints while the caller still
// owns the result group (the plugin addToDBs it only afterwards), so the
// DB-liveness gate must not detach the dock at birth - the symptom was a
// fully grey playback dock (slider max 0, "No frame") after every pi4 run.

#include <QVTKOpenGLNativeWidget.h>
#include <Shortcuts/ecvKeySequences.h>
#include <ecvCameraSensor.h>
#include <ecvHObject.h>
#include <ecvHObjectCaster.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkNew.h>
#include <vtkPolyDataMapper.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSphereSource.h>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QFile>
#include <QFrame>
#include <QGroupBox>
#include <QGuiApplication>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QMetaObject>
#include <QPushButton>
#include <QScreen>
#include <QSlider>
#include <QSurfaceFormat>
#include <QTemporaryDir>
#include <cstring>
#include <limits>

#include "MultiViewReconLoopMerge.h"
#include "MultiViewReconLoopState.h"
#include "MultiViewReconScene.h"
#include "MultiViewReconSceneOverlay.h"
#include "MultiViewReconSceneStudio.h"
#include "ccMainAppInterfaceMock.h"
#include "test_utility/QtEvents.h"

namespace {

using ::testing::NiceMock;
using ::testing::Return;

// Two frames of a 4x4 dense grid, every point finite and confident: the
// smallest scene the studio pool accepts without tracks / cameras / mask.
MultiViewReconScene::Scene makeScene() {
    MultiViewReconScene::Scene scene;
    scene.width = 4;
    scene.height = 4;
    scene.frameCount = 2;
    scene.pointLimit = 16;
    scene.chunkCount = 1;
    scene.sourceFrameIndices = {0, 10};
    scene.timestamps = {0.0, 0.1};
    scene.frames.resize(2);
    for (int g = 0; g < 2; ++g) {
        MultiViewReconScene::Frame& f = scene.frames[g];
        f.finitePoints = 16;
        f.xyz.resize(48);
        f.rgb.resize(48);
        f.conf.resize(16);
        f.motion.resize(16);
        for (int k = 0; k < 16; ++k) {
            f.xyz[3 * k] = float(g + k % 4);
            f.xyz[3 * k + 1] = float(k / 4);
            f.xyz[3 * k + 2] = 0.5f;
            f.rgb[3 * k] = 200;
            f.rgb[3 * k + 1] = 120;
            f.rgb[3 * k + 2] = 60;
            f.conf[k] = 1.0f;
            f.motion[k] = 0;
        }
        QImage img(4, 4, QImage::Format_RGB888);
        img.fill(Qt::white);
        scene.images.append(img);
    }
    return scene;
}

QSlider* frameSlider(MultiViewReconSceneStudio& studio) {
    const auto sliders = studio.findChildren<QSlider*>();
    return sliders.isEmpty() ? nullptr : sliders.first();
}

QSlider* budgetSlider(MultiViewReconSceneStudio& studio) {
    // Raw-point units with a capacity-adaptive range (official open()):
    // identified by objectName, not by the old fixed 50..2000 K range.
    return studio.findChild<QSlider*>(QStringLiteral("pi4BudgetSlider"));
}

QCheckBox* followCheckBox(MultiViewReconSceneStudio& studio) {
    for (QCheckBox* b : studio.findChildren<QCheckBox*>()) {
        if (b->text() == QStringLiteral("Follow camera")) return b;
    }
    return nullptr;
}

QString frameLabelText(MultiViewReconSceneStudio& studio) {
    for (QLabel* label : studio.findChildren<QLabel*>()) {
        if (label->text().startsWith(QStringLiteral("Frame "))) {
            return label->text();
        }
    }
    return QString();
}

TEST(MultiViewReconSceneStudioTest, StagingPaintSurvivesPreDbSetScene) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    const MultiViewReconScene::Scene scene = makeScene();
    QString error;
    // The plugin contract: setScene first, addToDB afterwards.
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    EXPECT_TRUE(studio.isEnabled())
            << "the studio must stay enabled before the group enters the DB";
    QSlider* slider = frameSlider(studio);
    ASSERT_NE(slider, nullptr);
    EXPECT_EQ(slider->maximum(), 1);
    EXPECT_TRUE(
            frameLabelText(studio).startsWith(QStringLiteral("Frame 1 / 2")))
            << frameLabelText(studio).toStdString();

    // Registration (the plugin's addToDB) keeps the gate happy: scrubbing
    // through the frames repaints instead of detaching.
    dbRoot.addChild(group);
    slider->setValue(1);
    EXPECT_TRUE(studio.isEnabled());
    EXPECT_TRUE(
            frameLabelText(studio).startsWith(QStringLiteral("Frame 2 / 2")))
            << frameLabelText(studio).toStdString();

    // The gate still owns post-staging deletion: detaching the group from
    // the DB disables the dock instead of painting dangling clouds.
    dbRoot.detachChild(group);
    slider->setValue(0);
    EXPECT_FALSE(studio.isEnabled());
    delete group;
}

// Birth contract: the Frames / Tracks folders ship CHECKED so the official
// incremental build renders in the 3D window during playback - the DB-tree
// checkbox IS the enabled state and the folder alone carries it, while the
// children keep enabled=true. The staging owner unchecks the static merged
// cloud so it cannot occlude the per-frame accumulation.
TEST(MultiViewReconSceneStudioTest, FoldersShipCheckedWithEnabledChildren) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    scene.hasTracks = true;
    MultiViewReconScene::TrackArrays& t = scene.tracks;
    t.queryCount = 1;
    t.frameCount = 2;
    t.queryUv = {0.5f, 0.5f};
    t.queryRgb = {255, 0, 0};
    t.worldXyz = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    t.pixelXy = {0.0f, 0.0f, 1.0f, 1.0f};
    t.visibility = {1.0f, 1.0f};
    t.confidence = {1.0f, 1.0f};
    t.valid = {1, 1};
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    ASSERT_EQ(group->getChildrenNumber(), 2u);
    ccHObject* frameFolder = group->getChild(0);
    ccHObject* trackFolder = group->getChild(1);
    EXPECT_EQ(frameFolder->getName(),
              QStringLiteral("MultiViewRecon_Frames_test"));
    EXPECT_EQ(trackFolder->getName(),
              QStringLiteral("MultiViewRecon_Tracks_test"));
    EXPECT_TRUE(frameFolder->isEnabled());
    EXPECT_TRUE(trackFolder->isEnabled());
    for (ccHObject* folder : {frameFolder, trackFolder}) {
        ASSERT_GT(folder->getChildrenNumber(), 0u);
        for (unsigned i = 0; i < folder->getChildrenNumber(); ++i) {
            EXPECT_TRUE(folder->getChild(i)->isEnabled());
        }
    }
    delete group;
}

// Follow camera goal: eye = c2w translation, forward = +Z column, up = -Y
// column (VtkColmap convention), recomputed on every frame change.
TEST(MultiViewReconSceneStudioTest, FollowCameraGoalFromC2w) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    scene.hasCameras = true;
    // Frame 0: identity pose (the raw Frame default is all-zero).
    for (int k = 0; k < 16; k += 5) scene.frames[0].cameraToWorld[k] = 1.0f;
    // Frame 1: 90 deg about Y (rows [0,0,1],[0,1,0],[-1,0,0]), t=(5,6,7).
    const float c2w[16] = {0, 0, 1, 5, 0, 1, 0, 6, -1, 0, 0, 7, 0, 0, 0, 1};
    std::memcpy(scene.frames[1].cameraToWorld, c2w, sizeof(c2w));
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);

    QCheckBox* follow = followCheckBox(studio);
    ASSERT_NE(follow, nullptr);
    EXPECT_TRUE(follow->isEnabled());
    EXPECT_FALSE(follow->isChecked());  // official default: off

    // Frame 0 keeps the identity pose.
    CCVector3d eye, forward, up;
    ASSERT_TRUE(studio.cameraGoal(&eye, &forward, &up));
    EXPECT_DOUBLE_EQ(eye.x, 0.0);
    EXPECT_DOUBLE_EQ(forward.z, 1.0);
    EXPECT_DOUBLE_EQ(up.y, -1.0);

    frameSlider(studio)->setValue(1);
    ASSERT_TRUE(studio.cameraGoal(&eye, &forward, &up));
    EXPECT_DOUBLE_EQ(eye.x, 5.0);
    EXPECT_DOUBLE_EQ(eye.y, 6.0);
    EXPECT_DOUBLE_EQ(eye.z, 7.0);
    EXPECT_DOUBLE_EQ(forward.x, 1.0);
    EXPECT_DOUBLE_EQ(forward.y, 0.0);
    EXPECT_DOUBLE_EQ(forward.z, 0.0);
    EXPECT_DOUBLE_EQ(up.x, 0.0);
    EXPECT_DOUBLE_EQ(up.y, -1.0);
    EXPECT_DOUBLE_EQ(up.z, 0.0);

    // Enable / disable without a GL display: state flips, no crash.
    studio.setFollowCamera(true);
    EXPECT_TRUE(studio.followCamera());
    studio.setFollowCamera(false);
    EXPECT_FALSE(studio.followCamera());
    delete group;
}

// Pose-less scenes disable follow (official same behaviour).
TEST(MultiViewReconSceneStudioTest, FollowDisabledWithoutCameras) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    QCheckBox* follow = followCheckBox(studio);
    ASSERT_NE(follow, nullptr);
    EXPECT_FALSE(follow->isEnabled());
    studio.setFollowCamera(true);
    EXPECT_FALSE(studio.followCamera());
    CCVector3d eye, forward, up;
    EXPECT_FALSE(studio.cameraGoal(&eye, &forward, &up));
    delete group;
}

// Counters: VISIBLE POINTS follows the confidence gate + progressive
// reveal, FRAMES LOADED = current + 1, and countersChanged fires.
TEST(MultiViewReconSceneStudioTest, CountersTrackConfidenceAndProgressive) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    for (MultiViewReconScene::Frame& f : scene.frames) {
        for (int k = 0; k < 16; k += 2) f.conf[k] = 0.01f;  // below 0.05
    }
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    int counterEvents = 0;
    QObject::connect(&studio, &MultiViewReconSceneStudio::countersChanged,
                     [&counterEvents]() { ++counterEvents; });
    EXPECT_EQ(studio.visiblePoints(), 8);  // frame 0 only, half filtered
    EXPECT_EQ(studio.framesLoaded(), 1);
    frameSlider(studio)->setValue(1);
    EXPECT_EQ(studio.visiblePoints(), 16);
    EXPECT_EQ(studio.framesLoaded(), 2);
    EXPECT_GE(counterEvents, 1);
    delete group;
}

// Budget slider (raw points, range min(50K, capacity)..capacity) caps the
// seeded sample exactly like the official Render budget: 60K confident
// points -> 50K kept at the 50K stop.
TEST(MultiViewReconSceneStudioTest, BudgetSliderCapsSeededSample) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene;
    scene.width = 200;
    scene.height = 150;
    scene.frameCount = 2;
    scene.pointLimit = 30000;
    scene.chunkCount = 1;
    scene.timestamps = {0.0, 0.1};
    scene.frames.resize(2);
    for (int g = 0; g < 2; ++g) {
        MultiViewReconScene::Frame& f = scene.frames[g];
        f.finitePoints = 30000;
        f.xyz.resize(90000);
        f.rgb.resize(90000);
        f.conf.resize(30000);
        f.motion.resize(30000);
        for (int k = 0; k < 30000; ++k) {
            f.xyz[3 * k] = float(k % 200);
            f.xyz[3 * k + 1] = float(k / 200);
            f.xyz[3 * k + 2] = 0.5f;
            f.rgb[3 * k] = 200;
            f.rgb[3 * k + 1] = 120;
            f.rgb[3 * k + 2] = 60;
            f.conf[k] = 1.0f;
            f.motion[k] = 0;
        }
        QImage img(4, 4, QImage::Format_RGB888);
        img.fill(Qt::white);
        scene.images.append(img);
    }
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    frameSlider(studio)->setValue(1);
    // Official open() seeds min(2M, capacity) = 60K here: keeps everything.
    EXPECT_EQ(studio.visiblePoints(), 60000);
    QSlider* budget = budgetSlider(studio);
    ASSERT_NE(budget, nullptr);
    EXPECT_EQ(budget->minimum(), 50000);
    EXPECT_EQ(budget->maximum(), 60000);
    budget->setValue(50000);  // raw points
    emit budget->sliderReleased();
    EXPECT_EQ(studio.visiblePoints(), 50000);
    delete group;
}

// Overlay offscreen smoke: panels are children of the host, the
// geometry syncs on host resize, detach hides them (no GL assertions).
TEST(MultiViewReconSceneStudioTest, OverlayGeometrySmoke) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);

    QWidget host;
    host.resize(800, 600);
    host.show();
    MultiViewReconSceneOverlay overlay(&studio, &host);
    QApplication::processEvents();
    QVector<QFrame*> panels;
    for (QFrame* f : host.findChildren<QFrame*>()) {
        if (f->objectName() == QStringLiteral("multiViewReconPanel")) {
            panels.append(f);
        }
    }
    // Official overlay chrome: pip + timeline + counter only; the one-click
    // toggle lives on the plugin dialog's pi4 page, never in the render
    // window (a persistent button there would obstruct the bubble view).
    ASSERT_EQ(panels.size(), 3);
    for (QFrame* panel : panels) {
        EXPECT_TRUE(panel->isVisible());
        EXPECT_EQ(panel->parentWidget(), &host);
    }
    // Bottom timeline spans the host width minus margins.
    QFrame* timeline = nullptr;
    for (QFrame* panel : panels) {
        if (panel->height() == 100) timeline = panel;
    }
    ASSERT_NE(timeline, nullptr);
    EXPECT_EQ(timeline->width(), 800 - 24);
    EXPECT_EQ(timeline->y(), 600 - 100 - 12);

    host.resize(1000, 700);
    QApplication::processEvents();
    EXPECT_EQ(timeline->width(), 1000 - 24);
    EXPECT_EQ(timeline->y(), 700 - 100 - 12);

    overlay.detach();
    for (QFrame* panel : panels) EXPECT_FALSE(panel->isVisible());
    delete group;
}

// Real-GL stacking proof: the host is the SAME native widget class the 3D
// views use (QVTKOpenGLNativeWidget); the overlay panels must composite
// ABOVE its GL surface (root-window grab pixel probe). xcb + heavy only.
TEST(MultiViewReconSceneStudioTest, OverlayStacksOverNativeGlWidget) {
    if (QGuiApplication::platformName() != QStringLiteral("xcb") ||
        !qEnvironmentVariableIsSet("CLOUDVIEWER_TEST_RUN_HEAVY")) {
        GTEST_SKIP() << "needs xcb + CLOUDVIEWER_TEST_RUN_HEAVY (real GL)";
    }
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);

    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    QVTKOpenGLNativeWidget host;
    host.resize(800, 600);
    vtkNew<vtkGenericOpenGLRenderWindow> rw;
    rw->SetMultiSamples(0);
    host.setRenderWindow(rw);
    vtkNew<vtkRenderer> ren;
    ren->SetBackground(0.10, 0.45, 0.85);
    rw->AddRenderer(ren);
    vtkNew<vtkSphereSource> sphere;
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputConnection(sphere->GetOutputPort());
    vtkNew<vtkActor> actor;
    actor->SetMapper(mapper);
    ren->AddActor(actor);
    ren->ResetCamera();
    host.show();
    rw->Render();
    QApplication::processEvents();

    MultiViewReconSceneOverlay overlay(&studio, &host);
    QApplication::processEvents();
    rw->Render();
    QApplication::processEvents();

    QFrame* pip = nullptr;
    for (QFrame* f : host.findChildren<QFrame*>()) {
        if (f->objectName() == QStringLiteral("multiViewReconPanel") &&
            f->width() == 320) {
            pip = f;
        }
    }
    ASSERT_NE(pip, nullptr);
    ASSERT_TRUE(pip->isVisible());
    // Probe inside the PiP panel (top-right corner, away from the title
    // text) and in the open GL area: the panel must win the stacking.
    const QPoint panelProbe = pip->mapToGlobal(QPoint(pip->width() - 10, 6));
    const QPoint glProbe = host.mapToGlobal(QPoint(200, 150));
    const QImage shot =
            QGuiApplication::primaryScreen()->grabWindow(0).toImage();
    ASSERT_FALSE(shot.isNull());
    const QColor panel = shot.pixelColor(panelProbe);
    EXPECT_LT(std::abs(panel.red() - 12), 30) << panel.name().toStdString();
    EXPECT_LT(std::abs(panel.green() - 16), 30);
    EXPECT_LT(std::abs(panel.blue() - 24), 30);
    const QColor gl = shot.pixelColor(glProbe);
    EXPECT_GT(gl.blue(), gl.red()) << gl.name().toStdString();
    overlay.detach();
    delete group;
}

// One-click chrome: the studio owns the visibility state and the toggle
// button lives on the plugin dialog's pi4 page. Hiding drops the dock + the
// three Pi4 panels (playback keeps running); the render window itself never
// carries a persistent button, so the bubble view stays unobstructed.
TEST(MultiViewReconSceneStudioTest, ChromeToggleHidesDockAndPanels) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    QWidget host;
    host.resize(800, 600);
    host.show();
    MultiViewReconSceneOverlay overlay(&studio, &host);
    studio.show();
    QApplication::processEvents();

    EXPECT_EQ(host.findChild<QPushButton*>(QStringLiteral("pi4ChromeToggle")),
              nullptr);  // no persistent button in the render window
    int emissions = 0;
    QObject::connect(&studio, &MultiViewReconSceneStudio::chromeChanged,
                     [&emissions](bool) { ++emissions; });
    EXPECT_TRUE(studio.chromeVisible());
    EXPECT_TRUE(studio.isVisible());

    studio.setChromeVisible(false);
    QApplication::processEvents();
    EXPECT_FALSE(studio.chromeVisible());
    EXPECT_FALSE(studio.isVisible());
    EXPECT_EQ(emissions, 1);  // the dialog toggle syncs off this signal
    int panels = 0;
    int hiddenPanels = 0;
    for (QFrame* f : host.findChildren<QFrame*>()) {
        if (f->objectName() == QStringLiteral("multiViewReconPanel")) {
            ++panels;
            if (!f->isVisible()) ++hiddenPanels;
        }
    }
    EXPECT_EQ(panels, 3);        // pip + timeline + counter, nothing else
    EXPECT_EQ(hiddenPanels, 3);  // every panel hidden, no leftover chrome

    studio.setChromeVisible(true);
    QApplication::processEvents();
    EXPECT_TRUE(studio.chromeVisible());
    EXPECT_TRUE(studio.isVisible());
    EXPECT_EQ(emissions, 2);
    overlay.detach();
    delete group;
}

// Official playback (app.js tick): reaching the last frame STOPS playback
// (no wrap); pressing Play again restarts from frame 0 (togglePlayback).
TEST(MultiViewReconSceneStudioTest, PlaybackStopsAtLastFrameAndRestarts) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    EXPECT_EQ(studio.currentFrame(), 0);
    EXPECT_EQ(studio.visiblePoints(), 16);  // frame 0 only (progressive)
    studio.setPlaying(true);
    // Drive the private tick slot directly: no event loop runs between the
    // calls, so the single-shot timer cannot fire and the stop is
    // deterministic.
    QMetaObject::invokeMethod(&studio, "tick", Qt::DirectConnection);
    EXPECT_EQ(studio.currentFrame(), 1);
    EXPECT_EQ(studio.visiblePoints(), 32);  // both frames accumulated
    EXPECT_FALSE(studio.isPlaying());       // last frame: playback stopped
    QMetaObject::invokeMethod(&studio, "tick", Qt::DirectConnection);
    EXPECT_EQ(studio.currentFrame(), 1);  // stopped: no wrap, no motion
    EXPECT_EQ(studio.visiblePoints(), 32);
    studio.setPlaying(true);  // official togglePlayback restarts from 0
    EXPECT_EQ(studio.currentFrame(), 0);
    EXPECT_EQ(studio.visiblePoints(), 16);
    studio.setPlaying(false);
    delete group;
}

// VTK redraw gate: drawPointCloud only uploads when isRedraw() is set, and
// ccHObject::draw clears the flag after every pass. Every pool rewrite must
// re-arm it, otherwise the dynamic person stays frozen at its first-frame
// position during playback (the reported red-arrow symptom).
TEST(MultiViewReconSceneStudioTest, PoolRewriteRearmsRedrawFlag) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    scene.hasMotionMask = true;
    for (MultiViewReconScene::Frame& f : scene.frames) {
        for (int k = 0; k < 16; ++k) f.motion[k] = k % 2;  // bit0: dynamic
    }
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    ccHObject* frameFolder = group->getChild(0);
    ccPointCloud* frame1 = nullptr;
    ccPointCloud* motionCurrent = nullptr;
    for (unsigned i = 0; i < frameFolder->getChildrenNumber(); ++i) {
        auto* cloud = dynamic_cast<ccPointCloud*>(frameFolder->getChild(i));
        if (cloud == nullptr) continue;
        if (cloud->getName() ==
            QStringLiteral("MultiViewRecon_Frame_000001_test")) {
            frame1 = cloud;
        } else if (cloud->getName() ==
                   QStringLiteral("MultiViewRecon_MotionCurrent_test")) {
            motionCurrent = cloud;
        }
    }
    ASSERT_NE(frame1, nullptr);
    ASSERT_NE(motionCurrent, nullptr);
    // No draw pass runs in the unit environment: clear the birth flags by
    // hand to simulate a completed render before the frame advance.
    frame1->setRedraw(false);
    motionCurrent->setRedraw(false);
    frameSlider(studio)->setValue(1);
    EXPECT_TRUE(frame1->isRedraw())
            << "the refilled frame cloud must re-arm the VTK upload gate";
    EXPECT_TRUE(motionCurrent->isRedraw())
            << "the rewritten motion-current pool must re-arm the gate";
    delete group;
}

// Official scrub contract (app.js beginScrub / endScrub): dragging the
// timeline pauses playback, releasing resumes it only if it was running.
TEST(MultiViewReconSceneStudioTest, ScrubPausesAndResumesPlayback) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    studio.setPlaying(true);
    studio.beginScrub();
    EXPECT_FALSE(studio.isPlaying());
    studio.endScrub();
    EXPECT_TRUE(studio.isPlaying());
    // A scrub that starts while paused must not auto-start playback.
    studio.setPlaying(false);
    studio.beginScrub();
    studio.endScrub();
    EXPECT_FALSE(studio.isPlaying());
    delete group;
}

// Official shader emphasis is size as well as colour: the highlighted
// current frame draws x1.6 bigger (2 px -> 3 px), the others stay at 2 px.
TEST(MultiViewReconSceneStudioTest, HighlightEmphasizesCurrentFrameSize) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    ccHObject* frameFolder = group->getChild(0);
    auto* cloud0 = dynamic_cast<ccPointCloud*>(frameFolder->getChild(0));
    auto* cloud1 = dynamic_cast<ccPointCloud*>(frameFolder->getChild(1));
    ASSERT_NE(cloud0, nullptr);
    ASSERT_NE(cloud1, nullptr);
    EXPECT_EQ(cloud0->getPointSize(), 3);  // current frame: 2 x 1.6
    EXPECT_EQ(cloud1->getPointSize(), 2);
    frameSlider(studio)->setValue(1);
    EXPECT_EQ(cloud0->getPointSize(), 2);
    EXPECT_EQ(cloud1->getPointSize(), 3);
    QCheckBox* highlight = nullptr;
    for (QCheckBox* b : studio.findChildren<QCheckBox*>()) {
        if (b->text() == QStringLiteral("Highlight current frame")) {
            highlight = b;
        }
    }
    ASSERT_NE(highlight, nullptr);
    highlight->setChecked(false);
    EXPECT_EQ(cloud0->getPointSize(), 2);
    EXPECT_EQ(cloud1->getPointSize(), 2);
    delete group;
}

// Official CameraLayer: the followed frame's frustum hides while follow is
// on, reappears when the current frame moves on, and everything shows when
// follow is off.
TEST(MultiViewReconSceneStudioTest, CameraLayerHidesFollowedCamera) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    scene.hasCameras = true;
    scene.sourceFrameIndices = {0, 1};
    for (MultiViewReconScene::Frame& f : scene.frames) {
        for (int k = 0; k < 16; k += 5) f.cameraToWorld[k] = 1.0f;
    }
    auto* camFolder = new ccHObject(QStringLiteral("cams"));
    ccCameraSensor* sensors[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) {
        sensors[i] = new ccCameraSensor();
        sensors[i]->setMetaData(QStringLiteral("MultiViewRecon/View"),
                                static_cast<qlonglong>(i + 1));
        camFolder->addChild(sensors[i]);
    }
    group->addChild(camFolder);
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), camFolder, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    EXPECT_TRUE(sensors[0]->isVisible());
    EXPECT_TRUE(sensors[1]->isVisible());
    studio.setFollowCamera(true);
    EXPECT_FALSE(sensors[0]->isVisible());  // frame 0 is followed
    EXPECT_TRUE(sensors[1]->isVisible());
    frameSlider(studio)->setValue(1);
    EXPECT_TRUE(sensors[0]->isVisible());
    EXPECT_FALSE(sensors[1]->isVisible());  // frame 1 is followed now
    studio.setFollowCamera(false);
    EXPECT_TRUE(sensors[0]->isVisible());
    EXPECT_TRUE(sensors[1]->isVisible());
    delete group;
}

QAction* sceneCommand(MultiViewReconSceneStudio& studio, const QString& id) {
    return studio.findChild<QAction*>(QStringLiteral("pi4Scene/") + id);
}

// Official CameraLayer.update(): scale = min(.025, max(0, depth) * .008).
TEST(MultiViewReconSceneStudioTest, FrustumWorldScaleMatchesOfficial) {
    EXPECT_DOUBLE_EQ(MultiViewReconSceneStudio::frustumWorldScale(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(MultiViewReconSceneStudio::frustumWorldScale(0.0), 0.0);
    EXPECT_DOUBLE_EQ(MultiViewReconSceneStudio::frustumWorldScale(1.0), 0.008);
    EXPECT_DOUBLE_EQ(MultiViewReconSceneStudio::frustumWorldScale(3.125),
                     0.025);
    EXPECT_DOUBLE_EQ(MultiViewReconSceneStudio::frustumWorldScale(10.0), 0.025);
}

// The official window shortcuts live in the central ecvKeySequences
// registry (shortcut settings + conflict arbitration), enabled only while
// a scene is staged.
TEST(MultiViewReconSceneStudioTest, SceneCommandsJoinCentralRegistry) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    const QStringList ids = {
            QStringLiteral("play-pause"), QStringLiteral("step-back"),
            QStringLiteral("step-forward"), QStringLiteral("fit"),
            QStringLiteral("reset-fit")};
    const QList<QKeySequence> keys = {
            QKeySequence(Qt::Key_Space), QKeySequence(Qt::Key_Left),
            QKeySequence(Qt::Key_Right),
            QKeySequence(Qt::ShiftModifier | Qt::Key_F),
            QKeySequence(Qt::Key_R)};
    auto& registry = ecvKeySequences::instance();
    for (int i = 0; i < ids.size(); ++i) {
        QAction* action = sceneCommand(studio, ids[i]);
        ASSERT_NE(action, nullptr);
        EXPECT_EQ(action->shortcut(), keys[i]);
        EXPECT_FALSE(action->isEnabled());
        const QString rid =
                QStringLiteral(
                        "plugin/cvcorp.cloudviewer.plugin.qMultiViewRecon/"
                        "scene/") +
                ids[i];
        bool found = false;
        for (const auto& cmd : registry.commands()) {
            if (cmd.id != rid) continue;
            found = true;
            EXPECT_TRUE(cmd.actions.contains(action));
        }
        EXPECT_TRUE(found) << rid.toStdString();
    }
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    for (const QString& id : ids) {
        EXPECT_TRUE(sceneCommand(studio, id)->isEnabled());
    }
    studio.reset();
    for (const QString& id : ids) {
        EXPECT_FALSE(sceneCommand(studio, id)->isEnabled());
    }
    delete group;
}

TEST(MultiViewReconSceneStudioTest, SpaceCommandTogglesPlayback) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    QAction* space = sceneCommand(studio, "play-pause");
    ASSERT_NE(space, nullptr);
    space->trigger();
    EXPECT_TRUE(studio.isPlaying());
    space->trigger();
    EXPECT_FALSE(studio.isPlaying());
    delete group;
}

// Official ArrowLeft / ArrowRight: stopPlayback + enterCamera + clamped step.
TEST(MultiViewReconSceneStudioTest, ArrowCommandsPauseStepAndClamp) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    studio.setPlaying(true);
    sceneCommand(studio, "step-forward")->trigger();
    EXPECT_FALSE(studio.isPlaying());
    EXPECT_EQ(studio.currentFrame(), 1);
    sceneCommand(studio, "step-forward")->trigger();
    EXPECT_EQ(studio.currentFrame(), 1);
    sceneCommand(studio, "step-back")->trigger();
    EXPECT_EQ(studio.currentFrame(), 0);
    sceneCommand(studio, "step-back")->trigger();
    EXPECT_EQ(studio.currentFrame(), 0);
    delete group;
}

// Official keydown guard: focused input widgets keep the key.
TEST(MultiViewReconSceneStudioTest, ShortcutInputGuardKeepsKeysInInputs) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    QLineEdit input;
    input.show();
    input.activateWindow();
    input.setFocus(Qt::OtherFocusReason);
    ASSERT_TRUE(cloudviewer::tests::waitForWindowActive(&input));
    ASSERT_EQ(QApplication::focusWidget(), &input);
    sceneCommand(studio, "play-pause")->trigger();
    EXPECT_FALSE(studio.isPlaying());
    input.clearFocus();
    sceneCommand(studio, "play-pause")->trigger();
    EXPECT_TRUE(studio.isPlaying());
    delete group;
}

// Official trail fade is per-vertex ALPHA (dynamic-tracks.js vOpacity):
// the vertex RGBA of the polyline's associated cloud carries the recency
// ramp exactly, and the base color is no longer dimmed.
TEST(MultiViewReconSceneStudioTest, TrailVerticesCarryPerVertexAlpha) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    scene.hasTracks = true;
    MultiViewReconScene::TrackArrays& t = scene.tracks;
    t.queryCount = 1;
    t.frameCount = 2;
    t.queryUv = {0.5f, 0.5f};
    t.queryRgb = {255, 0, 0};
    t.worldXyz = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    t.pixelXy = {0.0f, 0.0f, 1.0f, 1.0f};
    t.visibility = {1.0f, 1.0f};
    t.confidence = {1.0f, 1.0f};
    t.valid = {1, 1};
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    // Frame 0 has single-frame trail runs (<2 vertices): the polyline pool
    // only materializes once a two-frame segment exists.
    studio.setCurrent(1);
    ccHObject* trackFolder = group->getChild(1);
    ccPolyline* poly = nullptr;
    for (unsigned i = 0; i < trackFolder->getChildrenNumber(); ++i) {
        poly = ccHObjectCaster::ToPolyline(trackFolder->getChild(i));
        if (poly != nullptr) break;
    }
    ASSERT_NE(poly, nullptr);
    auto* verts = dynamic_cast<ccPointCloud*>(poly->getAssociatedCloud());
    ASSERT_NE(verts, nullptr);
    ASSERT_TRUE(verts->hasColors());
    ASSERT_EQ(verts->size(), 2u);
    // Newest vertex: age 0 -> alpha = 255 * .8 = 204.
    EXPECT_EQ(verts->getPointColorAlpha(1), 204);
    // Older vertex: age .1 over the official 1.5 s tail -> .15 + .85 *
    // .933333 = .943333 -> 255 * .8 * .943333 = 192.4 -> 192.
    EXPECT_EQ(verts->getPointColorAlpha(0), 192);
    // Base color stays the palette color (no brightness dimming): the
    // vertex RGB equals the polyline's uniform fallback color exactly.
    const ecvColor::Rgb base = poly->getColor();
    EXPECT_EQ(verts->getPointColor(0).r, base.r);
    EXPECT_EQ(verts->getPointColor(0).g, base.g);
    EXPECT_EQ(verts->getPointColor(0).b, base.b);
    QCheckBox* full = nullptr;
    for (QCheckBox* b : studio.findChildren<QCheckBox*>()) {
        if (b->text() == QStringLiteral("Full trajectories")) full = b;
    }
    ASSERT_NE(full, nullptr);
    full->setChecked(true);
    EXPECT_EQ(verts->getPointColorAlpha(0), 204);
    EXPECT_EQ(verts->getPointColorAlpha(1), 204);
    delete group;
}

// Birth contract: the exported camera folder ships UNCHECKED (disabled)
// while its children keep enabled=true - the folder alone carries the
// state, and the studio's "Camera views" switch (born unchecked) is its
// live owner.
TEST(MultiViewReconSceneStudioTest, CameraFolderShipsDisabledAndToggleOwnsIt) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    MultiViewReconScene::Scene scene = makeScene();
    scene.hasCameras = true;
    for (MultiViewReconScene::Frame& f : scene.frames) {
        for (int k = 0; k < 16; k += 5) f.cameraToWorld[k] = 1.0f;
    }
    auto* camFolder = new ccHObject(QStringLiteral("cams"));
    auto* sensor = new ccCameraSensor();
    sensor->setMetaData(QStringLiteral("MultiViewRecon/View"),
                        static_cast<qlonglong>(1));
    camFolder->addChild(sensor);
    group->addChild(camFolder);
    QString error;
    ASSERT_TRUE(studio.setScene(scene, group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), camFolder, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    EXPECT_FALSE(camFolder->isEnabled());
    EXPECT_TRUE(sensor->isEnabled());
    QCheckBox* cameraViews = nullptr;
    for (QCheckBox* b : studio.findChildren<QCheckBox*>()) {
        if (b->text() == QStringLiteral("Camera views")) cameraViews = b;
    }
    ASSERT_NE(cameraViews, nullptr);
    EXPECT_FALSE(cameraViews->isChecked());
    cameraViews->setChecked(true);
    EXPECT_TRUE(camFolder->isEnabled());
    cameraViews->setChecked(false);
    EXPECT_FALSE(camFolder->isEnabled());
    delete group;
}

// Official Render budget presentation: the dock row is titled "Render
// budget" with the upstream tooltip, and the dock carries NO second video
// stream surface - the render-window overlay PiP is the single stream view.
TEST(MultiViewReconSceneStudioTest, RenderBudgetPresentationAndSingleStream) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    QSlider* budget = budgetSlider(studio);
    ASSERT_NE(budget, nullptr);
    EXPECT_TRUE(budget->toolTip().contains(
            QStringLiteral("randomly sampled without replacement")));
    bool budgetLabel = false;
    for (QLabel* label : studio.findChildren<QLabel*>()) {
        if (label->text() == QStringLiteral("Render budget"))
            budgetLabel = true;
    }
    EXPECT_TRUE(budgetLabel);
    for (QGroupBox* box : studio.findChildren<QGroupBox*>()) {
        EXPECT_NE(box->title(), QStringLiteral("Camera stream"))
                << "the overlay PiP is the single video-stream surface";
    }
    delete group;
}

// Ownership: the overlay controller is a child of the studio (its lifetime
// owner) while the panels are children of the GL host; destroying
// the overlay must remove every panel from the host so studio teardown /
// one-click chrome off leaves no dangling chrome behind.
TEST(MultiViewReconSceneStudioTest, OverlayTeardownRemovesHostPanels) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);
    QWidget host;
    host.resize(800, 600);
    host.show();
    auto* overlay = new MultiViewReconSceneOverlay(&studio, &host);
    QApplication::processEvents();
    EXPECT_EQ(overlay->parent(), static_cast<QObject*>(&studio));
    auto countPanels = [&host]() {
        int n = 0;
        for (QFrame* f : host.findChildren<QFrame*>()) {
            if (f->objectName() == QStringLiteral("multiViewReconPanel")) ++n;
        }
        return n;
    };
    ASSERT_EQ(countPanels(), 3);
    delete overlay;
    EXPECT_EQ(countPanels(), 0);
    delete group;
}

// The 3D view host can die while the studio lives (closing a view window):
// its panel children die with it, so re-hosting onto the next view
// must REBUILD the chrome instead of reparenting dangling panels.
TEST(MultiViewReconSceneStudioTest, OverlayRebuildsChromeAfterHostDies) {
    NiceMock<MainAppInterfaceMock> app;
    ccHObject dbRoot(QStringLiteral("dbRoot"));
    ON_CALL(app, dbRootObject()).WillByDefault(Return(&dbRoot));
    MultiViewReconSceneStudio studio(&app, nullptr);
    ccHObject* group = new ccHObject(QStringLiteral("runGroup"));
    QString error;
    ASSERT_TRUE(studio.setScene(makeScene(), group, QStringLiteral("test"),
                                CCVector3d(0, 0, 0), nullptr, &error))
            << error.toStdString();
    dbRoot.addChild(group);

    auto countPanels = [](QWidget* host) {
        int n = 0;
        for (QFrame* f : host->findChildren<QFrame*>()) {
            if (f->objectName() == QStringLiteral("multiViewReconPanel")) ++n;
        }
        return n;
    };

    auto* host = new QWidget;
    host->resize(800, 600);
    host->show();
    MultiViewReconSceneOverlay overlay(&studio, host);
    QApplication::processEvents();
    ASSERT_EQ(countPanels(host), 3);

    delete host;  // the view window closes: the panels die with it
    QApplication::processEvents();

    QWidget nextHost;
    nextHost.resize(640, 480);
    nextHost.show();
    QApplication::processEvents();
    overlay.rehost(&nextHost);
    QApplication::processEvents();
    EXPECT_EQ(countPanels(&nextHost), 3);
    // Every refresh slot must now run against the rebuilt widgets.
    studio.setCurrent(1);
    studio.setPlaying(false);
    QApplication::processEvents();
    EXPECT_GT(nextHost.findChildren<QLabel*>().size(), 3);  // thumbnails back

    overlay.detach();
    delete group;
}

// One pi4 UI switch, two entry points: the action published on the dock for
// the main-window toolbar popup menu and the dock's own title-bar close must
// drive the same chrome state (dock + render-window panels).
TEST(MultiViewReconSceneStudioTest, Pi4UiActionAndDockCloseShareOneState) {
    NiceMock<MainAppInterfaceMock> app;
    MultiViewReconSceneStudio studio(&app, nullptr);
    QAction* action = studio.pi4UiAction();
    ASSERT_NE(action, nullptr);
    EXPECT_TRUE(action->isCheckable());
    // Published through the generic property MainWindow::createPopupMenu reads.
    EXPECT_EQ(studio.property("acvPopupMenuAction").value<QAction*>(), action);
    EXPECT_TRUE(action->isChecked());

    action->setChecked(false);  // popup-menu entry
    QApplication::processEvents();
    EXPECT_FALSE(studio.chromeVisible());
    EXPECT_FALSE(action->isChecked());

    studio.show();  // dock back on (title bar or popup menu)
    QApplication::processEvents();
    EXPECT_TRUE(studio.chromeVisible());
    EXPECT_TRUE(action->isChecked());

    studio.close();  // dock X
    QApplication::processEvents();
    EXPECT_FALSE(studio.chromeVisible());
    EXPECT_FALSE(action->isChecked());
}

TEST(MultiViewReconLoopStudioLogic,
     AppendSemanticsPreserveOldPassesAndRelabelStop) {
    MultiViewReconResult original;
    original.viewCount = 2;
    original.denseWidth = 4;
    original.denseHeight = 4;
    original.loopMaxSteps = 3;
    original.loopExecutedSteps = 3;
    original.loopStopStep = 3;
    original.loopSignals = {0.5f, 0.25f};
    QImage red(4, 4, QImage::Format_RGB888);
    red.fill(qRgb(255, 0, 0));
    original.loopImages << red << red;
    for (int step = 1; step <= 3; ++step) {
        MultiViewReconLoopPass pass;
        pass.step = step;
        pass.isStop = step == 3;
        pass.previewPoints = {float(step), 0.0f, 0.0f};
        pass.previewCount = 1;
        original.loopPasses.append(pass);
    }
    MultiViewReconResult delta;
    delta.loopMaxSteps = 4;
    delta.loopExecutedSteps = 4;
    delta.loopStopStep = 4;
    delta.loopSignals = {0.5f, 0.25f, 0.125f};
    MultiViewReconLoopPass duplicate;
    duplicate.step = 3;
    duplicate.previewPoints = {33.0f, 0.0f, 0.0f};
    duplicate.previewCount = 1;
    MultiViewReconLoopPass added;
    added.step = 4;
    added.isStop = true;
    added.previewPoints = {4.0f, 0.0f, 0.0f};
    added.previewCount = 1;
    delta.loopPasses << duplicate << added;

    MultiViewReconResult merged = original;
    ASSERT_TRUE(MultiViewReconLoopMerge::appendLoopResult(&merged, delta));
    ASSERT_EQ(merged.loopPasses.size(), 4);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(merged.loopPasses[i].step, i + 1);
    }
    // The old K3 record is kept (the delta's duplicate step 3 is ignored).
    EXPECT_FLOAT_EQ(merged.loopPasses[2].previewPoints[0], 3.0f);
    EXPECT_FALSE(merged.loopPasses[2].isStop);
    EXPECT_TRUE(merged.loopPasses[3].isStop);
    EXPECT_FLOAT_EQ(merged.loopPasses[3].previewPoints[0], 4.0f);
    EXPECT_EQ(merged.loopStopStep, 4);
    EXPECT_EQ(merged.loopExecutedSteps, 4);
    EXPECT_EQ(merged.loopMaxSteps, 4);
    ASSERT_EQ(merged.loopSignals.size(), 3);
    EXPECT_FLOAT_EQ(merged.loopSignals[2], 0.125f);
    EXPECT_EQ(merged.loopImages.size(), 2);
}

TEST(MultiViewReconLoopStudioLogic, SharedLoopDefaultsAndSignalFormatting) {
    using namespace MultiViewReconLoopState;
    EXPECT_EQ(kDefaultLoopMaxSteps, 32);
    EXPECT_DOUBLE_EQ(kDefaultLoopCutoff, 0.2);
    EXPECT_EQ(kDefaultLoopPatience, 1);
    EXPECT_TRUE(kDefaultLoopDecodeAll);
    EXPECT_EQ(MultiViewReconLoopResume().loopDecodeAll,
              kDefaultLoopDecodeAll);
    EXPECT_DOUBLE_EQ(kNoLoopSignalRmse, -1.0);
    EXPECT_FALSE(hasLoopSignal(kNoLoopSignalRmse));
    EXPECT_FALSE(hasLoopSignal(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_FALSE(hasLoopSignal(std::numeric_limits<double>::infinity()));
    EXPECT_TRUE(hasLoopSignal(0.0));
    EXPECT_TRUE(hasLoopSignal(0.2444721));
    EXPECT_EQ(formatLoopSignal(kNoLoopSignalRmse), QStringLiteral("n/a"));
    EXPECT_EQ(formatLoopSignal(std::numeric_limits<double>::quiet_NaN()),
              QStringLiteral("n/a"));
    EXPECT_EQ(formatLoopSignal(0.2444721, 7),
              QStringLiteral("0.2444721"));
    EXPECT_EQ(formatLoopSignal(0.2444721, 4),
              QStringLiteral("0.2445"));
}

TEST(MultiViewReconLoopStudioLogic, StateFallbackModesAndMetadataValidation) {
    using namespace MultiViewReconLoopState;
    EXPECT_EQ(chooseContinueMode(4, true, true), ContinueMode::ResumeState);
    EXPECT_EQ(chooseContinueMode(8, true, false), ContinueMode::ResumeState);
    EXPECT_EQ(chooseContinueMode(4, false, true),
              ContinueMode::RebuildStateThenResume);
    EXPECT_EQ(chooseContinueMode(4, false, false), ContinueMode::FullRerun);
    EXPECT_EQ(chooseContinueMode(9, true, true), ContinueMode::FullRerun);

    StateMetadata expected;
    expected.modelDigest = QString(64, QLatin1Char('a'));
    expected.inputDigest = QString(64, QLatin1Char('b'));
    expected.viewCount = 3;
    expected.height = 336;
    expected.width = 512;
    expected.accelerate = QStringLiteral("balanced");
    expected.memoryPreset = QStringLiteral("on");
    expected.numGpus = 2;
    expected.cutoff = 0.2;
    expected.patience = 1;
    QString reason;
    StateMetadata cached = expected;
    EXPECT_TRUE(metadataMatches(expected, cached, &reason));
    cached = expected;
    cached.modelDigest = QString(64, QLatin1Char('c'));
    EXPECT_FALSE(metadataMatches(expected, cached, &reason));
    EXPECT_FALSE(reason.isEmpty());
    cached = expected;
    cached.inputDigest = QString(64, QLatin1Char('d'));
    EXPECT_FALSE(metadataMatches(expected, cached, &reason));
    cached = expected;
    cached.width = 513;
    EXPECT_FALSE(metadataMatches(expected, cached, &reason));
    cached = expected;
    cached.numGpus = 1;
    EXPECT_FALSE(metadataMatches(expected, cached, &reason));
    cached = expected;
    cached.memoryPreset = QStringLiteral("off");
    EXPECT_FALSE(metadataMatches(expected, cached, &reason));
    cached = expected;
    cached.f32Accuracy = !expected.f32Accuracy;
    EXPECT_FALSE(metadataMatches(expected, cached, &reason));

    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    const QString sidecar = temp.filePath(QStringLiteral("state.json"));
    reason.clear();
    EXPECT_TRUE(writeMetadataAtomic(sidecar, expected, &reason));
    StateMetadata loaded;
    EXPECT_TRUE(readMetadata(sidecar, &loaded, &reason));
    EXPECT_TRUE(metadataMatches(expected, loaded, &reason));

    const QVector<int> previous = {1, 2, 3};
    const std::vector<int> requested = {1, 2, 3, 4};
    EXPECT_EQ(continuationDecodeSteps(false, 4, previous, requested, 4),
              std::vector<int>({4}));
    EXPECT_EQ(continuationDecodeSteps(true, 4, previous, {}, 4),
              std::vector<int>({4}));
    EXPECT_EQ(continuationDecodeSteps(true, 4, previous, {}, 6),
              std::vector<int>({4, 5, 6}));

    QImage first(4, 4, QImage::Format_RGB888);
    first.fill(qRgb(10, 20, 30));
    QVector<QImage> images;
    images << first;
    const QString digest = inputDigest(images, 4, 4);
    EXPECT_FALSE(digest.isEmpty());
    EXPECT_EQ(digest, inputDigest(images, 4, 4));
    EXPECT_TRUE(inputDigest(images, 5, 4).isEmpty());
    first.setPixel(0, 0, qRgb(200, 20, 30));
    images[0] = first;
    EXPECT_NE(digest, inputDigest(images, 4, 4));
}

TEST(MultiViewReconLoopStudioLogic, AutoSaveDirectoryValidityAndAtomicWrite) {
    using namespace MultiViewReconLoopState;
    QTemporaryDir temp;
    ASSERT_TRUE(temp.isValid());
    QString reason;
    EXPECT_TRUE(autoSaveDirectoryValid(temp.path(), &reason));
    EXPECT_FALSE(autoSaveDirectoryValid(QString(), &reason));
    EXPECT_FALSE(reason.isEmpty());
    const QString filePath = temp.filePath(QStringLiteral("plain.txt"));
    {
        QFile file(filePath);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        file.write("x");
    }
    EXPECT_FALSE(autoSaveDirectoryValid(filePath, &reason));
    EXPECT_FALSE(autoSaveDirectoryValid(
            temp.filePath(QStringLiteral("missing/sub")), &reason));

    QString error;
    const QString target = temp.filePath(QStringLiteral("atomic.txt"));
    EXPECT_TRUE(writeBytesAtomic(target, QByteArray("first"), &error));
    EXPECT_TRUE(writeBytesAtomic(target, QByteArray("second"), &error));
    {
        QFile file(target);
        ASSERT_TRUE(file.open(QIODevice::ReadOnly));
        EXPECT_EQ(file.readAll(), QByteArray("second"));
    }
    const QString staged = target + QStringLiteral(".tmp");
    {
        QFile file(staged);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        file.write("third");
    }
    EXPECT_TRUE(replaceFileAtomic(staged, target, &error));
    {
        QFile file(target);
        ASSERT_TRUE(file.open(QIODevice::ReadOnly));
        EXPECT_EQ(file.readAll(), QByteArray("third"));
    }
}

TEST(MultiViewReconLoopStudioLogic, OverwritePromptTriggerConditions) {
    using MultiViewReconLoopState::isSameModelRun;
    using MultiViewReconLoopState::needsOverwritePrompt;
    EXPECT_FALSE(needsOverwritePrompt(false, false, false));
    EXPECT_FALSE(needsOverwritePrompt(false, true, true));
    EXPECT_TRUE(needsOverwritePrompt(true, false, false));
    EXPECT_FALSE(needsOverwritePrompt(true, true, false));
    EXPECT_FALSE(needsOverwritePrompt(true, false, true));
    // Same model re-run uses the inline prompt; switching model/checkpoint
    // bypasses it so a new inference is never blocked on exporting.
    EXPECT_TRUE(isSameModelRun(
            QStringLiteral("loopmap-q8_0.gguf"), QStringLiteral("loopmap"),
            QStringLiteral("loopmap-q8_0.gguf"), QStringLiteral("loopmap")));
    EXPECT_FALSE(isSameModelRun(QStringLiteral("loopmap-q8_0.gguf"),
                                QStringLiteral("loopmap"),
                                QStringLiteral("vggt-omega-1b-512-q8_0.gguf"),
                                QStringLiteral("vggt-omega-1b-512")));
    EXPECT_FALSE(
            isSameModelRun(QStringLiteral("m.gguf"), QStringLiteral("loopmap"),
                           QStringLiteral("m.gguf"), QStringLiteral("moge2")));
    EXPECT_TRUE(isSameModelRun(QStringLiteral("m.gguf"), QString(),
                               QStringLiteral("m.gguf"),
                               QStringLiteral("loopmap")));
}

}  // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
