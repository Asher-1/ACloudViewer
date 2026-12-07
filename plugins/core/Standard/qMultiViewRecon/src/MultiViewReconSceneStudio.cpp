// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconSceneStudio.h"

#include <Shortcuts/ecvKeySequences.h>
#include <ecvCameraSensor.h>
#include <ecvCameraSensorDisplayUtils.h>
#include <ecvDisplayTools.h>
#include <ecvGenericGLDisplay.h>
#include <ecvHObjectCaster.h>
#include <ecvMainAppInterface.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvRedrawScope.h>
#include <ecvViewManager.h>
#include <ecvViewportParameters.h>

#include <QAbstractButton>
#include <QAbstractSpinBox>
#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QSlider>
#include <QTextEdit>
#include <QVBoxLayout>
#include <QVariant>
#include <algorithm>
#include <cmath>
#include <functional>

#include "MultiViewReconSceneExport.h"
#include "MultiViewReconSceneOverlay.h"

namespace {

using namespace MultiViewReconScene;

constexpr int kMotionScopeCurrent = 0;
constexpr int kMotionScopeCurrentOnly = 1;
constexpr int kMotionScopeAll = 2;
constexpr int kMotionScopeHidden = 3;

QString secondsLabel(double v) {
    return QStringLiteral("%1 s").arg(v, 0, 'f', 2);
}

QString budgetLabel(int points) {
    // Official formatPoints (app.js): 2 decimals M, 1 decimal K when mixed.
    if (points >= 1000000)
        return QStringLiteral("%1M").arg(points / 1000000.0, 0, 'f', 2);
    if (points >= 1000)
        return QStringLiteral("%1K").arg(points / 1000.0, 0, 'f',
                                         points % 1000 ? 1 : 0);
    return QString::number(points);
}

/** Quaternion slerp (w,x,y,z), shortest arc, normalized output - the
 *  official SmoothCameraFollower rotation blend. */
void slerpQuat(double* out, const double* a, const double* b, double t) {
    double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    double bb[4] = {b[0], b[1], b[2], b[3]};
    if (dot < 0.0) {
        dot = -dot;
        for (int i = 0; i < 4; ++i) bb[i] = -bb[i];
    }
    if (dot > 0.9995) {
        for (int i = 0; i < 4; ++i) out[i] = a[i] + (bb[i] - a[i]) * t;
    } else {
        const double theta = std::acos(std::min(1.0, dot));
        const double s = std::sin(theta);
        const double wa = std::sin((1.0 - t) * theta) / s;
        const double wb = std::sin(t * theta) / s;
        for (int i = 0; i < 4; ++i) out[i] = a[i] * wa + bb[i] * wb;
    }
    const double n = std::sqrt(out[0] * out[0] + out[1] * out[1] +
                               out[2] * out[2] + out[3] * out[3]);
    if (n > 1e-12) {
        for (int i = 0; i < 4; ++i) out[i] /= n;
    }
}

// \p scale slider units per unit of value.
QSlider* makeSlider(
        double min, double max, double step, double value, double scale) {
    QSlider* s = new QSlider(Qt::Horizontal);
    s->setMinimum(int(std::lround(min * scale)));
    s->setMaximum(int(std::lround(max * scale)));
    s->setSingleStep(int(std::lround(step * scale)));
    s->setPageStep(int(std::lround(step * scale * 10)));
    s->setValue(int(std::lround(value * scale)));
    return s;
}

}  // namespace

MultiViewReconSceneStudio::MultiViewReconSceneStudio(ecvMainAppInterface* app,
                                                     QMainWindow* parent)
    : QDockWidget(parent), m_app(app), m_mainWindow(parent) {
    setObjectName(QStringLiteral("MultiViewReconSceneStudioDock"));
    setWindowTitle(tr("Pi4 Scene Studio"));
    setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea |
                    Qt::BottomDockWidgetArea);
    m_timer.setSingleShot(true);
    m_timer.setTimerType(Qt::PreciseTimer);
    connect(&m_timer, &QTimer::timeout, this, &MultiViewReconSceneStudio::tick);
    // Follow camera smoothing targets ~60 fps but is single-shot: each tick
    // reschedules itself after measuring the synchronous VTK render, so a slow
    // renderer cannot flood the GUI thread with queued full redraws.
    m_cameraTimer.setTimerType(Qt::PreciseTimer);
    m_cameraTimer.setSingleShot(true);
    m_cameraTimer.setInterval(16);
    connect(&m_cameraTimer, &QTimer::timeout, this,
            &MultiViewReconSceneStudio::cameraTick);
    m_viewTimer.setInterval(500);
    connect(&m_viewTimer, &QTimer::timeout, this,
            &MultiViewReconSceneStudio::syncActiveView);
    buildUi();
    registerCommands();
    // One pi4 UI switch, two entry points: the plugin dialog's pi4-page
    // toggle and the main-window toolbar popup menu, where this action
    // replaces Qt's auto-generated dock toggle through the generic
    // "acvPopupMenuAction" dock property read by MainWindow::createPopupMenu.
    m_pi4UiAction = new QAction(tr("Pi4 UI"), this);
    m_pi4UiAction->setCheckable(true);
    m_pi4UiAction->setChecked(m_chromeVisible);
    m_pi4UiAction->setToolTip(
            tr("Shows / hides the Pi4 Scene Studio dock and the render-window "
               "panels (same switch as the plugin dialog)."));
    connect(m_pi4UiAction, &QAction::toggled, this,
            &MultiViewReconSceneStudio::setChromeVisible);
    connect(this, &MultiViewReconSceneStudio::chromeChanged, m_pi4UiAction,
            &QAction::setChecked);
    setProperty("acvPopupMenuAction",
                QVariant::fromValue<QAction*>(m_pi4UiAction));
    // Closing / reopening the dock from its own title bar is the same switch:
    // keep the overlay panels and both toggles consistent. A main-window
    // minimize / hide also hides the dock, which must NOT flip the state.
    connect(this, &QDockWidget::visibilityChanged, this, [this](bool visible) {
        const QWidget* parent = parentWidget();
        if (parent != nullptr && !parent->isVisible()) return;
        if (m_chromeVisible != visible) setChromeVisible(visible);
    });
    // The dock content scrolls, so the minimum dock width stays small.
    setMinimumWidth(300);
}

MultiViewReconSceneStudio::~MultiViewReconSceneStudio() { reset(); }

void MultiViewReconSceneStudio::buildUi() {
    auto* content = new QWidget(this);
    auto* outer = new QVBoxLayout(content);
    outer->setContentsMargins(6, 6, 6, 6);
    outer->setSpacing(6);

    // ---- playback row (fixed, never scrolled) --------------------------
    auto* playback = new QHBoxLayout;
    m_playButton = new QPushButton(tr("Play"), content);
    m_playButton->setCheckable(true);
    m_playButton->setMinimumWidth(72);
    m_frameSlider = new QSlider(Qt::Horizontal, content);
    m_frameSlider->setMinimum(0);
    m_frameSlider->setMaximum(0);
    m_frameLabel = new QLabel(QStringLiteral("-"), content);
    m_frameLabel->setMinimumWidth(150);
    playback->addWidget(m_playButton);
    playback->addWidget(m_frameSlider, 1);
    playback->addWidget(m_frameLabel);
    outer->addLayout(playback);

    auto* speedRow = new QHBoxLayout;
    speedRow->addWidget(new QLabel(tr("Speed"), content));
    m_speedCombo = new QComboBox(content);
    m_speedCombo->addItem(QStringLiteral("0.5x"), 0.5);
    m_speedCombo->addItem(QStringLiteral("1x"), 1.0);
    m_speedCombo->addItem(QStringLiteral("2x"), 2.0);
    m_speedCombo->setCurrentIndex(1);
    speedRow->addWidget(m_speedCombo);
    speedRow->addStretch(1);
    outer->addLayout(speedRow);

    // ---- scrollable settings --------------------------------------------
    auto* scroll = new QScrollArea(content);
    scroll->setWidgetResizable(true);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    auto* body = new QWidget(scroll);
    auto* layout = new QVBoxLayout(body);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(6);

    auto* sceneGroup = new QGroupBox(tr("Scene"), body);
    auto* sceneLayout = new QVBoxLayout(sceneGroup);
    m_cameraViews = new QCheckBox(tr("Camera views"), sceneGroup);
    // The exported camera folder ships UNCHECKED in the DB tree; this
    // switch is its live owner, so it starts in the same off state.
    m_cameraViews->setChecked(false);
    sceneLayout->addWidget(m_cameraViews);
    m_progressive = new QCheckBox(tr("Progressive build"), sceneGroup);
    m_highlight = new QCheckBox(tr("Highlight current frame"), sceneGroup);
    m_trajectories = new QCheckBox(tr("Point trajectories"), sceneGroup);
    for (QCheckBox* b : {m_progressive, m_highlight, m_trajectories}) {
        b->setChecked(true);
        sceneLayout->addWidget(b);
    }
    m_followCamera = new QCheckBox(tr("Follow camera"), sceneGroup);
    m_followCamera->setChecked(false);  // official default: off
    sceneLayout->addWidget(m_followCamera);
    auto* counterRow = new QHBoxLayout;
    m_visibleLabel = new QLabel(tr("Visible points: -"), sceneGroup);
    m_framesLoadedLabel = new QLabel(tr("Frames loaded: -"), sceneGroup);
    counterRow->addWidget(m_visibleLabel);
    counterRow->addWidget(m_framesLoadedLabel);
    counterRow->addStretch(1);
    sceneLayout->addLayout(counterRow);
    auto addSliderRow = [&](const QString& title, QSlider*& slider,
                            QLabel*& label, double min, double max, double step,
                            double value, double scale) {
        auto* row = new QHBoxLayout;
        row->addWidget(new QLabel(title, sceneGroup));
        slider = makeSlider(min, max, step, value, scale);
        label = new QLabel(QString::number(value, 'f', 1), sceneGroup);
        label->setMinimumWidth(48);
        row->addWidget(slider, 1);
        row->addWidget(label);
        sceneLayout->addLayout(row);
    };
    addSliderRow(tr("Point size"), m_pointSizeSlider, m_pointSizeLabel, 0.5,
                 12.0, 0.1, m_pointSize, 10.0);
    addSliderRow(tr("Opacity"), m_opacitySlider, m_opacityLabel, 0.0, 1.0, 0.05,
                 m_opacity, 100.0);
    layout->addWidget(sceneGroup);

    auto* geometryGroup = new QGroupBox(tr("Geometry filters"), body);
    auto* geometryLayout = new QVBoxLayout(geometryGroup);
    auto* motionRow = new QHBoxLayout;
    motionRow->addWidget(new QLabel(tr("Motion visibility"), geometryGroup));
    m_motionScopeCombo = new QComboBox(geometryGroup);
    m_motionScopeCombo->addItem(tr("current"), kMotionScopeCurrent);
    m_motionScopeCombo->addItem(tr("current-only"), kMotionScopeCurrentOnly);
    m_motionScopeCombo->addItem(tr("all"), kMotionScopeAll);
    m_motionScopeCombo->addItem(tr("hidden"), kMotionScopeHidden);
    motionRow->addWidget(m_motionScopeCombo, 1);
    geometryLayout->addLayout(motionRow);
    auto* confRow = new QHBoxLayout;
    confRow->addWidget(new QLabel(tr("Geometry confidence"), geometryGroup));
    m_confSlider = makeSlider(0.0, 1.0, 0.01, m_confThreshold, 100.0);
    m_confLabel =
            new QLabel(QString::number(m_confThreshold, 'f', 2), geometryGroup);
    m_confLabel->setMinimumWidth(48);
    confRow->addWidget(m_confSlider, 1);
    confRow->addWidget(m_confLabel);
    geometryLayout->addLayout(confRow);
    auto* budgetRow = new QHBoxLayout;
    budgetRow->addWidget(new QLabel(tr("Render budget"), geometryGroup));
    // Official Render budget slider: raw point units, step 1; setScene
    // adapts the range to the scene capacity (max = capacity).
    m_budgetSlider = makeSlider(50000, 2000000, 1, m_pointBudget, 1.0);
    m_budgetSlider->setObjectName(QStringLiteral("pi4BudgetSlider"));
    m_budgetSlider->setToolTip(
            tr("Point limit, randomly sampled without replacement from the "
               "loaded geometry. Lower the limit for a smoother view; "
               "predictions and downloads stay unchanged."));
    m_budgetLabel = new QLabel(budgetLabel(m_pointBudget), geometryGroup);
    m_budgetLabel->setMinimumWidth(48);
    budgetRow->addWidget(m_budgetSlider, 1);
    budgetRow->addWidget(m_budgetLabel);
    geometryLayout->addLayout(budgetRow);
    layout->addWidget(geometryGroup);

    auto* trackGroup = new QGroupBox(tr("Trajectory filters"), body);
    auto* trackLayout = new QVBoxLayout(trackGroup);
    auto addTrackSlider = [&](const QString& title, QSlider*& slider,
                              QLabel*& label, double min, double max,
                              double step, double value, double scale,
                              const std::function<QString(double)>& fmt) {
        auto* row = new QHBoxLayout;
        row->addWidget(new QLabel(title, trackGroup));
        slider = makeSlider(min, max, step, value, scale);
        label = new QLabel(fmt(value), trackGroup);
        label->setMinimumWidth(56);
        row->addWidget(slider, 1);
        row->addWidget(label);
        trackLayout->addLayout(row);
    };
    addTrackSlider(tr("Track count"), m_trackCountSlider, m_trackCountLabel,
                   0.0, kMaxTracksPerQuery, 1.0, m_trackCount, 1.0,
                   [](double v) { return QString::number(int(v)); });
    addTrackSlider(tr("Trail duration"), m_trailSlider, m_trailLabel, 0.05,
                   10.0, 0.05, m_trailSeconds, 100.0, &secondsLabel);
    addTrackSlider(tr("Track confidence"), m_trackConfSlider, m_trackConfLabel,
                   0.0, 1.0, 0.01, m_trackConfidence, 100.0,
                   [](double v) { return QString::number(v, 'f', 2); });
    m_fullTrajectories = new QCheckBox(tr("Full trajectories"), trackGroup);
    trackLayout->addWidget(m_fullTrajectories);
    layout->addWidget(trackGroup);

    // The single camera stream is the render-window overlay's INPUT RGB
    // PiP (official viewer chrome); a second dock preview duplicated it
    // and paid a smooth-scaled pixmap on every playback tick.

    auto* exportGroup = new QGroupBox(tr("Export"), body);
    auto* exportLayout = new QHBoxLayout(exportGroup);
    m_exportPlyButton = new QPushButton(tr("Export PLY"), exportGroup);
    m_exportZipButton = new QPushButton(tr("Export scene ZIP"), exportGroup);
    exportLayout->addWidget(m_exportPlyButton);
    exportLayout->addWidget(m_exportZipButton);
    m_statusLabel = new QLabel(QStringLiteral("-"), exportGroup);
    m_statusLabel->setWordWrap(true);
    exportLayout->addWidget(m_statusLabel, 1);
    layout->addWidget(exportGroup);
    layout->addStretch(1);
    scroll->setWidget(body);
    outer->addWidget(scroll, 1);
    setWidget(content);

    // ---- wiring ------------------------------------------------------------
    connect(m_playButton, &QPushButton::toggled, this,
            &MultiViewReconSceneStudio::setPlaying);
    connect(m_frameSlider, &QSlider::valueChanged, this,
            &MultiViewReconSceneStudio::setCurrent);
    // Official scrub: the drag pauses playback + enters the camera, the
    // release resumes (app.js beginScrub / endScrub).
    connect(m_frameSlider, &QSlider::sliderPressed, this,
            &MultiViewReconSceneStudio::beginScrub);
    connect(m_frameSlider, &QSlider::sliderReleased, this,
            &MultiViewReconSceneStudio::endScrub);
    connect(m_speedCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this,
            [this](int) { setSpeed(m_speedCombo->currentData().toDouble()); });
    connect(m_cameraViews, &QCheckBox::toggled, this, [this](bool on) {
        if (m_cameraFolder) m_cameraFolder->setEnabled(on);
        applyVisibility();
    });
    connect(m_progressive, &QCheckBox::toggled, this,
            &MultiViewReconSceneStudio::applyVisibility);
    connect(m_highlight, &QCheckBox::toggled, this, [this](bool) {
        // Highlight is baked into the RGB tables: rebuild the static clouds.
        rebuildStaticClouds();
        applyVisibility();
    });
    connect(m_trajectories, &QCheckBox::toggled, this,
            &MultiViewReconSceneStudio::applyVisibility);
    connect(m_followCamera, &QCheckBox::toggled, this,
            &MultiViewReconSceneStudio::setFollowCamera);
    connect(m_pointSizeSlider, &QSlider::valueChanged, this,
            [this](int v) { setPointSize(v / 10.0); });
    connect(m_opacitySlider, &QSlider::valueChanged, this,
            [this](int v) { setOpacity(v / 100.0); });
    connect(m_motionScopeCombo,
            QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int) {
                m_motionScope = m_motionScopeCombo->currentData().toInt();
                applyVisibility();
            });
    connect(m_confSlider, &QSlider::valueChanged, this, [this](int v) {
        m_confThreshold = float(v) / 100.0f;
        m_confLabel->setText(QString::number(m_confThreshold, 'f', 2));
    });
    connect(m_confSlider, &QSlider::sliderReleased, this,
            &MultiViewReconSceneStudio::rebuildStaticClouds);
    connect(m_budgetSlider, &QSlider::valueChanged, this, [this](int v) {
        m_pointBudget = v;
        m_budgetLabel->setText(budgetLabel(v));
    });
    connect(m_budgetSlider, &QSlider::sliderReleased, this,
            &MultiViewReconSceneStudio::rebuildStaticClouds);
    connect(m_trackCountSlider, &QSlider::valueChanged, this, [this](int v) {
        m_trackCount = v;
        m_trackCountLabel->setText(QString::number(v));
        refreshTrackLayer(true);
    });
    connect(m_trailSlider, &QSlider::valueChanged, this, [this](int v) {
        m_trailSeconds = v / 100.0;
        m_trailLabel->setText(secondsLabel(m_trailSeconds));
        refreshTrackLayer(false);
    });
    connect(m_trackConfSlider, &QSlider::valueChanged, this, [this](int v) {
        m_trackConfidence = float(v) / 100.0f;
        m_trackConfLabel->setText(QString::number(m_trackConfidence, 'f', 2));
        refreshTrackLayer(true);
    });
    connect(m_fullTrajectories, &QCheckBox::toggled, this,
            [this](bool) { refreshTrackLayer(false); });
    connect(m_exportPlyButton, &QPushButton::clicked, this,
            &MultiViewReconSceneStudio::exportPly);
    connect(m_exportZipButton, &QPushButton::clicked, this,
            &MultiViewReconSceneStudio::exportSceneZip);
    setEnabled(false);
}

bool MultiViewReconSceneStudio::setScene(
        const MultiViewReconScene::Scene& scene,
        ccHObject* rootGroup,
        const QString& modelTag,
        const CCVector3d& globalShift,
        ccHObject* cameraFolder,
        QString* error) {
    reset();
    if (rootGroup == nullptr) {
        if (error) *error = tr("no result group");
        return false;
    }
    m_scene = std::make_shared<MultiViewReconScene::Scene>(scene);
    m_rootGroup = rootGroup;
    m_modelTag = modelTag;
    m_globalShift = globalShift;
    m_cameraFolder = cameraFolder;
    const int T = m_scene->frameCount;
    m_current = 0;

    m_frameFolder = new ccHObject(
            QStringLiteral("MultiViewRecon_Frames_%1").arg(modelTag));
    m_frameFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
    m_frameFolder->setDisplay_recursive(m_rootGroup->getDisplay());
    // Birth contract: the DB-tree checkbox IS the enabled state and the
    // folder ALONE carries it - children keep enabled=true. The Frames /
    // Tracks folders ship CHECKED so the official incremental build renders
    // in the 3D window during playback; the staging owner unchecks the static
    // merged cloud so it cannot occlude the per-frame accumulation. Playback
    // paints via setVisible, so the dock preview and the 3D subtree stay live.
    m_frameFolder->setEnabled(true);
    rootGroup->addChild(m_frameFolder);
    m_frameClouds.resize(T);
    for (int g = 0; g < T; ++g) {
        m_frameClouds[g] =
                makeCloud(QStringLiteral("MultiViewRecon_Frame_%1_%2")
                                  .arg(g, 6, 10, QLatin1Char('0'))
                                  .arg(modelTag));
        m_frameClouds[g]->setMetaData(QStringLiteral("MultiViewRecon/Frame"),
                                      static_cast<qlonglong>(g));
        m_frameFolder->addChild(m_frameClouds[g]);
    }
    m_dynamicCloud =
            makeCloud(QStringLiteral("MultiViewRecon_Motion_%1").arg(modelTag));
    m_frameFolder->addChild(m_dynamicCloud);
    // The current frame's dynamic points live in their own pool cloud so
    // the official highlight (x1.6 size + colour) applies in EVERY motion
    // scope, including 'all' (point-cloud.js emphasis is scope-independent).
    m_dynamicCurrentCloud = makeCloud(
            QStringLiteral("MultiViewRecon_MotionCurrent_%1").arg(modelTag));
    m_frameFolder->addChild(m_dynamicCurrentCloud);

    if (m_scene->hasTracks) {
        m_trackFolder = new ccHObject(
                QStringLiteral("MultiViewRecon_Tracks_%1").arg(modelTag));
        m_trackFolder->setMetaData(QStringLiteral("MultiViewRecon"), true);
        m_trackFolder->setDisplay_recursive(m_rootGroup->getDisplay());
        // Same birth contract as the Frames folder: checked at birth so the
        // trajectory layer renders during playback, children enabled=true.
        m_trackFolder->setEnabled(true);
        rootGroup->addChild(m_trackFolder);
        m_queryRanks = randomQueryRanks(m_scene->tracks.queryCount);
        m_queryColors =
                queryColors(m_scene->tracks, m_scene->width, m_scene->height);
        m_headCloud = makeCloud(
                QStringLiteral("MultiViewRecon_TrackHeads_%1").arg(modelTag));
        m_trackFolder->addChild(m_headCloud);
    }

    m_frameSlider->blockSignals(true);
    m_frameSlider->setMaximum(std::max(0, T - 1));
    m_frameSlider->setValue(0);
    m_frameSlider->blockSignals(false);
    m_trackCountSlider->setMaximum(
            m_scene->hasTracks ? std::max(1, m_scene->tracks.queryCount) : 1);
    // Official open(): the budget slider adapts to the scene capacity
    // (max = capacity, min = min(50K, max), value = min(2M, capacity)).
    int total = 0;
    for (const Frame& f : m_scene->frames) total += f.xyz.size() / 3;
    const int budgetMax = std::max(1, total);
    m_pointBudget =
            std::min(MultiViewReconScene::kDefaultPointBudget, budgetMax);
    m_budgetSlider->blockSignals(true);
    m_budgetSlider->setRange(std::min(50000, budgetMax), budgetMax);
    m_budgetSlider->setValue(m_pointBudget);
    m_budgetSlider->blockSignals(false);
    m_budgetSlider->setEnabled(total >= 2);
    m_budgetLabel->setText(budgetLabel(m_pointBudget));
    // Official enable gates: play needs >= 2 frames; without a motion mask
    // the scope locks to 'all'; without tracks the track controls disable.
    m_playButton->setEnabled(T > 1);
    m_motionScopeCombo->blockSignals(true);
    if (!m_scene->hasMotionMask) {
        m_motionScopeCombo->setCurrentIndex(kMotionScopeAll);
        m_motionScope = kMotionScopeAll;
    } else {
        // A fresh scene restarts at the official default scope.
        m_motionScopeCombo->setCurrentIndex(kMotionScopeCurrent);
        m_motionScope = kMotionScopeCurrent;
    }
    m_motionScopeCombo->blockSignals(false);
    m_motionScopeCombo->setEnabled(m_scene->hasMotionMask);
    for (QWidget* w : {static_cast<QWidget*>(m_trajectories),
                       static_cast<QWidget*>(m_trackCountSlider),
                       static_cast<QWidget*>(m_trailSlider),
                       static_cast<QWidget*>(m_trackConfSlider),
                       static_cast<QWidget*>(m_fullTrajectories)}) {
        w->setEnabled(m_scene->hasTracks);
    }
    setEnabled(true);
    m_chromeVisible = true;
    emit chromeChanged(true);
    setPointSize(m_pointSize);
    setOpacity(m_opacity);
    // Staging paint: the caller adds the group to the DB right after this
    // call, so the DB-liveness gate must not run here - it would detach
    // the studio (grey dock, dead slider) before its first show.
    fillStaticClouds();
    paintVisibility();
    // Follow camera / overlay: official chrome needs camera poses; the
    // switches stay disabled (with a hint) on pose-less scenes.
    m_followCamera->setEnabled(m_scene->hasCameras);
    m_followCamera->setToolTip(
            m_scene->hasCameras
                    ? tr("Smoothly chase the current frame's camera pose")
                    : tr("No camera poses in this scene"));
    // The DB-tree checkbox IS the folder enabled state: birth it from the
    // Camera views switch (off by default, matching the unchecked export).
    if (m_cameraFolder != nullptr)
        m_cameraFolder->setEnabled(m_cameraViews->isChecked());
    updateCameraGoal();
    updateCameraLayer();
    attachOverlay();
    syncActiveView();
    for (QAction* command : m_sceneCommands) command->setEnabled(true);
    if (!m_viewTimer.isActive()) m_viewTimer.start();
    emit sceneChanged();
    return true;
}

void MultiViewReconSceneStudio::reset() {
    setPlaying(false);
    m_timer.stop();
    m_cameraTimer.stop();
    m_scrubActive = false;
    m_scrubResume = false;
    detachCameraView();
    m_cameraGoalValid = false;
    m_cameraSmoothValid = false;
    if (m_followCamera->isChecked()) {
        m_followCamera->blockSignals(true);
        m_followCamera->setChecked(false);
        m_followCamera->blockSignals(false);
    }
    m_viewTimer.stop();
    if (m_overlay) m_overlay->detach();
    m_scene.reset();
    m_trackVertices.clear();
    m_rootGroup = m_frameFolder = m_trackFolder = m_cameraFolder = nullptr;
    m_frameClouds.clear();
    m_trackPolys.clear();
    m_dynamicCloud = nullptr;
    m_dynamicCurrentCloud = nullptr;
    m_headCloud = nullptr;
    m_budgetLocal.clear();
    m_staticKept.clear();
    m_dynamicKept.clear();
    m_dynamicNativeKept.clear();
    m_dynamicRgb.clear();
    m_queryRanks.clear();
    m_queryColors.clear();
    m_visiblePoints = 0;
    m_framesLoaded = 0;
    m_frameSlider->blockSignals(true);
    m_frameSlider->setMaximum(0);
    m_frameSlider->blockSignals(false);
    m_frameLabel->setText(QStringLiteral("-"));
    m_statusLabel->setText(QStringLiteral("-"));
    m_visibleLabel->setText(tr("Visible points: -"));
    m_framesLoadedLabel->setText(tr("Frames loaded: -"));
    setEnabled(false);
    for (QAction* command : m_sceneCommands) command->setEnabled(false);
    emit sceneChanged();
}

ccPointCloud* MultiViewReconSceneStudio::makeCloud(const QString& name) {
    auto* cloud = new ccPointCloud(name);
    cloud->setGlobalShift(m_globalShift);
    cloud->setMetaData(QStringLiteral("MultiViewRecon"), true);
    return cloud;
}

ccPolyline* MultiViewReconSceneStudio::makePolyline(const QString& name) {
    // Same ownership as qAnimation: the polyline owns its vertices cloud.
    auto* vertices = new ccPointCloud(name + QStringLiteral("_vertices"));
    vertices->setGlobalShift(m_globalShift);
    vertices->reserve(std::max(2u, unsigned(m_scene->frameCount)));
    auto* polyline = new ccPolyline(vertices);
    polyline->addChild(vertices);
    vertices->setVisible(false);
    polyline->setName(name);
    polyline->setClosed(false);
    polyline->setWidth(2.0f);
    polyline->setMetaData(QStringLiteral("MultiViewRecon"), true);
    m_trackVertices.append(vertices);
    return polyline;
}

bool MultiViewReconSceneStudio::entitiesAlive() const {
    if (m_app == nullptr || m_rootGroup == nullptr) return false;
    ccHObject* root = m_app->dbRootObject();
    if (root == nullptr) return false;
    return root->find(m_rootGroup->getUniqueID()) == m_rootGroup;
}

void MultiViewReconSceneStudio::setPointSize(double size) {
    m_pointSize = size;
    m_pointSizeLabel->setText(QString::number(size, 'f', 1));
    applyStyle();
}

void MultiViewReconSceneStudio::setOpacity(double opacity) {
    m_opacity = opacity;
    m_opacityLabel->setText(QString::number(opacity, 'f', 2));
    applyStyle();
}

unsigned MultiViewReconSceneStudio::framePointSize(int g) const {
    // Official emphasis: the highlighted current frame draws x1.6 bigger.
    const double emphasis =
            (m_highlight->isChecked() && g == m_current) ? 1.6 : 1.0;
    return unsigned(std::max(1, int(std::lround(m_pointSize * emphasis))));
}

void MultiViewReconSceneStudio::applyStyle() {
    if (m_rootGroup == nullptr) return;
    for (int g = 0; g < m_frameClouds.size(); ++g) {
        ccPointCloud* cloud = m_frameClouds[g];
        if (cloud == nullptr) continue;
        cloud->setPointSize(framePointSize(g));
        cloud->setOpacity(float(m_opacity));
    }
    if (m_dynamicCloud) {
        m_dynamicCloud->setPointSize(
                unsigned(std::max(1, int(std::lround(m_pointSize)))));
        m_dynamicCloud->setOpacity(float(m_opacity));
    }
    if (m_dynamicCurrentCloud) {
        const double emphasis = m_highlight->isChecked() ? 1.6 : 1.0;
        m_dynamicCurrentCloud->setPointSize(unsigned(
                std::max(1, int(std::lround(m_pointSize * emphasis)))));
        m_dynamicCurrentCloud->setOpacity(float(m_opacity));
    }
    if (m_headCloud) {
        // Official track heads: fixed 5 px, opacity .9 (dynamic-tracks.js
        // PointsMaterial size 5, sizeAttenuation false).
        m_headCloud->setPointSize(5);
        m_headCloud->setOpacity(0.9f);
    }
    // Host property mutations re-evaluate every view's draw gate through
    // ecvRedrawScope; UpdateScreen alone left paused views stale.
    ecvRedrawScope scope;
}

void MultiViewReconSceneStudio::setPlaying(bool playing) {
    // Official togglePlayback: starting at the last frame restarts from 0.
    if (playing && m_scene != nullptr && m_scene->frameCount > 1 &&
        m_current >= m_scene->frameCount - 1) {
        setCurrent(0);
    }
    const bool changed = m_playing != playing;
    m_playing = playing;
    if (m_playButton->isChecked() != playing) m_playButton->setChecked(playing);
    m_playButton->setText(playing ? tr("Pause") : tr("Play"));
    if (playing)
        scheduleNextFrame();
    else
        m_timer.stop();
    if (changed) emit playingChanged(playing);
}

void MultiViewReconSceneStudio::setSpeed(double speed) {
    speed = std::max(0.1, std::min(8.0, speed));
    if (qFuzzyCompare(m_speed, speed)) return;
    m_speed = speed;
    const int idx = m_speedCombo->findData(speed);
    if (idx >= 0 && m_speedCombo->currentIndex() != idx) {
        m_speedCombo->blockSignals(true);
        m_speedCombo->setCurrentIndex(idx);
        m_speedCombo->blockSignals(false);
    }
    emit speedChanged(m_speed);
    if (m_playing) scheduleNextFrame();
}

void MultiViewReconSceneStudio::tick() {
    if (!m_playing || m_scene == nullptr) return;
    const int T = m_scene->frameCount;
    QElapsedTimer work;
    work.start();
    setCurrent(std::min(m_current + 1, T - 1));
    // Official tick: playback STOPS on the last frame (no wrap); the next
    // Play press restarts from frame 0 (official togglePlayback).
    if (m_current >= T - 1) {
        setPlaying(false);
        return;
    }
    scheduleNextFrame(work.elapsed());
}

void MultiViewReconSceneStudio::scheduleNextFrame(qint64 workMs) {
    if (!m_playing || m_scene == nullptr) return;
    const int T = m_scene->frameCount;
    const int next = std::min(m_current + 1, T - 1);
    double dt = 1.0 / kImageListFps;
    if (next > m_current && next < m_scene->timestamps.size()) {
        dt = m_scene->timestamps[next] - m_scene->timestamps[m_current];
    }
    dt = std::min(1.0, std::max(0.016, dt / std::max(0.1, m_speed)));
    // The tick's paint work already consumed part of the frame period;
    // scheduling the full dt on top of it drifted the effective frame rate
    // below the source timestamps (visible playback stutter).
    const qint64 delay = std::max<qint64>(1, qint64(dt * 1000.0) - workMs);
    m_timer.start(int(delay));
}

void MultiViewReconSceneStudio::setCurrent(int frame) {
    if (m_scene == nullptr) return;
    m_current = std::max(0, std::min(frame, m_scene->frameCount - 1));
    if (m_frameSlider->value() != m_current) {
        m_frameSlider->blockSignals(true);
        m_frameSlider->setValue(m_current);
        m_frameSlider->blockSignals(false);
    }
    applyVisibility();
    if (m_scene == nullptr) return;  // applyVisibility may detach
    updateCameraGoal();
    updateCameraLayer();
    if (followCamera() && m_cameraGoalValid) {
        // Official setView: every goal change recaptures the LIVE camera-to-
        // target distance; the smoother lerps it toward m_followDistance.
        ecvGenericGLDisplay* display =
                m_app ? m_app->getActiveGLDisplay() : nullptr;
        if (display != nullptr) {
            const ecvViewportParameters& vp = display->getViewportParameters();
            m_smoothDistance = std::max(
                    0.0001,
                    (vp.getRotationCenter() - vp.getCameraCenter()).norm());
        }
        // Official follower: a new goal re-arms the smoother after it
        // converged and stopped (goal = null in camera-follow.js).
        if (m_cameraSmoothValid && !m_cameraTimer.isActive()) {
            m_cameraClock.restart();
            m_cameraTimer.start();
        }
    }
    emit currentChanged(m_current);
}

bool MultiViewReconSceneStudio::followCamera() const {
    return m_followCamera != nullptr && m_followCamera->isChecked();
}

void MultiViewReconSceneStudio::setFollowCamera(bool on) {
    if (on && !hasCameras()) on = false;
    const bool changed = m_followCamera->isChecked() != on;
    if (changed) {
        m_followCamera->blockSignals(true);
        m_followCamera->setChecked(on);
        m_followCamera->blockSignals(false);
    }
    if (on) {
        updateCameraGoal();
        if (!m_cameraGoalValid) return;
        // Official follow-camera onchange: recapture the current camera-to-
        // focal distance, then glide from the CURRENT view (no snap). The
        // smoother is seeded at the live viewport so enabling chases instead
        // of jumping; without a display (tests) seed at the goal pose.
        ecvGenericGLDisplay* display =
                m_app ? m_app->getActiveGLDisplay() : nullptr;
        if (display != nullptr && ecvDisplayTools::BubbleViewModeEnabled()) {
            // Bubble view pins the focal point one unit ahead and forces
            // its own FOV, so the follow pose can never reach the viewport:
            // leave it before capturing the live view.
            ecvDisplayTools::SetBubbleViewMode(false);
            ecvDisplayTools::ClearBubbleView(display);
        }
        if (display != nullptr) {
            const ecvViewportParameters& vp = display->getViewportParameters();
            const double dist =
                    (vp.getRotationCenter() - vp.getCameraCenter()).norm();
            m_followDistance = std::max(0.01, dist);
            m_smoothDistance = std::max(0.0001, dist);
            m_smoothEye = vp.getCameraCenter();
            vp.viewMat.toQuaternion(m_smoothQuat);
        } else {
            m_smoothEye = m_goalEye;
            std::copy(m_goalQuat, m_goalQuat + 4, m_smoothQuat);
            m_smoothDistance = m_followDistance;
        }
        m_cameraSmoothValid = true;
        syncActiveView();
        m_cameraClock.restart();
        if (!m_cameraTimer.isActive()) m_cameraTimer.start();
        applyCameraPose();
    } else {
        m_cameraTimer.stop();
        // The view filter stays attached: the Paint hook drives the
        // camera-layer depth scale / near clip even while follow is off.
        m_cameraSmoothValid = false;
    }
    updateCameraLayer();
    if (changed) emit followChanged(on);
}

void MultiViewReconSceneStudio::enterCamera(bool immediate) {
    if (!hasCameras()) return;
    ecvGenericGLDisplay* display =
            m_app ? m_app->getActiveGLDisplay() : nullptr;
    if (display == nullptr) return;
    if (ecvDisplayTools::BubbleViewModeEnabled()) {
        // Same as setFollowCamera: bubble view overrides focal point / FOV.
        ecvDisplayTools::SetBubbleViewMode(false);
        ecvDisplayTools::ClearBubbleView(display);
    }
    const ecvViewportParameters& vp = display->getViewportParameters();
    const double liveDist =
            (vp.getRotationCenter() - vp.getCameraCenter()).norm();
    // Official enterCamera: only recapture the follow distance when follow
    // is off (re-entering while following keeps the established distance);
    // setView always recaptures the live smoothing distance.
    if (!m_followCamera->isChecked()) {
        m_followDistance = std::max(0.01, liveDist);
    }
    m_smoothDistance = std::max(0.0001, liveDist);
    updateCameraGoal();
    if (!m_cameraGoalValid) return;
    if (immediate) {
        // Official open(): snap onto the frame pose (update(Infinity) also
        // snaps the distance to the goal).
        m_smoothEye = m_goalEye;
        std::copy(m_goalQuat, m_goalQuat + 4, m_smoothQuat);
        m_smoothDistance = m_followDistance;
    } else {
        // Official button: glide from the current view (setView
        // immediate=false).
        m_smoothEye = vp.getCameraCenter();
        vp.viewMat.toQuaternion(m_smoothQuat);
    }
    m_cameraSmoothValid = true;
    if (!m_followCamera->isChecked()) {
        m_followCamera->blockSignals(true);
        m_followCamera->setChecked(true);
        m_followCamera->blockSignals(false);
        emit followChanged(true);
    }
    syncActiveView();
    m_cameraClock.restart();
    if (!m_cameraTimer.isActive()) m_cameraTimer.start();
    applyCameraPose();
}

void MultiViewReconSceneStudio::setChromeVisible(bool visible) {
    const bool changed = m_chromeVisible != visible;
    m_chromeVisible = visible;
    // The dock hides here; the overlay panels and the plugin dialog's
    // pi4-page toggle both follow chromeChanged. Playback keeps running.
    setVisible(visible);
    if (changed) emit chromeChanged(visible);
}

void MultiViewReconSceneStudio::updateCameraGoal() {
    m_cameraGoalValid = false;
    if (m_scene == nullptr || !m_scene->hasCameras ||
        m_current >= m_scene->frames.size()) {
        return;
    }
    // cameraToWorld shares the LOCAL space of the rendered scene points
    // (the global shift is display metadata only, never applied at draw).
    const float* c = m_scene->frames[m_current].cameraToWorld;
    const CCVector3d eye(c[3], c[7], c[11]);
    CCVector3d forward(c[2], c[6], c[10]);
    CCVector3d up(-static_cast<double>(c[1]), -static_cast<double>(c[5]),
                  -static_cast<double>(c[9]));
    if (forward.norm() < 1e-12 || up.norm() < 1e-12) return;
    forward.normalize();
    up.normalize();
    m_goalEye = eye;
    m_goalForward = forward;
    m_goalUp = up;
    const ccGLMatrixd rot = ccGLMatrixd::FromViewDirAndUpDir(forward, up);
    rot.toQuaternion(m_goalQuat);
    m_cameraGoalValid = true;
}

bool MultiViewReconSceneStudio::cameraGoal(CCVector3d* eye,
                                           CCVector3d* forward,
                                           CCVector3d* up) const {
    if (!m_cameraGoalValid) return false;
    if (eye) *eye = m_goalEye;
    if (forward) *forward = m_goalForward;
    if (up) *up = m_goalUp;
    return true;
}

void MultiViewReconSceneStudio::cameraTick() {
    if (!followCamera() || !m_cameraGoalValid || !m_cameraSmoothValid) return;
    const double dt =
            std::min(0.1, std::max(0.001, m_cameraClock.restart() / 1000.0));
    // Official SmoothCameraFollower exponential semantics.
    const double posAlpha = 1.0 - std::exp(-8.0 * dt);
    const double rotAlpha = 1.0 - std::exp(-11.0 * dt);
    m_smoothEye += (m_goalEye - m_smoothEye) * posAlpha;
    slerpQuat(m_smoothQuat, m_smoothQuat, m_goalQuat, rotAlpha);
    // Official distance blend: the live distance lerps toward the goal
    // (followDistance) with the SAME position alpha.
    m_smoothDistance += (m_followDistance - m_smoothDistance) * posAlpha;
    // Official convergence: snap exactly and stop updating (goal = null)
    // instead of redrawing an unchanged pose at 60 fps forever.
    const double dot = std::abs(
            m_smoothQuat[0] * m_goalQuat[0] + m_smoothQuat[1] * m_goalQuat[1] +
            m_smoothQuat[2] * m_goalQuat[2] + m_smoothQuat[3] * m_goalQuat[3]);
    const double angle = 2.0 * std::acos(std::min(1.0, dot));
    const bool converged = (m_smoothEye - m_goalEye).norm2() < 1e-12 &&
                           angle < 1e-6 &&
                           std::abs(m_smoothDistance - m_followDistance) < 1e-6;
    if (converged) {
        m_smoothEye = m_goalEye;
        std::copy(m_goalQuat, m_goalQuat + 4, m_smoothQuat);
        m_smoothDistance = m_followDistance;
    }
    QElapsedTimer work;
    work.start();
    applyCameraPose();
    // vtkRenderWindow::Render() is synchronous and blocking. A fixed 16 ms
    // repeat timer issues a full redraw faster than a slow renderer can
    // finish one, saturating the GUI thread and starving the playback tick
    // (visible stutter). Reschedule single-shot with a fair-share delay: the
    // smoother never consumes more than half the GUI time on a slow renderer
    // yet stays ~60 fps when a render is cheaper than the 16 ms target.
    if (!converged && followCamera() && m_cameraSmoothValid) {
        m_cameraTimer.start(int(std::max<qint64>(16, work.elapsed())));
    }
}

void MultiViewReconSceneStudio::beginScrub() {
    if (m_scrubActive || m_scene == nullptr) return;
    m_scrubActive = true;
    m_scrubResume = m_playing;
    setPlaying(false);
    enterCamera();
}

void MultiViewReconSceneStudio::endScrub() {
    if (!m_scrubActive) return;
    m_scrubActive = false;
    const bool resume = m_scrubResume;
    m_scrubResume = false;
    if (resume && m_scene != nullptr && m_scene->frameCount > 1) {
        setPlaying(true);
    }
}

double MultiViewReconSceneStudio::frustumWorldScale(double depth) {
    // Official CameraLayer.update(): scale = min(.025, max(0, depth) * .008)
    // in scene world units - depth-proportional (constant on-screen size)
    // until the .025 cap.
    return std::min(0.025, std::max(0.0, depth) * 0.008);
}

bool MultiViewReconSceneStudio::shortcutInputFocused() const {
    // Official keydown guard: INPUT / SELECT / TEXTAREA / BUTTON focus never
    // reaches the viewer shortcuts (modifier combos are distinct Qt
    // sequences and never match these single-key commands).
    QWidget* focus = QApplication::focusWidget();
    if (focus == nullptr) return false;
    return qobject_cast<QLineEdit*>(focus) != nullptr ||
           qobject_cast<QTextEdit*>(focus) != nullptr ||
           qobject_cast<QPlainTextEdit*>(focus) != nullptr ||
           qobject_cast<QComboBox*>(focus) != nullptr ||
           qobject_cast<QAbstractSpinBox*>(focus) != nullptr ||
           qobject_cast<QAbstractButton*>(focus) != nullptr;
}

void MultiViewReconSceneStudio::stepFrame(int delta) {
    // Official ArrowLeft / ArrowRight: stopPlayback + enterCamera +
    // setFrame clamped to the scene range.
    setPlaying(false);
    enterCamera();
    setCurrent(std::max(0, std::min(frameCount() - 1, m_current + delta)));
}

void MultiViewReconSceneStudio::fitScene(bool resetView) {
    // Official fitCloud(reset): stop following, optionally re-orient onto
    // the current frame's view direction, then fit the scene bounds.
    if (!hasScene() || m_app == nullptr || m_rootGroup == nullptr) return;
    setFollowCamera(false);
    ecvGenericGLDisplay* display = m_app->getActiveGLDisplay();
    if (resetView && display != nullptr && m_cameraGoalValid) {
        ecvViewportParameters vp = display->getViewportParameters();
        vp.viewMat = ccGLMatrixd::FromQuaternion(m_goalQuat);
        display->setViewportParameters(vp);
    }
    m_app->zoomOnEntities(m_rootGroup);
    updateCameraLayer();
}

void MultiViewReconSceneStudio::registerCommands() {
    // Official window shortcuts (app.js keydown) registered in the central
    // ecvKeySequences registry: they appear in the shortcut settings dialog
    // and take part in its conflict arbitration instead of living as
    // plugin-private QShortcuts.
    auto& registry = ecvKeySequences::instance();
    const ecvKeySequences::BulkRegistrationScope scope(registry);
    auto add = [&](const QString& id, const QKeySequence& key,
                   const QString& label, std::function<void()> fn) {
        auto* action = new QAction(label, this);
        action->setObjectName(QStringLiteral("pi4Scene/") + id);
        action->setShortcut(key);
        action->setShortcutContext(Qt::WindowShortcut);
        action->setEnabled(false);
        addAction(action);
        connect(action, &QAction::triggered, this, [this, fn]() {
            if (!hasScene() || shortcutInputFocused()) return;
            fn();
        });
        registry.registerPluginCommand(
                QStringLiteral("cvcorp.cloudviewer.plugin.qMultiViewRecon"),
                QStringLiteral("scene/") + id, action,
                tr("MultiViewRecon / Scene Studio"), tr("MultiViewRecon"));
        m_sceneCommands.append(action);
    };
    add(QStringLiteral("play-pause"), QKeySequence(Qt::Key_Space),
        tr("Play / Pause"), [this]() {
            if (frameCount() > 1) setPlaying(!m_playing);
        });
    add(QStringLiteral("step-back"), QKeySequence(Qt::Key_Left),
        tr("Previous Frame"), [this]() { stepFrame(-1); });
    add(QStringLiteral("step-forward"), QKeySequence(Qt::Key_Right),
        tr("Next Frame"), [this]() { stepFrame(1); });
    // The official viewer fits with F, but the host's frustum-selection
    // command already owns that key: binding F here would make the registry
    // arbitration drop this command's key entirely. Shift+F keeps both
    // commands working instead of leaving fit unbound.
    add(QStringLiteral("fit"), QKeySequence(Qt::ShiftModifier | Qt::Key_F),
        tr("Fit Scene"), [this]() { fitScene(false); });
    add(QStringLiteral("reset-fit"), QKeySequence(Qt::Key_R),
        tr("Reset To Frame View"), [this]() { fitScene(true); });
}

void MultiViewReconSceneStudio::updateCameraLayer() {
    if (m_cameraFolder == nullptr || m_scene == nullptr) return;
    ecvGenericGLDisplay* display =
            m_app ? m_app->getActiveGLDisplay() : nullptr;
    // Without a live view (headless tests) only the appearance / follow
    // contract applies; depth scale and near clip need the live camera.
    bool haveView = false;
    CCVector3d eye;
    CCVector3d dir;
    double nearClip = 0.0;
    if (display != nullptr) {
        const ecvViewportParameters& vp = display->getViewportParameters();
        eye = vp.getCameraCenter();
        // View direction = negated third row of the world-to-view rotation.
        const double* vm = vp.viewMat.data();
        dir = CCVector3d(-vm[2], -vm[6], -vm[10]);
        if (dir.norm() > 1e-12) {
            dir.normalize();
            // Official updateClipping(): near = max(1e-6, distance-to-pivot
            // * 1e-5); CameraLayer hides frusta nearer than near * 10.
            nearClip = std::max(1e-6,
                                (eye - vp.getRotationCenter()).norm() * 1e-5) *
                       10.0;
            haveView = true;
        }
    }
    // Official CameraLayer: HSL gradient along the trajectory, the current
    // frame's frustum emphasized (opacity .85 vs .4 over the .65 base -
    // emulated as colour scale on the dark viewport), and the followed
    // camera hidden while follow is on.
    const int count = int(m_cameraFolder->getChildrenNumber());
    const int currentView =
            m_scene->sourceFrameIndices.value(m_current, m_current) + 1;
    const bool following = followCamera();
    for (int i = 0; i < count; ++i) {
        auto* sensor =
                ccHObjectCaster::ToCameraSensor(m_cameraFolder->getChild(i));
        if (sensor == nullptr) continue;
        const int view =
                sensor->getMetaData(QStringLiteral("MultiViewRecon/View"))
                        .toInt();
        // Official HSL gradient runs over the FULL trajectory, not over the
        // sampled camera-layer subset (camera-layer.js frame / (len - 1)).
        const int total = m_scene->frameCount;
        const double t = total > 1 ? double(view - 1) / (total - 1) : 0.0;
        const QColor base = QColor::fromHslF(0.76 - 0.3 * t, 0.65, 0.58);
        const bool current = view == currentView;
        const double emphasis = current ? 0.85 / 0.65 : 0.4 / 0.65;
        const ecvColor::Rgb col(
                quint8(std::min(255.0, base.red() * emphasis)),
                quint8(std::min(255.0, base.green() * emphasis)),
                quint8(std::min(255.0, base.blue() * emphasis)));
        // Official depth-proportional frustum scale + near clip against the
        // LIVE view camera (re-evaluated on every render by the Paint hook).
        double depth = 0.0;
        if (haveView) {
            const CCVector3d pos =
                    sensor->getRigidTransformation().getTranslationAsVec3D();
            depth = (pos - eye).dot(dir);
        }
        const bool visible =
                (!haveView || depth > nearClip) && !(following && current);
        const auto& ip = sensor->getIntrinsicParameters();
        // Glyph half-height at graphic scale 1 (ecvCameraSensorDisplay:
        // image width = pixelSize * arrayWidth / kBaseCameraWidth).
        const double halfHeight =
                double(ip.pixelSize_mm[0]) * ip.arrayHeight /
                (2.0 * ecvCameraSensorDisplay::kBaseCameraWidth);
        const float graphic =
                haveView && halfHeight > 1e-12
                        ? float(frustumWorldScale(depth) / halfHeight)
                        : sensor->getGraphicScale();
        // Guarded writes: the Paint hook re-enters on every render, and an
        // unconditional setter would flag a redraw forever.
        const ecvColor::Rgb& old = sensor->getFrameColor();
        if (old.r != col.r || old.g != col.g || old.b != col.b) {
            sensor->setFrameColor(col);
            sensor->setPlaneColor(col);
        }
        if (sensor->isVisible() != visible) sensor->setVisible(visible);
        if (std::abs(sensor->getGraphicScale() - graphic) > 1e-6f)
            sensor->setGraphicScale(graphic);
    }
}

void MultiViewReconSceneStudio::applyCameraPose() {
    ecvGenericGLDisplay* display =
            m_app ? m_app->getActiveGLDisplay() : nullptr;
    if (display == nullptr) return;
    ecvViewportParameters vp = display->getViewportParameters();
    vp.perspectiveView = true;
    vp.objectCenteredView = false;  // eye-centered: focal = eye + dir*dist
    // Official viewer camera: THREE.PerspectiveCamera(45, 1, .00001, 100).
    vp.fov_deg = 45.0f;
    vp.viewMat = ccGLMatrixd::FromQuaternion(m_smoothQuat);
    vp.setCameraCenter(m_smoothEye, /*autoUpdateFocal=*/false);
    vp.setFocalDistance(std::max(0.0001, m_smoothDistance));
    display->setViewportParameters(vp);
    // Official CameraLayer.update runs against the LIVE view every render:
    // re-evaluate the depth-proportional frustum scale / near clip for the
    // pose just applied, otherwise enter-camera keeps the far-view scale
    // and the trajectory frusta occlude the eye.
    updateCameraLayer();
    display->redraw();
}

void MultiViewReconSceneStudio::attachCameraView(QWidget* widget) {
    if (widget == m_cameraViewWidget) return;
    detachCameraView();
    m_cameraViewWidget = widget;
    if (widget) widget->installEventFilter(this);
}

void MultiViewReconSceneStudio::detachCameraView() {
    if (m_cameraViewWidget) m_cameraViewWidget->removeEventFilter(this);
    m_cameraViewWidget = nullptr;
}

void MultiViewReconSceneStudio::syncActiveView() {
    if (!hasScene()) return;
    ecvGenericGLDisplay* display =
            m_app ? m_app->getActiveGLDisplay() : nullptr;
    QWidget* widget = display ? display->asWidget() : nullptr;
    attachCameraView(widget);
    if (m_overlay && widget) m_overlay->rehost(widget);
}

void MultiViewReconSceneStudio::attachOverlay() {
    ecvGenericGLDisplay* display =
            m_app ? m_app->getActiveGLDisplay() : nullptr;
    QWidget* widget = display ? display->asWidget() : nullptr;
    if (widget == nullptr) return;
    if (!m_overlay) {
        m_overlay = new MultiViewReconSceneOverlay(this, widget);
    } else {
        m_overlay->rehost(widget);
    }
}

bool MultiViewReconSceneStudio::eventFilter(QObject* watched, QEvent* event) {
    // Official stopFollowing: any mouse / wheel interaction in the 3D
    // window hands the camera back to the user.
    if (watched == m_cameraViewWidget && followCamera() &&
        (event->type() == QEvent::MouseButtonPress ||
         event->type() == QEvent::MouseButtonDblClick ||
         event->type() == QEvent::Wheel)) {
        setFollowCamera(false);
    }
    // Official CameraLayer.update runs on every render frame: orbit / zoom
    // moves the live camera, so the depth-proportional frustum scale and
    // the near clip must be re-evaluated before each paint.
    if (watched == m_cameraViewWidget && event->type() == QEvent::Paint) {
        updateCameraLayer();
    }
    return QDockWidget::eventFilter(watched, event);
}

void MultiViewReconSceneStudio::updateCounters(qint64 dynamicVisible) {
    if (m_scene == nullptr) return;
    const int T = m_scene->frameCount;
    const bool progressive = m_progressive->isChecked();
    const int last = progressive ? m_current : T - 1;
    qint64 visible = dynamicVisible;
    if (m_motionScope != kMotionScopeCurrentOnly) {
        for (int g = 0; g <= last && g < m_staticKept.size(); ++g) {
            visible += m_staticKept[g].size();
        }
    }
    const int loaded = progressive ? m_current + 1 : T;
    if (visible == m_visiblePoints && loaded == m_framesLoaded) return;
    m_visiblePoints = visible;
    m_framesLoaded = loaded;
    m_visibleLabel->setText(tr("Visible points: %1").arg(visible));
    m_framesLoadedLabel->setText(
            tr("Frames loaded: %1 / %2").arg(loaded).arg(T));
    emit countersChanged();
}

void MultiViewReconSceneStudio::updatePreview() {
    if (m_scene == nullptr) return;
    const int g = m_current;
    QString timecode;
    if (g < m_scene->timestamps.size()) {
        timecode = QStringLiteral(" · %1 s").arg(m_scene->timestamps[g], 0, 'f',
                                                 2);
    }
    const int sourceIndex = m_scene->sourceFrameIndices.value(g, g);
    m_frameLabel->setText(tr("Frame %1 / %2 (source %3)%4")
                                  .arg(g + 1)
                                  .arg(m_scene->frameCount)
                                  .arg(sourceIndex)
                                  .arg(timecode));
}

void MultiViewReconSceneStudio::applyVisibility() {
    if (m_scene == nullptr || m_rootGroup == nullptr) return;
    if (!entitiesAlive()) {
        emit logMessage(
                tr("[MultiViewRecon] The scene entities were removed; "
                   "the studio detached."));
        reset();
        return;
    }
    paintVisibility();
}

void MultiViewReconSceneStudio::paintVisibility() {
    const int T = m_scene->frameCount;
    const int scope = m_motionScope;
    const bool progressive = m_progressive->isChecked();
    const int last = progressive ? m_current : T - 1;
    QVector<ccHObject*> refilled;
    // Static per-frame clouds (reveal + highlight).
    for (int g = 0; g < T; ++g) {
        ccPointCloud* cloud = m_frameClouds[g];
        if (cloud == nullptr) continue;
        const bool shown = scope != kMotionScopeCurrentOnly && g <= last;
        if (cloud->isVisible() != shown) cloud->setVisible(shown);
        const unsigned size = framePointSize(g);
        if (cloud->getPointSize() != size) cloud->setPointSize(size);
        if (m_highlight->isChecked() &&
            cloud->getMetaData(QStringLiteral("MultiViewRecon/Highlight"))
                            .toBool() != (g == m_current)) {
            fillFrameCloud(cloud, g, g == m_current);
            refilled.append(cloud);
        }
    }
    rebuildDynamic();
    if (m_scene->hasTracks) rebuildTracks();
    if (m_scene->hasTracks) rebuildHeads();
    updatePreview();
    // Counters share the precomputed kept tables (no extra point walk).
    qint64 dynamicVisible = 0;
    if (m_motionScope != kMotionScopeHidden) {
        const bool nativeOnly = m_motionScope == kMotionScopeCurrentOnly;
        for (int g : dynamicFrames()) {
            dynamicVisible +=
                    (nativeOnly ? m_dynamicNativeKept[g] : m_dynamicKept[g])
                            .size();
        }
    }
    updateCounters(dynamicVisible);
    // Same draw-gate owner as the host DB tree: a paused view must show
    // visibility toggles immediately, not on the next unrelated repaint.
    // The scope constructor CLEARS every redraw flag, so the rewritten pool
    // entities must be marked AFTER it (drawPointCloud only rebuilds an
    // existing actor when isRedraw() is set - without this the dynamic
    // clouds kept rendering their first-frame polydata forever).
    ecvRedrawScope redraw;
    for (ccHObject* cloud : refilled) redraw.markDirty(cloud);
    redraw.markDirty(m_dynamicCloud);
    redraw.markDirty(m_dynamicCurrentCloud);
    if (m_scene->hasTracks) {
        redraw.markDirty(m_trackFolder);
        redraw.markDirty(m_headCloud);
    }
}

void MultiViewReconSceneStudio::fillFrameCloud(ccPointCloud* cloud,
                                               int g,
                                               bool highlight) {
    const Frame& f = m_scene->frames[g];
    const QVector<int>& keptIdx = m_staticKept[g];
    cloud->clear();
    cloud->reserve(std::max(1, int(keptIdx.size())));
    for (int k : keptIdx) {
        cloud->addPoint(
                CCVector3(f.xyz[3 * k], f.xyz[3 * k + 1], f.xyz[3 * k + 2]));
    }
    if (cloud->reserveTheRGBTable()) {
        for (int k : keptIdx) {
            cloud->addRGBColor(frameRgb(g, k, highlight));
        }
        cloud->showColors(true);
    }
    cloud->setMetaData(QStringLiteral("MultiViewRecon/Highlight"), highlight);
    cloud->refreshBB();
    // Content rewrite: re-arm the VTK draw gate (refreshBB alone does not).
    cloud->setRedraw(true);
}

ecvColor::Rgb MultiViewReconSceneStudio::frameRgb(int g,
                                                  int k,
                                                  bool highlight) const {
    const Frame& f = m_scene->frames[g];
    if (!highlight) {
        return ecvColor::Rgb(f.rgb[3 * k], f.rgb[3 * k + 1], f.rgb[3 * k + 2]);
    }
    return ecvColor::Rgb(highlightChannel(f.rgb[3 * k]),
                         highlightChannel(f.rgb[3 * k + 1]),
                         highlightChannel(f.rgb[3 * k + 2]));
}

void MultiViewReconSceneStudio::rebuildStaticClouds() {
    fillStaticClouds();
    applyVisibility();
    // applyStyle's setOpacity clears the redraw flags and paintVisibility
    // only marks what IT rewrote: re-arm the whole static pool so the VTK
    // draw gate rebuilds the clouds whose budget / confidence content just
    // changed (checkEntityNeedUpdate skips unchanged ones).
    ecvRedrawScope scope({m_frameFolder});
}

void MultiViewReconSceneStudio::fillStaticClouds() {
    if (m_scene == nullptr || m_rootGroup == nullptr) return;
    const int T = m_scene->frameCount;
    // Budget -> per-frame local index lists (empty list = keep everything).
    m_budgetLocal = QVector<QVector<int>>(T);
    const QVector<int> budget = samplePointBudget(*m_scene, m_pointBudget);
    qint64 total = 0;
    for (const Frame& f : m_scene->frames) total += f.xyz.size() / 3;
    if (qint64(budget.size()) < total) {
        qint64 base = 0;
        int cursor = 0;
        for (int g = 0; g < T; ++g) {
            const int n = m_scene->frames[g].xyz.size() / 3;
            QVector<int>& local = m_budgetLocal[g];
            local.reserve(n / 2 + 1);
            for (; cursor < budget.size() && budget[cursor] < base + n;
                 ++cursor) {
                local.append(int(budget[cursor] - base));
            }
            base += n;
        }
    }
    precomputeKept();
    for (int g = 0; g < T; ++g) {
        fillFrameCloud(m_frameClouds[g], g,
                       m_highlight->isChecked() && g == m_current);
    }
    applyStyle();
}

void MultiViewReconSceneStudio::precomputeKept() {
    const int T = m_scene->frameCount;
    m_staticKept = QVector<QVector<int>>(T);
    m_dynamicKept = QVector<QVector<int>>(T);
    m_dynamicNativeKept = QVector<QVector<int>>(T);
    m_dynamicRgb = QVector<QVector<quint8>>(T);
    for (int g = 0; g < T; ++g) {
        const Frame& f = m_scene->frames[g];
        const int n = f.xyz.size() / 3;
        const QVector<int>& local = m_budgetLocal[g];
        // One gate walk per filter change; ticks only read these tables.
        auto visit = [&](int k) {
            if (f.conf[k] < m_confThreshold) return;
            if (f.motion[k] == 0) {
                m_staticKept[g].append(k);
                return;
            }
            m_dynamicKept[g].append(k);
            if (f.motion[k] & 1) m_dynamicNativeKept[g].append(k);
            m_dynamicRgb[g].append(f.rgb[3 * k]);
            m_dynamicRgb[g].append(f.rgb[3 * k + 1]);
            m_dynamicRgb[g].append(f.rgb[3 * k + 2]);
        };
        if (local.isEmpty()) {
            for (int k = 0; k < n; ++k) visit(k);
        } else {
            for (int k : local) visit(k);
        }
    }
}

QVector<int> MultiViewReconSceneStudio::dynamicFrames() const {
    const int T = m_scene->frameCount;
    QVector<int> frames;
    switch (m_motionScope) {
        case kMotionScopeCurrent:
        case kMotionScopeCurrentOnly:
            frames.append(m_current);
            break;
        case kMotionScopeAll:
            for (int g = 0;
                 g <= (m_progressive->isChecked() ? m_current : T - 1); ++g) {
                frames.append(g);
            }
            break;
        default:
            break;
    }
    return frames;
}

void MultiViewReconSceneStudio::rebuildDynamic() {
    if (m_dynamicCloud == nullptr || m_dynamicCurrentCloud == nullptr) return;
    const QVector<int> frames = dynamicFrames();
    const bool nativeOnly = m_motionScope == kMotionScopeCurrentOnly;
    const bool highlight = m_highlight->isChecked();
    // Split the scope into the current frame (own pool cloud, official
    // x1.6 emphasis in EVERY scope) and the remaining frames.
    QVector<int> other;
    QVector<int> current;
    for (int g : frames) {
        if (g == m_current) {
            current.append(g);
        } else {
            other.append(g);
        }
    }
    const bool shown = m_motionScope != kMotionScopeHidden;
    auto fill = [&](ccPointCloud* cloud, const QVector<int>& part,
                    bool emphasize) {
        int count = 0;
        for (int g : part) {
            count += (nativeOnly ? m_dynamicNativeKept[g] : m_dynamicKept[g])
                             .size();
        }
        cloud->clear();
        // An empty visible cloud is a display/pick hazard: hide it instead.
        cloud->setVisible(shown && count > 0);
        if (count == 0) return;
        cloud->reserve(count);
        for (int g : part) {
            const Frame& f = m_scene->frames[g];
            const QVector<int>& idx =
                    nativeOnly ? m_dynamicNativeKept[g] : m_dynamicKept[g];
            for (int k : idx) {
                cloud->addPoint(CCVector3(f.xyz[3 * k], f.xyz[3 * k + 1],
                                          f.xyz[3 * k + 2]));
            }
        }
        if (cloud->reserveTheRGBTable()) {
            for (int g : part) {
                if (nativeOnly) {
                    // Native subset: colors straight from the frame table.
                    for (int k : m_dynamicNativeKept[g]) {
                        cloud->addRGBColor(frameRgb(g, k, emphasize));
                    }
                    continue;
                }
                const QVector<quint8>& rgb = m_dynamicRgb[g];
                for (int i = 0; i < rgb.size(); i += 3) {
                    if (emphasize) {
                        cloud->addRGBColor(
                                ecvColor::Rgb(highlightChannel(rgb[i]),
                                              highlightChannel(rgb[i + 1]),
                                              highlightChannel(rgb[i + 2])));
                    } else {
                        cloud->addRGBColor(
                                ecvColor::Rgb(rgb[i], rgb[i + 1], rgb[i + 2]));
                    }
                }
            }
            cloud->showColors(true);
        }
        const double size = m_pointSize * (emphasize ? 1.6 : 1.0);
        cloud->setPointSize(unsigned(std::max(1, int(std::lround(size)))));
        cloud->refreshBB();
        // Content rewrite: re-arm the VTK draw gate so the actor picks up
        // the new points (the cloud stays visible across frames).
        cloud->setRedraw(true);
    };
    fill(m_dynamicCloud, other, false);
    fill(m_dynamicCurrentCloud, current, highlight);
}

QVector<QVector<int>> MultiViewReconSceneStudio::trailSegments(int q) const {
    const TrackArrays& t = m_scene->tracks;
    const int T = t.frameCount;
    const int Q = t.queryCount;
    const bool full = m_fullTrajectories->isChecked();
    const int upper = full ? T - 1 : m_current;
    int lower = 0;
    if (!full && m_current < m_scene->timestamps.size()) {
        const double t0 = m_scene->timestamps[m_current] - m_trailSeconds;
        while (lower < upper && lower < m_scene->timestamps.size() &&
               m_scene->timestamps[lower] < t0) {
            ++lower;
        }
    }
    QVector<QVector<int>> segments;
    QVector<int> run;
    for (int f = lower; f <= upper; ++f) {
        const size_t o = (size_t)f * Q + (size_t)q;
        const bool ok = t.valid[o] != 0 && std::isfinite(t.confidence[o]) &&
                        t.confidence[o] >= m_trackConfidence;
        if (ok) {
            run.append(f);
        } else if (!run.isEmpty()) {
            if (run.size() >= 2) segments.append(run);
            run.clear();
        }
    }
    if (run.size() >= 2) segments.append(run);
    return segments;
}

void MultiViewReconSceneStudio::rebuildTracks() {
    if (m_trackFolder == nullptr) return;
    const TrackArrays& t = m_scene->tracks;
    const int Q = t.queryCount;
    const int active = std::min(m_trackCount, Q);
    const bool shown = m_trajectories->isChecked();
    // Hidden trajectories need no geometry: skip the per-tick vertex and
    // polyline rebuild (and the VTK actor re-upload) while invisible.
    if (!shown) {
        for (ccPolyline* poly : m_trackPolys) poly->setVisible(false);
        return;
    }
    const bool full = m_fullTrajectories->isChecked();
    int used = 0;
    for (int a = 0; a < active; ++a) {
        const int q = m_queryRanks[a];
        const ecvColor::Rgb color(m_queryColors[3 * q],
                                  m_queryColors[3 * q + 1],
                                  m_queryColors[3 * q + 2]);
        for (const QVector<int>& segment : trailSegments(q)) {
            ccPolyline* poly;
            if (used < m_trackPolys.size()) {
                poly = m_trackPolys[used];
            } else {
                // Pool growth happens in the first ticks only (segments of
                // the active tracks), never per frame afterwards.
                poly = makePolyline(QStringLiteral("MultiViewRecon_Track_%1_%2")
                                            .arg(a)
                                            .arg(m_modelTag));
                m_trackFolder->addChild(poly);
                m_trackPolys.append(poly);
            }
            ++used;
            ccPointCloud* vertices = m_trackVertices[used - 1];
            const unsigned n = static_cast<unsigned>(segment.size());
            // Official trail fade is per-vertex ALPHA (dynamic-tracks.js
            // vOpacity = uOpacity .8 * (.15 + .85 * clamp(1 - age/tail))):
            // ccPolyline renders the vertex RGBA of its associated cloud,
            // so every vertex carries its own recency alpha exactly.
            const double tail = std::max(0.001, m_trailSeconds);
            const bool timed = !full && m_current < m_scene->timestamps.size();
            auto vertexColor = [&](int i) {
                double fade = 1.0;
                if (timed && segment[i] < m_scene->timestamps.size()) {
                    const double age = m_scene->timestamps[m_current] -
                                       m_scene->timestamps[segment[i]];
                    const double fresh =
                            std::max(0.0, std::min(1.0, 1.0 - age / tail));
                    fade = 0.15 + 0.85 * fresh;
                }
                return ecvColor::Rgba(color.r, color.g, color.b,
                                      quint8(255.0 * 0.8 * fade));
            };
            if (vertices->size() == n && poly->size() == n) {
                // Steady-state trail slide: the window keeps its vertex
                // count, so overwrite coordinates and RGBA in place. The
                // clear()+refill pattern released and reallocated every
                // table each tick, and clear() fires a heavyweight
                // notifyGeometryUpdate (viewport invalidation, 3D-layer
                // deprecation, BBox actor removal, VBO release) per track.
                for (unsigned i = 0; i < n; ++i) {
                    const float* w = t.worldXyz.constData() +
                                     ((size_t)segment[i] * Q + (size_t)q) * 3;
                    *const_cast<CCVector3*>(vertices->getPointPersistentPtr(
                            i)) = CCVector3(w[0], w[1], w[2]);
                    vertices->setPointColor(size_t(i), vertexColor(int(i)));
                }
                vertices->pointsHaveChanged();
                vertices->refreshBB();
            } else {
                // Vertex count changed (trail grew / shrank / new segment):
                // reallocate and rebuild the index table.
                vertices->clear();
                vertices->reserve(std::max(1u, n));
                for (int f : segment) {
                    const float* w = t.worldXyz.constData() +
                                     ((size_t)f * Q + (size_t)q) * 3;
                    vertices->addPoint(CCVector3(w[0], w[1], w[2]));
                }
                // setPointColor addresses existing entries: grow the color
                // table to the point count (reserve alone only sets
                // capacity).
                vertices->resizeTheRGBTable();
                for (unsigned i = 0; i < n; ++i) {
                    vertices->setPointColor(size_t(i), vertexColor(int(i)));
                }
                poly->clear();
                poly->addPointIndex(0, n);
            }
            poly->setColor(color);
            poly->setVisible(shown);
            // Vertex rewrite: re-arm the polyline draw gate. The playback
            // ecvRedrawScope owns viewport invalidation and the redraw, so
            // no per-track notifyGeometryUpdate is needed here.
            poly->setRedraw(true);
        }
    }
    for (int i = used; i < m_trackPolys.size(); ++i) {
        m_trackPolys[i]->setVisible(false);
    }
}

void MultiViewReconSceneStudio::refreshTrackLayer(bool withHeads) {
    rebuildTracks();
    if (withHeads) rebuildHeads();
    // Direct slider / toggle callers have no playback redraw scope: arm
    // the draw gate and refresh every view here (rebuildTracks no longer
    // fires a per-track notifyGeometryUpdate).
    ecvRedrawScope redraw;
    redraw.markDirty(m_trackFolder);
    if (withHeads) redraw.markDirty(m_headCloud);
}

void MultiViewReconSceneStudio::rebuildHeads() {
    if (m_headCloud == nullptr) return;
    const TrackArrays& t = m_scene->tracks;
    const int Q = t.queryCount;
    const int active = std::min(m_trackCount, Q);
    const bool shown = m_trajectories->isChecked();
    if (!shown) {
        m_headCloud->setVisible(false);
        return;
    }
    m_headCloud->clear();
    m_headCloud->reserve(std::max(1, active));
    for (int a = 0; a < active; ++a) {
        const int q = m_queryRanks[a];
        const size_t o = (size_t)m_current * Q + (size_t)q;
        if (t.valid[o] == 0 || !std::isfinite(t.confidence[o]) ||
            t.confidence[o] < m_trackConfidence) {
            continue;
        }
        const float* w = t.worldXyz.constData() + o * 3;
        m_headCloud->addPoint(CCVector3(w[0], w[1], w[2]));
    }
    if (m_headCloud->reserveTheRGBTable()) {
        for (int a = 0; a < active; ++a) {
            const int q = m_queryRanks[a];
            const size_t o = (size_t)m_current * Q + (size_t)q;
            if (t.valid[o] == 0 || !std::isfinite(t.confidence[o]) ||
                t.confidence[o] < m_trackConfidence) {
                continue;
            }
            m_headCloud->addRGBColor(ecvColor::Rgb(m_queryColors[3 * q],
                                                   m_queryColors[3 * q + 1],
                                                   m_queryColors[3 * q + 2]));
        }
        m_headCloud->showColors(true);
    }
    m_headCloud->setVisible(shown);
    m_headCloud->refreshBB();
    // Content rewrite: re-arm the VTK draw gate (heads move every frame).
    m_headCloud->setRedraw(true);
}

void MultiViewReconSceneStudio::exportPly() {
    if (m_scene == nullptr) return;
    const QString path = QFileDialog::getSaveFileName(
            this, tr("Export scene PLY"),
            QStringLiteral("%1.ply").arg(m_scene->sourceLabel.isEmpty()
                                                 ? QStringLiteral("pi4_scene")
                                                 : m_scene->sourceLabel),
            QStringLiteral("PLY (*.ply)"));
    if (path.isEmpty()) return;
    QString error;
    if (MultiViewReconSceneExport::writePreviewPly(*m_scene, path, &error)) {
        m_statusLabel->setText(tr("Wrote %1 (%2 points)")
                                       .arg(QFileInfo(path).fileName())
                                       .arg(m_scene->previewXyz.size() / 3));
        emit logMessage(
                tr("[MultiViewRecon] Scene PLY exported: %1").arg(path));
    } else {
        m_statusLabel->setText(error);
        emit logMessage(tr("[Error] Scene PLY export failed: %1").arg(error));
    }
}

void MultiViewReconSceneStudio::exportSceneZip() {
    if (m_scene == nullptr) return;
    const QString path = QFileDialog::getSaveFileName(
            this, tr("Export pi4_scene_v1 bundle"),
            QStringLiteral("%1.zip").arg(m_scene->sourceLabel.isEmpty()
                                                 ? QStringLiteral("pi4_scene")
                                                 : m_scene->sourceLabel),
            QStringLiteral("ZIP (*.zip)"));
    if (path.isEmpty()) return;
    QString error;
    if (MultiViewReconSceneExport::writeSceneZip(*m_scene, path, &error)) {
        m_statusLabel->setText(tr("Wrote %1").arg(QFileInfo(path).fileName()));
        emit logMessage(tr("[MultiViewRecon] pi4_scene_v1 bundle exported: %1")
                                .arg(path));
    } else {
        m_statusLabel->setText(error);
        emit logMessage(tr("[Error] Scene ZIP export failed: %1").arg(error));
    }
}
