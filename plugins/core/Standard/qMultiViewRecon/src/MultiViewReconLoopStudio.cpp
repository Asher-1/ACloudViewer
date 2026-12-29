// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconLoopStudio.h"

#include <CVLog.h>
#include <ecvCameraSensor.h>
#include <ecvGenericGLDisplay.h>
#include <ecvHObjectCaster.h>
#include <ecvMainAppInterface.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvRedrawScope.h>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMainWindow>
#include <QPushButton>
#include <QScrollArea>
#include <QSlider>
#include <QSpinBox>
#include <QVBoxLayout>
#include <QtConcurrent>
#include <algorithm>
#include <cmath>
#include <memory>

#include "MultiViewReconLoopFilter.h"
#include "MultiViewReconLoopMerge.h"
#include "MultiViewReconLoopState.h"
#include "QtCompat.h"
#include "aicore/runtime_capi.h"
#include "ecvAssetIntegrity.h"
#include "ecvModelDownloader.h"

namespace {

constexpr int kBasePassIntervalMs = 700;
constexpr int kDefaultPointSize = 2;

bool parseLoopExportFormat(const QVariant& value,
                           MultiViewReconLoopExport::Format* format) {
    if (format == nullptr) return false;
    if (qtCompatVariantIsString(value)) {
        const QString name = value.toString().trimmed().toLower();
        if (name == QStringLiteral("npz") || name == QStringLiteral("numpy")) {
            *format = MultiViewReconLoopExport::Format::Npz;
        } else if (name == QStringLiteral("glb") ||
                   name == QStringLiteral("scene")) {
            *format = MultiViewReconLoopExport::Format::Glb;
        } else if (name == QStringLiteral("colmap")) {
            *format = MultiViewReconLoopExport::Format::Colmap;
        } else if (name == QStringLiteral("tum")) {
            *format = MultiViewReconLoopExport::Format::Tum;
        } else if (name == QStringLiteral("trajectory_npz") ||
                   name == QStringLiteral("trajectory")) {
            *format = MultiViewReconLoopExport::Format::TrajectoryNpz;
        } else {
            return false;
        }
        return true;
    }
    switch (value.toInt()) {
        case 0:
            *format = MultiViewReconLoopExport::Format::Npz;
            return true;
        case 1:
            *format = MultiViewReconLoopExport::Format::Glb;
            return true;
        case 2:
            *format = MultiViewReconLoopExport::Format::Colmap;
            return true;
        case 3:
            *format = MultiViewReconLoopExport::Format::Tum;
            return true;
        case 4:
            *format = MultiViewReconLoopExport::Format::TrajectoryNpz;
            return true;
        default:
            return false;
    }
}

QSlider* makeSlider(
        double min, double max, double step, double value, double scale) {
    auto* s = new QSlider(Qt::Horizontal);
    s->setMinimum(int(std::lround(min * scale)));
    s->setMaximum(int(std::lround(max * scale)));
    s->setSingleStep(int(std::lround(step * scale)));
    s->setPageStep(int(std::lround(step * scale * 10)));
    s->setValue(int(std::lround(value * scale)));
    return s;
}

}  // namespace

MultiViewReconLoopStudio::MultiViewReconLoopStudio(ecvMainAppInterface* app,
                                                   QMainWindow* parent)
    : QDockWidget(parent), m_app(app), m_mainWindow(parent) {
    setObjectName(QStringLiteral("MultiViewReconLoopStudioDock"));
    setWindowTitle(tr("LoopMap Studio"));
    setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea |
                    Qt::BottomDockWidgetArea);

    auto* content = new QWidget(this);
    auto* outer = new QVBoxLayout(content);
    outer->setContentsMargins(6, 6, 6, 6);
    outer->setSpacing(6);

    // ---- fixed playback row (never scrolled) ---------------------------
    auto* playback = new QHBoxLayout;
    m_playButton = new QPushButton(tr("Play"), content);
    m_playButton->setCheckable(true);
    m_playButton->setMinimumWidth(72);
    m_playButton->setObjectName(QStringLiteral("loopStudioPlay"));
    m_playButton->setToolTip(
            tr("Loops through the decoded refinement passes. Enable 'Decode "
               "all passes' (or list extra passes) in the LoopMap page so "
               "more than K_stop is decoded."));
    m_passSlider = new QSlider(Qt::Horizontal, content);
    m_passSlider->setObjectName(QStringLiteral("loopStudioPassSlider"));
    m_passSlider->setMinimum(0);
    m_passSlider->setMaximum(0);
    m_passLabel = new QLabel(QStringLiteral("-"), content);
    m_passLabel->setObjectName(QStringLiteral("loopStudioPassLabel"));
    m_passLabel->setMinimumWidth(150);
    playback->addWidget(m_playButton);
    playback->addWidget(m_passSlider, 1);
    playback->addWidget(m_passLabel);
    outer->addLayout(playback);

    auto* speedRow = new QHBoxLayout;
    speedRow->addWidget(new QLabel(tr("Speed"), content));
    m_speedCombo = new QComboBox(content);
    m_speedCombo->setObjectName(QStringLiteral("loopStudioSpeed"));
    m_speedCombo->addItem(QStringLiteral("0.5x"), 0.5);
    m_speedCombo->addItem(QStringLiteral("1x"), 1.0);
    m_speedCombo->addItem(QStringLiteral("2x"), 2.0);
    m_speedCombo->setCurrentIndex(1);
    speedRow->addWidget(m_speedCombo);
    speedRow->addStretch(1);
    outer->addLayout(speedRow);

    auto* scroll = new QScrollArea(content);
    scroll->setWidgetResizable(true);
    auto* body = new QWidget(scroll);
    auto* layout = new QVBoxLayout(body);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(6);

    auto* passGroup = new QGroupBox(tr("Iteration"), body);
    auto* passLayout = new QVBoxLayout(passGroup);
    m_statsLabel = new QLabel(tr("Pass: -"), passGroup);
    m_statsLabel->setObjectName(QStringLiteral("loopStudioStats"));
    m_statsLabel->setWordWrap(true);
    m_detailLabel = new QLabel(tr("Points: - | Cameras: -"), passGroup);
    m_detailLabel->setObjectName(QStringLiteral("loopStudioDetail"));
    m_detailLabel->setWordWrap(true);
    m_showCamerasCheck = new QCheckBox(tr("Show cameras"), passGroup);
    m_showCamerasCheck->setChecked(true);
    m_showCamerasCheck->setObjectName(QStringLiteral("loopStudioShowCameras"));
    m_trajectoryLegend =
            new QLabel(tr("Trajectory colors: ground truth = charcoal, "
                          "reconstructed = red (#d62839)"),
                       passGroup);
    m_trajectoryLegend->setObjectName(
            QStringLiteral("loopStudioTrajectoryLegend"));
    m_trajectoryLegend->setWordWrap(true);
    m_trajectoryLegend->setVisible(false);
    auto* continueRow = new QHBoxLayout;
    continueRow->addWidget(new QLabel(tr("More passes"), passGroup));
    m_morePassesSpin = new QSpinBox(passGroup);
    m_morePassesSpin->setObjectName(QStringLiteral("loopStudioMorePasses"));
    m_morePassesSpin->setRange(1, 64);
    m_morePassesSpin->setValue(4);
    continueRow->addWidget(m_morePassesSpin);
    m_continueButton = new QPushButton(tr("Continue the loop"), passGroup);
    m_continueButton->setObjectName(QStringLiteral("loopStudioContinue"));
    m_continueButton->setToolTip(
            tr("Run further refinement passes (upstream Continue the loop); "
               "the run continues to the shown pass count plus More passes."));
    continueRow->addWidget(m_continueButton);
    passLayout->addWidget(m_statsLabel);
    passLayout->addWidget(m_detailLabel);
    passLayout->addWidget(m_showCamerasCheck);
    passLayout->addWidget(m_trajectoryLegend);
    passLayout->addLayout(continueRow);
    m_overwriteBanner = new QWidget(passGroup);
    m_overwriteBanner->setObjectName(
            QStringLiteral("loopStudioOverwriteBanner"));
    auto* overwriteLayout = new QVBoxLayout(m_overwriteBanner);
    overwriteLayout->setContentsMargins(0, 0, 0, 0);
    m_overwriteLabel = new QLabel(
            tr("The current in-memory result has not been exported. "
               "Continuing will replace it. Export first to keep it, or "
               "continue without exporting."),
            m_overwriteBanner);
    m_overwriteLabel->setObjectName(QStringLiteral("loopStudioOverwriteText"));
    m_overwriteLabel->setWordWrap(true);
    overwriteLayout->addWidget(m_overwriteLabel);
    auto* overwriteRow = new QHBoxLayout;
    m_overwriteExportButton = new QPushButton(tr("Export"), m_overwriteBanner);
    m_overwriteExportButton->setObjectName(
            QStringLiteral("loopStudioOverwriteExport"));
    m_overwriteConfirmButton = new QPushButton(tr("Continue without exporting"),
                                               m_overwriteBanner);
    m_overwriteConfirmButton->setObjectName(
            QStringLiteral("loopStudioOverwriteConfirm"));
    m_overwriteCancelButton = new QPushButton(tr("Cancel"), m_overwriteBanner);
    m_overwriteCancelButton->setObjectName(
            QStringLiteral("loopStudioOverwriteCancel"));
    overwriteRow->addWidget(m_overwriteExportButton);
    overwriteRow->addWidget(m_overwriteConfirmButton);
    overwriteRow->addWidget(m_overwriteCancelButton);
    overwriteRow->addStretch(1);
    overwriteLayout->addLayout(overwriteRow);
    m_overwriteBanner->setVisible(false);
    passLayout->addWidget(m_overwriteBanner);
    layout->addWidget(passGroup);

    auto* styleGroup = new QGroupBox(tr("Display"), body);
    auto* styleLayout = new QVBoxLayout(styleGroup);
    auto addSliderRow = [&](const QString& title, QSlider*& slider,
                            QLabel*& label, double min, double max, double step,
                            double value, double scale,
                            const QString& objectName) {
        auto* row = new QHBoxLayout;
        row->addWidget(new QLabel(title, styleGroup));
        slider = makeSlider(min, max, step, value, scale);
        slider->setObjectName(objectName);
        label = new QLabel(QString::number(value, 'f', scale > 10 ? 1 : 2),
                           styleGroup);
        label->setMinimumWidth(48);
        row->addWidget(slider, 1);
        row->addWidget(label);
        styleLayout->addLayout(row);
    };
    addSliderRow(tr("Point size"), m_pointSizeSlider, m_pointSizeLabel, 0.5,
                 10.0, 0.5, m_pointSize, 10.0,
                 QStringLiteral("loopStudioPointSize"));
    addSliderRow(tr("Opacity"), m_opacitySlider, m_opacityLabel, 0.0, 1.0, 0.05,
                 m_opacity, 100.0, QStringLiteral("loopStudioOpacity"));
    layout->addWidget(styleGroup);

    auto* filterGroup = new QGroupBox(tr("Viewer filters"), body);
    auto* filterLayout = new QVBoxLayout(filterGroup);
    m_maskSkyCheck = new QCheckBox(tr("Mask sky"), filterGroup);
    m_maskSkyCheck->setObjectName(QStringLiteral("loopStudioMaskSky"));
    m_maskSkyCheck->setChecked(true);  // upstream Gradio default
    m_maskSkyCheck->setToolTip(
            tr("Upstream sky segmentation filter (native SkySeg GGUF); the "
               "model downloads through the shared cache when missing."));
    m_filterBlackCheck =
            new QCheckBox(tr("Filter black background"), filterGroup);
    m_filterBlackCheck->setObjectName(QStringLiteral("loopStudioFilterBlack"));
    m_filterBlackCheck->setToolTip(
            tr("Drop near-black pixels (upstream filter_black_background)."));
    m_filterWhiteCheck =
            new QCheckBox(tr("Filter white background"), filterGroup);
    m_filterWhiteCheck->setObjectName(QStringLiteral("loopStudioFilterWhite"));
    m_filterWhiteCheck->setToolTip(
            tr("Drop near-white pixels (upstream filter_white_background)."));
    m_filterEdgesCheck = new QCheckBox(tr("Filter edges"), filterGroup);
    m_filterEdgesCheck->setObjectName(QStringLiteral("loopStudioFilterEdges"));
    m_filterEdgesCheck->setChecked(true);  // upstream Gradio default
    m_filterEdgesCheck->setToolTip(
            tr("Drop depth/normal discontinuities (upstream filter_edges)."));
    auto* frameRow = new QHBoxLayout;
    frameRow->addWidget(new QLabel(tr("Frames"), filterGroup));
    m_frameCombo = new QComboBox(filterGroup);
    m_frameCombo->setObjectName(QStringLiteral("loopStudioFrames"));
    m_frameCombo->setToolTip(
            tr("Show one input frame's points in the viewer and .glb export "
               "(upstream Frames dropdown); All keeps every view."));
    m_frameCombo->addItem(tr("All"), -1);
    frameRow->addWidget(m_frameCombo, 1);
    filterLayout->addWidget(m_maskSkyCheck);
    filterLayout->addWidget(m_filterBlackCheck);
    filterLayout->addWidget(m_filterWhiteCheck);
    filterLayout->addWidget(m_filterEdgesCheck);
    filterLayout->addLayout(frameRow);
    layout->addWidget(filterGroup);

    auto* exportGroup = new QGroupBox(tr("Export selected pass"), body);
    auto* exportLayout = new QVBoxLayout(exportGroup);
    m_exportFormatCombo = new QComboBox(exportGroup);
    m_exportFormatCombo->setObjectName(
            QStringLiteral("loopStudioExportFormat"));
    for (MultiViewReconLoopExport::Format format :
         {MultiViewReconLoopExport::Format::Npz,
          MultiViewReconLoopExport::Format::Glb,
          MultiViewReconLoopExport::Format::Colmap,
          MultiViewReconLoopExport::Format::Tum,
          MultiViewReconLoopExport::Format::TrajectoryNpz}) {
        m_exportFormatCombo->addItem(
                MultiViewReconLoopExport::displayName(format), int(format));
    }
    exportLayout->addWidget(m_exportFormatCombo);
    m_exportButton = new QPushButton(tr("Export..."), exportGroup);
    m_exportButton->setObjectName(QStringLiteral("loopStudioExport"));
    exportLayout->addWidget(m_exportButton);
    m_statusLabel = new QLabel(tr("No LoopMap result."), exportGroup);
    m_statusLabel->setObjectName(QStringLiteral("loopStudioStatus"));
    m_statusLabel->setWordWrap(true);
    exportLayout->addWidget(m_statusLabel);
    m_autoSaveStatusLabel = new QLabel(tr("Auto-save: off"), exportGroup);
    m_autoSaveStatusLabel->setObjectName(
            QStringLiteral("loopStudioAutoSaveStatus"));
    m_autoSaveStatusLabel->setWordWrap(true);
    exportLayout->addWidget(m_autoSaveStatusLabel);
    layout->addWidget(exportGroup);
    layout->addStretch(1);

    scroll->setWidget(body);
    outer->addWidget(scroll, 1);
    setWidget(content);

    connect(&m_timer, &QTimer::timeout, this, &MultiViewReconLoopStudio::tick);
    connect(m_playButton, &QPushButton::clicked, this,
            [this](bool checked) { setPlaying(checked); });
    connect(m_passSlider, &QSlider::valueChanged, this,
            &MultiViewReconLoopStudio::setCurrent);
    connect(m_passSlider, &QSlider::sliderPressed, this,
            &MultiViewReconLoopStudio::beginScrub);
    connect(m_passSlider, &QSlider::sliderReleased, this,
            &MultiViewReconLoopStudio::endScrub);
    connect(m_speedCombo, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int) {
                m_speed = std::max(0.1, m_speedCombo->currentData().toDouble());
                if (m_playing) {
                    m_timer.setInterval(
                            std::max(100, int(kBasePassIntervalMs / m_speed)));
                }
            });
    connect(m_showCamerasCheck, &QCheckBox::toggled, this,
            &MultiViewReconLoopStudio::setShowCameras);
    connect(m_pointSizeSlider, &QSlider::valueChanged, this, [this](int v) {
        m_pointSize = v / 10.0;
        m_pointSizeLabel->setText(QString::number(m_pointSize, 'f', 1));
        applyStyle();
    });
    connect(m_opacitySlider, &QSlider::valueChanged, this, [this](int v) {
        m_opacity = v / 100.0;
        m_opacityLabel->setText(QString::number(m_opacity, 'f', 2));
        applyStyle();
    });
    const auto filterToggled = [this](bool on) {
        Q_UNUSED(on);
        if (m_maskSkyCheck != nullptr && m_maskSkyCheck->isChecked())
            m_skyUnavailable = false;
        ++m_filterEpoch;
        applyViewerFilters();
        updateLabels();
    };
    connect(m_maskSkyCheck, &QCheckBox::toggled, this, filterToggled);
    connect(m_filterBlackCheck, &QCheckBox::toggled, this, filterToggled);
    connect(m_filterWhiteCheck, &QCheckBox::toggled, this, filterToggled);
    connect(m_filterEdgesCheck, &QCheckBox::toggled, this, filterToggled);
    connect(m_continueButton, &QPushButton::clicked, this, [this]() {
        if (!hasPasses()) return;
        const int morePasses = m_morePassesSpin->value();
        if (needsOverwritePrompt()) {
            showOverwriteBanner(OverwriteContinue, morePasses);
            return;
        }
        emit continueLoopRequested(morePasses);
    });
    connect(m_overwriteExportButton, &QPushButton::clicked, this,
            &MultiViewReconLoopStudio::onOverwriteExport);
    connect(m_overwriteConfirmButton, &QPushButton::clicked, this,
            &MultiViewReconLoopStudio::onOverwriteConfirm);
    connect(m_overwriteCancelButton, &QPushButton::clicked, this,
            &MultiViewReconLoopStudio::onOverwriteCancel);
    connect(m_frameCombo, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int index) {
                const int value =
                        m_frameCombo != nullptr
                                ? m_frameCombo->itemData(index).toInt()
                                : -1;
                if (m_frameIndex == value) return;
                m_frameIndex = value;
                ++m_filterEpoch;
                applyViewerFilters();
                updateLabels();
            });
    connect(m_exportFormatCombo,
            qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int) { updateExportAvailability(); });
    connect(m_exportButton, &QPushButton::clicked, this,
            &MultiViewReconLoopStudio::exportCurrent);

    // Closing the window or quitting must not wait on background sky masks
    // or keep auto-play rebuilding pass clouds while the app tears down.
    const auto shutdownStudio = [this]() {
        setPlaying(false);
        cancelSkyMaskCompute();
    };
    if (QCoreApplication* app = QCoreApplication::instance()) {
        connect(app, &QCoreApplication::aboutToQuit, this, shutdownStudio);
        if (auto* guiApp = qobject_cast<QGuiApplication*>(app)) {
            connect(guiApp, &QGuiApplication::lastWindowClosed, this,
                    shutdownStudio);
        }
    }

    setEnabled(false);
}

MultiViewReconLoopStudio::~MultiViewReconLoopStudio() {
    if (m_skyDownloader != nullptr && m_skyDownloader->isBusy())
        m_skyDownloader->cancel();
    // Never block teardown on the whole multi-view SkySeg pass: the job
    // checks this flag between views and an in-flight inference aborts at
    // the next graph node.
    cancelSkyMaskCompute();
    if (m_skyWatcher != nullptr && m_skyWatcher->isRunning())
        m_skyWatcher->waitForFinished();
    reset();
}

bool MultiViewReconLoopStudio::setPasses(const MultiViewReconResult& result,
                                         ccHObject* rootGroup,
                                         ccHObject* passFolder,
                                         const QString& modelTag,
                                         const CCVector3d& globalShift) {
    reset();
    if (result.loopPasses.isEmpty() || result.viewCount <= 0) {
        return false;
    }
    m_hasResult = true;
    m_modelTag = modelTag;
    m_globalShift = globalShift;
    m_rootGroup = rootGroup;
    m_passFolder = passFolder;
    // Trimmed copy: the studio owns the pass/export data but not the merged
    // cloud (already in the DB) or per-view rasters.
    m_result.viewCount = result.viewCount;
    m_result.denseWidth = result.denseWidth;
    m_result.denseHeight = result.denseHeight;
    m_result.architecture = result.architecture;
    m_result.modelPath = result.modelPath;
    m_result.modelVariant = result.modelVariant;
    m_result.resolvedDevice = result.resolvedDevice;
    m_result.sourcePath = result.sourcePath;
    m_result.sourceLabel = result.sourceLabel;
    m_result.sourceFps = result.sourceFps;
    m_result.sourceFrameIndices = result.sourceFrameIndices;
    m_result.frameLabels = result.frameLabels;
    m_result.loopStopStep = result.loopStopStep;
    m_result.loopStopped = result.loopStopped;
    m_result.loopExecutedSteps = result.loopExecutedSteps;
    m_result.loopMaxSteps = result.loopMaxSteps;
    m_result.loopSignals = result.loopSignals;
    m_result.loopPasses = result.loopPasses;
    m_result.loopImages = result.loopImages;
    m_result.loopSlam = result.loopSlam;
    m_result.loopSourceFrameCount = result.loopSourceFrameCount;
    m_result.loopKeyframePositions = result.loopKeyframePositions;
    m_result.loopTimestamps = result.loopTimestamps;
    m_result.loopTimestampSource = result.loopTimestampSource;
    m_result.loopSequenceLabels = result.loopSequenceLabels;
    m_result.gtTrajectoryPoints = result.gtTrajectoryPoints;
    m_result.referenceFrame = result.referenceFrame;
    m_result.referenceScale = result.referenceScale;
    for (int k = 0; k < 3; ++k) {
        m_result.referenceOffset[k] = result.referenceOffset[k];
    }
    m_result.loopAnchored = result.loopAnchored;
    m_result.loopAnchorR = result.loopAnchorR;
    m_result.loopAnchorT = result.loopAnchorT;
    m_result.loopAnchorS = result.loopAnchorS;
    m_result.loopStateSaved = result.loopStateSaved;
    m_result.loopStateReused = result.loopStateReused;
    m_result.loopContinueMode = result.loopContinueMode;
    m_result.loopStatePath = result.loopStatePath;
    m_result.loopStateMetaPath = result.loopStateMetaPath;
    m_result.loopModelDigest = result.loopModelDigest;
    m_result.loopInputDigest = result.loopInputDigest;
    m_result.loopAccelerateResolved = result.loopAccelerateResolved;
    m_result.loopMemoryResolved = result.loopMemoryResolved;
    m_result.loopNumGpus = result.loopNumGpus;
    m_result.loopCutoff = result.loopCutoff;
    m_result.loopPatience = result.loopPatience;
    m_result.loopPatchesPerFrame = result.loopPatchesPerFrame;
    m_result.loopKeyframeStride = result.loopKeyframeStride;
    m_result.loopKeyframeTokenBudget = result.loopKeyframeTokenBudget;
    m_result.loopKeyframeMaxKeyframes = result.loopKeyframeMaxKeyframes;
    m_result.loopKeyframeHz = result.loopKeyframeHz;
    m_result.loopKeyframeMinKeyframeHz = result.loopKeyframeMinKeyframeHz;
    m_result.loopStreamHz = result.loopStreamHz;
    m_result.loopLoadSeconds = result.loopLoadSeconds;
    m_result.loopLoopSeconds = result.loopLoopSeconds;
    m_result.loopDecodeAll = result.loopDecodeAll;
    ++m_resultGeneration;
    m_frameIndex = -1;
    if (m_frameCombo != nullptr) {
        m_frameCombo->blockSignals(true);
        m_frameCombo->clear();
        m_frameCombo->addItem(tr("All"), -1);
        const int frames = std::max(0, m_result.viewCount);
        for (int v = 0; v < frames; ++v) {
            QString name = QFileInfo(m_result.frameLabels.value(v)).fileName();
            if (name.isEmpty())
                name = QStringLiteral("%1").arg(v, 6, 10, QLatin1Char('0'));
            m_frameCombo->addItem(QStringLiteral("%1: %2").arg(v).arg(name), v);
        }
        m_frameCombo->setCurrentIndex(0);
        m_frameCombo->blockSignals(false);
    }
    m_nonSkyMasks.clear();
    m_skyMasksReady = false;
    m_skyUnavailable = false;
    m_skyStatus.clear();
    ++m_filterEpoch;
    m_passCloudEpoch.fill(0, m_result.loopPasses.size());

    m_passGroups.clear();
    m_passClouds.clear();
    m_passCameras.clear();
    m_passTrajectories.clear();
    refreshPassEntitiesFromFolder();
    if (m_passFolder != nullptr) {
        m_passFolder->setEnabled(true);
        for (ccHObject* group : m_passGroups) {
            if (group != nullptr) group->setEnabled(true);
        }
    }
    m_current = 0;
    m_playing = false;
    m_exported = false;
    m_autoSaved = false;
    hideOverwriteBanner();
    updateAutoSaveStatus();
    m_playButton->setChecked(false);
    m_playButton->setText(tr("Play"));
    m_playButton->setEnabled(m_result.loopPasses.size() > 1);
    m_passSlider->blockSignals(true);
    m_passSlider->setRange(0, std::max(0, (int)m_result.loopPasses.size() - 1));
    m_passSlider->setValue(0);
    m_passSlider->blockSignals(false);
    m_passSlider->setEnabled(m_result.loopPasses.size() > 1);
    const bool hasPassEntities = m_passFolder != nullptr;
    if (m_showCamerasCheck != nullptr)
        m_showCamerasCheck->setEnabled(hasPassEntities);
    if (m_pointSizeSlider != nullptr)
        m_pointSizeSlider->setEnabled(hasPassEntities);
    if (m_opacitySlider != nullptr)
        m_opacitySlider->setEnabled(hasPassEntities);
    for (QCheckBox* box : {m_maskSkyCheck, m_filterBlackCheck,
                           m_filterWhiteCheck, m_filterEdgesCheck}) {
        if (box != nullptr) box->setEnabled(hasPassEntities);
    }
    if (m_frameCombo != nullptr) {
        m_frameCombo->setEnabled(hasPassEntities && m_result.viewCount > 0);
    }
    if (m_morePassesSpin != nullptr)
        m_morePassesSpin->setEnabled(hasPassEntities);
    if (m_continueButton != nullptr)
        m_continueButton->setEnabled(hasPassEntities);
    setEnabled(true);
    applyStyle();
    applyVisibility();
    applyViewerFilters();
    updateLabels();
    return true;
}

bool MultiViewReconLoopStudio::appendResult(const MultiViewReconResult& delta) {
    if (!m_hasResult || m_passFolder == nullptr) return false;
    const int previousCurrent = m_current;
    const int previousFrameIndex = m_frameIndex;
    const bool wasPlaying = m_playing;
    if (!MultiViewReconLoopMerge::appendLoopResult(&m_result, delta)) {
        return false;
    }
    m_exported = false;
    m_autoSaved = false;
    hideOverwriteBanner();
    m_passCloudEpoch.resize(m_result.loopPasses.size());
    refreshPassEntitiesFromFolder();
    m_passFolder->setEnabled(true);
    for (ccHObject* group : m_passGroups) {
        if (group != nullptr) group->setEnabled(true);
    }
    const int count = m_result.loopPasses.size();
    m_current = std::max(0, std::min(previousCurrent, count - 1));
    m_frameIndex = previousFrameIndex;
    m_playButton->setEnabled(count > 1);
    m_passSlider->blockSignals(true);
    m_passSlider->setRange(0, std::max(0, count - 1));
    m_passSlider->setValue(m_current);
    m_passSlider->blockSignals(false);
    m_passSlider->setEnabled(count > 1);
    if (wasPlaying && count > 1) {
        m_playing = true;
        m_playButton->blockSignals(true);
        m_playButton->setChecked(true);
        m_playButton->blockSignals(false);
        m_playButton->setText(tr("Pause"));
        if (!m_timer.isActive()) {
            m_timer.start(std::max(100, int(kBasePassIntervalMs / m_speed)));
        }
    } else {
        m_playing = false;
        m_playButton->blockSignals(true);
        m_playButton->setChecked(false);
        m_playButton->blockSignals(false);
        m_playButton->setText(tr("Play"));
        m_timer.stop();
    }
    applyStyle();
    applyVisibility();
    applyViewerFilters();
    updateLabels();
    updateAutoSaveStatus();
    return true;
}

void MultiViewReconLoopStudio::refreshPassEntitiesFromFolder() {
    m_passGroups.clear();
    m_passClouds.clear();
    m_passCameras.clear();
    m_passTrajectories.clear();
    if (m_passFolder == nullptr) return;
    const int count = m_result.loopPasses.size();
    if ((int)m_passFolder->getChildrenNumber() != count) return;
    for (int i = 0; i < count; ++i) {
        ccHObject* group = m_passFolder->getChild(i);
        ccPointCloud* cloud = nullptr;
        ccPolyline* trajectory = nullptr;
        QVector<ccCameraSensor*> cameras;
        if (group != nullptr) {
            for (unsigned c = 0; c < group->getChildrenNumber(); ++c) {
                ccHObject* child = group->getChild(c);
                if (child == nullptr) continue;
                if (auto* pc = dynamic_cast<ccPointCloud*>(child)) {
                    if (cloud == nullptr) cloud = pc;
                    continue;
                }
                if (auto* pl = dynamic_cast<ccPolyline*>(child)) {
                    if (trajectory == nullptr) trajectory = pl;
                    continue;
                }
                ccHObject::Container sensors;
                child->filterChildren(sensors, true, CV_TYPES::CAMERA_SENSOR,
                                      false);
                for (ccHObject* obj : sensors) {
                    if (auto* sensor = dynamic_cast<ccCameraSensor*>(obj)) {
                        cameras.append(sensor);
                    }
                }
            }
        }
        m_passGroups.append(group);
        m_passClouds.append(cloud);
        m_passCameras.append(cameras);
        m_passTrajectories.append(trajectory);
    }
}

void MultiViewReconLoopStudio::reset() {
    cancelSkyMaskCompute();
    setPlaying(false);
    m_hasResult = false;
    ++m_resultGeneration;
    m_rootGroup = m_passFolder = nullptr;
    m_passGroups.clear();
    m_passClouds.clear();
    m_passCameras.clear();
    m_passTrajectories.clear();
    m_passCloudEpoch.clear();
    m_result = MultiViewReconResult();
    m_nonSkyMasks.clear();
    m_skyMasksReady = false;
    m_skyUnavailable = false;
    m_skyStatus.clear();
    m_current = 0;
    m_frameIndex = -1;
    m_exported = false;
    m_autoSaved = false;
    m_autoSaveEnabled = false;
    m_autoSaveDir.clear();
    hideOverwriteBanner();
    updateAutoSaveStatus();
    if (m_frameCombo != nullptr) {
        m_frameCombo->blockSignals(true);
        m_frameCombo->clear();
        m_frameCombo->addItem(tr("All"), -1);
        m_frameCombo->setCurrentIndex(0);
        m_frameCombo->blockSignals(false);
        m_frameCombo->setEnabled(false);
    }
    if (m_morePassesSpin != nullptr) m_morePassesSpin->setEnabled(false);
    if (m_continueButton != nullptr) m_continueButton->setEnabled(false);
    if (m_passSlider != nullptr) {
        m_passSlider->blockSignals(true);
        m_passSlider->setMaximum(0);
        m_passSlider->setValue(0);
        m_passSlider->blockSignals(false);
        m_passSlider->setEnabled(false);
    }
    if (m_playButton != nullptr) {
        m_playButton->setChecked(false);
        m_playButton->setText(tr("Play"));
        m_playButton->setEnabled(false);
    }
    if (m_passLabel != nullptr) m_passLabel->setText(QStringLiteral("-"));
    if (m_statsLabel != nullptr) m_statsLabel->setText(tr("Pass: -"));
    if (m_detailLabel != nullptr)
        m_detailLabel->setText(tr("Points: - | Cameras: -"));
    if (m_trajectoryLegend != nullptr) m_trajectoryLegend->setVisible(false);
    if (m_statusLabel != nullptr)
        m_statusLabel->setText(tr("No LoopMap result."));
    if (m_exportButton != nullptr) m_exportButton->setEnabled(false);
    if (m_showCamerasCheck != nullptr) m_showCamerasCheck->setEnabled(false);
    if (m_pointSizeSlider != nullptr) m_pointSizeSlider->setEnabled(false);
    if (m_opacitySlider != nullptr) m_opacitySlider->setEnabled(false);
    for (QCheckBox* box : {m_maskSkyCheck, m_filterBlackCheck,
                           m_filterWhiteCheck, m_filterEdgesCheck}) {
        if (box != nullptr) box->setEnabled(false);
    }
    setEnabled(false);
}

int MultiViewReconLoopStudio::currentStep() const {
    const MultiViewReconLoopPass* pass = currentPass();
    return pass != nullptr ? pass->step : 0;
}

const MultiViewReconLoopPass* MultiViewReconLoopStudio::currentPass() const {
    if (!m_hasResult || m_current < 0 ||
        m_current >= m_result.loopPasses.size()) {
        return nullptr;
    }
    return &m_result.loopPasses[m_current];
}

bool MultiViewReconLoopStudio::showCameras() const {
    return m_showCamerasCheck != nullptr && m_showCamerasCheck->isChecked();
}

void MultiViewReconLoopStudio::setShowCameras(bool on) {
    if (m_showCamerasCheck != nullptr &&
        m_showCamerasCheck->isChecked() != on) {
        m_showCamerasCheck->blockSignals(true);
        m_showCamerasCheck->setChecked(on);
        m_showCamerasCheck->blockSignals(false);
    }
    applyVisibility();
}

bool MultiViewReconLoopStudio::entitiesAlive() const {
    if (m_app == nullptr || m_rootGroup == nullptr) return true;
    ccHObject* root = m_app->dbRootObject();
    if (root == nullptr) return false;
    return root->find(m_rootGroup->getUniqueID()) == m_rootGroup;
}

void MultiViewReconLoopStudio::setCurrent(int index) {
    if (!m_hasResult || m_result.loopPasses.isEmpty()) return;
    const int clamped =
            std::max(0, std::min(index, (int)m_result.loopPasses.size() - 1));
    if (m_passSlider->value() != clamped) {
        m_passSlider->blockSignals(true);
        m_passSlider->setValue(clamped);
        m_passSlider->blockSignals(false);
    }
    if (m_current == clamped) {
        updateLabels();
        applyVisibility();
        return;
    }
    m_current = clamped;
    applyVisibility();
    applyViewerFilters();
    updateLabels();
    emit passChanged(m_current);
}

void MultiViewReconLoopStudio::setPlaying(bool playing) {
    if (playing && m_result.loopPasses.size() > 1 &&
        m_current >= m_result.loopPasses.size() - 1) {
        setCurrent(0);
    }
    if (playing && m_result.loopPasses.size() <= 1) playing = false;
    const bool changed = m_playing != playing;
    m_playing = playing;
    if (m_playButton->isChecked() != playing) {
        m_playButton->blockSignals(true);
        m_playButton->setChecked(playing);
        m_playButton->blockSignals(false);
    }
    m_playButton->setText(playing ? tr("Pause") : tr("Play"));
    if (playing) {
        m_timer.start(std::max(100, int(kBasePassIntervalMs / m_speed)));
    } else {
        m_timer.stop();
    }
    if (changed) emit passChanged(m_current);
}

void MultiViewReconLoopStudio::beginScrub() {
    if (m_scrubActive) return;
    m_scrubActive = true;
    m_scrubResume = m_playing;
    if (m_playing) setPlaying(false);
}

void MultiViewReconLoopStudio::endScrub() {
    if (!m_scrubActive) return;
    m_scrubActive = false;
    if (m_scrubResume) setPlaying(true);
    m_scrubResume = false;
}

void MultiViewReconLoopStudio::tick() {
    if (!m_playing || m_result.loopPasses.isEmpty()) return;
    const int count = m_result.loopPasses.size();
    if (count < 2) {
        setPlaying(false);
        return;
    }
    // Upstream viewer Play cycles through the decoded passes (wrapping
    // around, like the demo's K slider Play button).
    setCurrent((m_current + 1) % count);
}

void MultiViewReconLoopStudio::applyStyle() {
    if (!m_hasResult) return;
    ecvRedrawScope redraw;
    for (ccPointCloud* cloud : m_passClouds) {
        if (cloud == nullptr) continue;
        cloud->setPointSize(
                unsigned(std::max(1, int(std::lround(m_pointSize)))));
        cloud->setOpacity(float(m_opacity));
        redraw.markDirty(cloud);
    }
}

void MultiViewReconLoopStudio::applyVisibility() {
    if (!m_hasResult) return;
    if (!entitiesAlive() || !restorePassFolder()) {
        emit logMessage(
                tr("[MultiViewRecon] LoopMap pass entities were removed; the "
                   "iteration studio detached."));
        reset();
        return;
    }
    QVector<ccHObject*> dirty;
    const bool cameras = showCameras();
    for (int i = 0; i < m_passClouds.size(); ++i) {
        ccPointCloud* cloud = m_passClouds[i];
        if (cloud == nullptr) continue;
        const bool shown = i == m_current;
        if (cloud->isVisible() != shown) {
            cloud->setVisible(shown);
            dirty.append(cloud);
        }
    }
    for (int i = 0; i < m_passCameras.size(); ++i) {
        const bool shown = i == m_current && cameras;
        for (ccCameraSensor* sensor : m_passCameras[i]) {
            if (sensor != nullptr && sensor->isVisible() != shown) {
                sensor->setVisible(shown);
                dirty.append(sensor);
            }
        }
    }
    for (int i = 0; i < m_passTrajectories.size(); ++i) {
        ccPolyline* trajectory = m_passTrajectories[i];
        if (trajectory == nullptr) continue;
        // The reconstructed trajectory follows the current pass regardless
        // of the camera-frustum toggle (official project-page comparison
        // keeps the paths visible while stepping through K).
        const bool shown = i == m_current;
        if (trajectory->isVisible() != shown) {
            trajectory->setVisible(shown);
            dirty.append(trajectory);
        }
    }
    if (!dirty.isEmpty()) {
        ecvRedrawScope redraw;
        for (ccHObject* obj : dirty) redraw.markDirty(obj);
    }
}

MultiViewReconLoopFilter::Filters MultiViewReconLoopStudio::currentFilters()
        const {
    MultiViewReconLoopFilter::Filters filters;
    filters.filterBlack =
            m_filterBlackCheck != nullptr && m_filterBlackCheck->isChecked();
    filters.filterWhite =
            m_filterWhiteCheck != nullptr && m_filterWhiteCheck->isChecked();
    filters.filterEdges =
            m_filterEdgesCheck != nullptr && m_filterEdgesCheck->isChecked();
    filters.maskSky = m_maskSkyCheck != nullptr &&
                      m_maskSkyCheck->isChecked() && m_skyMasksReady;
    filters.frameIndex = m_frameIndex;
    filters.maxPoints = MultiViewReconLoopFilter::viewerMaxPoints(
            m_result.loopPasses.size());
    return filters;
}

void MultiViewReconLoopStudio::rebuildPassCloud(
        int index, const MultiViewReconLoopFilter::Filters& filters) {
    if (index < 0 || index >= m_result.loopPasses.size()) return;
    ccPointCloud* cloud =
            index < m_passClouds.size() ? m_passClouds[index] : nullptr;
    if (cloud == nullptr) return;
    const MultiViewReconLoopPass& pass = m_result.loopPasses[index];
    const bool hasFilters = filters.filterBlack || filters.filterWhite ||
                            filters.filterEdges || filters.maskSky;
    const bool active = hasFilters || filters.frameIndex >= 0;
    MultiViewReconLoopFilter::Selection selection;
    if (MultiViewReconLoopFilter::hasDenseGrid(m_result, pass)) {
        // The official viewer renders select_points(points, images) over the
        // full dense grid even with every filter off; pass.previewPoints is a
        // cropped depth-edge sample, so use the dense selection for both the
        // unfiltered and filtered clouds to keep replay/display parity.
        QString error;
        if (!MultiViewReconLoopFilter::selectDisplayPoints(
                    m_result, pass, filters, m_nonSkyMasks, &selection,
                    &error)) {
            emit logMessage(tr("[MultiViewRecon] Viewer filters failed: %1")
                                    .arg(error));
            return;
        }
    } else if (!hasFilters) {
        // Restore the stored display sample when every filter is off.
        selection.xyz = pass.previewPoints;
        selection.rgb = pass.previewColors;
    } else {
        // Preview-only results support the brightness filters.
        MultiViewReconLoopFilter::selectPreviewPoints(pass, filters,
                                                      &selection);
    }
    cloud->clear();
    const int count = selection.pointCount();
    if (count > 0) {
        cloud->reserve(count);
        for (int i = 0; i < count; ++i) {
            cloud->addPoint(CCVector3(selection.xyz[i * 3 + 0],
                                      selection.xyz[i * 3 + 1],
                                      selection.xyz[i * 3 + 2]));
        }
        if (cloud->reserveTheRGBTable()) {
            for (int i = 0; i < count; ++i) {
                const int ci = i * 3;
                cloud->addRGBColor(
                        ecvColor::Rgb(selection.rgb.value(ci, 255),
                                      selection.rgb.value(ci + 1, 255),
                                      selection.rgb.value(ci + 2, 255)));
            }
            cloud->showColors(true);
        }
    }
    cloud->setPointSize(unsigned(std::max(1, int(std::lround(m_pointSize)))));
    cloud->setOpacity(float(m_opacity));
    cloud->refreshBB();
    cloud->setRedraw(true);
    ecvRedrawScope redraw;
    redraw.markDirty(cloud);
    if (index < m_passCloudEpoch.size()) {
        m_passCloudEpoch[index] = active ? m_filterEpoch : 0;
    }
}

void MultiViewReconLoopStudio::applyViewerFilters() {
    if (!m_hasResult) return;
    const bool maskSkyChecked =
            m_maskSkyCheck != nullptr && m_maskSkyCheck->isChecked();
    if (maskSkyChecked && !m_skyMasksReady && !m_skyBusy && !m_skyDownloading &&
        !m_skyUnavailable) {
        startSkyMaskPreparation();
    }
    const MultiViewReconLoopFilter::Filters filters = currentFilters();
    const bool active = filters.filterBlack || filters.filterWhite ||
                        filters.filterEdges || filters.maskSky ||
                        filters.frameIndex >= 0;
    if (m_current < 0 || m_current >= m_result.loopPasses.size() ||
        m_current >= m_passCloudEpoch.size()) {
        return;
    }
    if (!active && m_passCloudEpoch[m_current] == 0) return;
    if (active && m_passCloudEpoch[m_current] == m_filterEpoch) return;
    rebuildPassCloud(m_current, filters);
}

void MultiViewReconLoopStudio::ensureSkyDownloader() {
    if (m_skyDownloader != nullptr) return;
    m_skyDownloader = new ecvModelDownloader(this);
    connect(m_skyDownloader, &ecvModelDownloader::finished, this,
            &MultiViewReconLoopStudio::onSkyDownloadFinished);
    connect(m_skyDownloader, &ecvModelDownloader::logMessage, this,
            [this](const QString& message) {
                emit logMessage(QStringLiteral("[MultiViewRecon][SkySeg] %1")
                                        .arg(message));
            });
}

void MultiViewReconLoopStudio::startSkyMaskPreparation() {
    if (m_skyMasksReady || m_skyBusy || m_skyDownloading || m_skyUnavailable)
        return;
    MultiViewReconLoopFilter::SkySegModelInfo info;
    if (!MultiViewReconLoopFilter::skySegModelInfo(&info) ||
        info.filename.isEmpty()) {
        m_skyUnavailable = true;
        m_skyStatus =
                tr("Sky filtering unavailable: no published SkySeg model");
        emit logMessage(QStringLiteral("[MultiViewRecon] %1").arg(m_skyStatus));
        return;
    }
    const QString path = MultiViewReconLoopFilter::defaultSkySegModelPath();
    if (!path.isEmpty() && QFileInfo::exists(path) &&
        ecvAssetIntegrity::isModelVerified(path)) {
        startSkyMaskCompute(path);
        return;
    }
    if (info.url.isEmpty() || path.isEmpty()) {
        m_skyUnavailable = true;
        m_skyStatus = tr("Sky filtering unavailable: %1 is not downloaded")
                              .arg(info.filename);
        emit logMessage(QStringLiteral("[MultiViewRecon] %1").arg(m_skyStatus));
        return;
    }
    ensureSkyDownloader();
    QDir().mkpath(QFileInfo(path).absolutePath());
    ecvModelDownloader::Request request;
    request.url = info.url;
    request.destPath = path;
    request.minBytes = 1024 * 1024;
    request.requireGgufMagic = true;
    QString digest = info.sha256;
    if (digest.isEmpty()) {
        digest = QString::fromLatin1(
                ecvAssetIntegrity::PinnedDigest(info.filename));
    }
    if (!digest.isEmpty()) {
        request.contentAnchor = {QCryptographicHash::Sha256, digest.toLatin1()};
    }
    if (info.sizeBytes > 0) request.ingestExactSize = info.sizeBytes;
    m_skyDownloading = true;
    m_skyStatus = tr("downloading SkySeg model %1...").arg(info.filename);
    emit logMessage(
            tr("[MultiViewRecon] Sky masking model missing - downloading "
               "%1 to the shared model cache.")
                    .arg(info.filename));
    m_skyDownloader->download(request);
}

void MultiViewReconLoopStudio::onSkyDownloadFinished(bool ok,
                                                     const QString& destPath) {
    m_skyDownloading = false;
    if (!ok) {
        m_skyUnavailable = true;
        m_skyStatus = tr("Sky filtering unavailable: model download failed");
        emit logMessage(
                tr("[MultiViewRecon] Sky filtering unavailable: "
                   "SkySeg model download failed."));
        updateLabels();
        return;
    }
    m_skyStatus.clear();
    if (!m_hasResult) return;
    if (m_maskSkyCheck != nullptr && m_maskSkyCheck->isChecked()) {
        startSkyMaskCompute(destPath);
    }
    updateLabels();
}

void MultiViewReconLoopStudio::startSkyMaskCompute(const QString& modelPath) {
    if (m_skyBusy || !m_hasResult || modelPath.isEmpty()) return;
    if (m_result.loopImages.isEmpty()) {
        m_skyUnavailable = true;
        m_skyStatus = tr("Sky filtering unavailable: no processed images");
        emit logMessage(QStringLiteral("[MultiViewRecon] %1").arg(m_skyStatus));
        return;
    }
    if (m_skyWatcher == nullptr) {
        m_skyWatcher = new QFutureWatcher<SkyMaskJob>(this);
        connect(m_skyWatcher, &QFutureWatcher<SkyMaskJob>::finished, this,
                &MultiViewReconLoopStudio::onSkyMasksFinished);
    }
    m_skyBusy = true;
    m_skyStatus = tr("computing SkySeg masks...");
    const quint64 generation = m_resultGeneration;
    const QVector<QImage> images = m_result.loopImages;
    std::shared_ptr<aicore_cancel_token> cancel(
            aicore_cancel_token_new(), aicore_cancel_token_free);
    m_skyCancel = cancel;
    m_skyWatcher->setFuture(
            QtConcurrent::run([images, modelPath, generation, cancel]() {
                SkyMaskJob job;
                job.generation = generation;
                QString error;
                job.ok = MultiViewReconLoopFilter::computeNonSkyMasks(
                        images, modelPath, &job.masks, &error, cancel.get());
                job.cancelled =
                        aicore_cancel_token_requested(cancel.get()) != 0;
                job.error = error;
                return job;
            }));
}

void MultiViewReconLoopStudio::cancelSkyMaskCompute() {
    if (m_skyCancel != nullptr) {
        aicore_cancel_token_request(m_skyCancel.get());
    }
}

void MultiViewReconLoopStudio::onSkyMasksFinished() {
    m_skyBusy = false;
    if (m_skyWatcher == nullptr) return;
    const SkyMaskJob job = m_skyWatcher->result();
    if (job.generation != m_resultGeneration) {
        // The result was replaced while the masks were computing: retry for
        // the new result when the filter is still enabled.
        if (m_hasResult && m_maskSkyCheck != nullptr &&
            m_maskSkyCheck->isChecked()) {
            applyViewerFilters();
            updateLabels();
        }
        return;
    }
    if (job.cancelled) {
        // The result was replaced or the studio is closing: this is not a
        // SkySeg failure, keep the filter idle instead of marking it
        // unavailable.
        m_skyMasksReady = false;
        m_nonSkyMasks.clear();
        m_skyStatus.clear();
        updateLabels();
        return;
    }
    if (!job.ok) {
        m_skyMasksReady = false;
        m_nonSkyMasks.clear();
        m_skyUnavailable = true;
        m_skyStatus = tr("Sky filtering unavailable: %1").arg(job.error);
        emit logMessage(QStringLiteral("[MultiViewRecon] %1").arg(m_skyStatus));
    } else {
        m_nonSkyMasks = job.masks;
        m_skyMasksReady = true;
        m_skyUnavailable = false;
        m_skyStatus.clear();
        ++m_filterEpoch;
        emit logMessage(tr("[MultiViewRecon] SkySeg masks ready (%1 image(s)).")
                                .arg(m_result.loopImages.size()));
    }
    applyViewerFilters();
    updateLabels();
}

bool MultiViewReconLoopStudio::restorePassFolder() {
    if (m_passFolder == nullptr) return true;
    if (m_passFolder->getParent() == nullptr && m_rootGroup != nullptr) {
        return false;
    }
    return true;
}

void MultiViewReconLoopStudio::updateLabels() {
    const MultiViewReconLoopPass* pass = currentPass();
    if (pass == nullptr) {
        m_passLabel->setText(QStringLiteral("-"));
        m_statsLabel->setText(tr("Pass: -"));
        m_detailLabel->setText(tr("Points: - | Cameras: -"));
        updateExportAvailability();
        return;
    }
    const QString passName = pass->isStop
                                     ? tr("K_stop (pass %1)").arg(pass->step)
                                     : tr("K%1").arg(pass->step);
    const int maxSteps =
            m_result.loopMaxSteps > 0 ? m_result.loopMaxSteps : pass->step;
    m_passLabel->setText(QStringLiteral("%1  [%2 / %3]")
                                 .arg(passName)
                                 .arg(m_current + 1)
                                 .arg(m_result.loopPasses.size()));
    m_passLabel->setToolTip(
            tr("Refinement pass %1 of max %2; decoded pass %3 of %4.")
                    .arg(pass->step)
                    .arg(maxSteps)
                    .arg(m_current + 1)
                    .arg(m_result.loopPasses.size()));
    QString stats = tr("Pass: %1").arg(passName);
    if (MultiViewReconLoopState::hasLoopSignal(pass->signalRmse)) {
        stats += tr("  |  latent RMSE: %1 (unitless)")
                         .arg(MultiViewReconLoopState::formatLoopSignal(
                                 pass->signalRmse, 5));
    } else {
        stats += tr("  |  latent RMSE: n/a");
    }
    if (pass->passMs > 0.0) {
        stats += tr("  |  pass time: %1 ms").arg(pass->passMs, 0, 'f', 1);
    }
    stats += tr("  |  K_stop: %1 / %2 passes")
                     .arg(m_result.loopStopStep)
                     .arg(maxSteps);
    m_statsLabel->setText(stats);
    const int cameras = m_current < m_passCameras.size()
                                ? m_passCameras[m_current].size()
                                : 0;
    int displayed = pass->previewCount;
    if (m_current >= 0 && m_current < m_passClouds.size() &&
        m_passClouds[m_current] != nullptr) {
        displayed = int(m_passClouds[m_current]->size());
    }
    QString detail =
            tr("Points: %1 pts | Cameras: %2").arg(displayed).arg(cameras);
    if (m_result.loopSlam) {
        detail += tr(" | SLAM keyframes: %1 / %2 frames")
                          .arg(m_result.loopKeyframePositions.size())
                          .arg(m_result.loopSourceFrameCount);
    }
    if (m_maskSkyCheck != nullptr && m_maskSkyCheck->isChecked() &&
        !m_skyStatus.isEmpty()) {
        detail += tr(" | Sky: %1").arg(m_skyStatus);
    }
    m_detailLabel->setText(detail);
    if (m_trajectoryLegend != nullptr) {
        const bool hasGt = !m_result.gtTrajectoryPoints.isEmpty();
        bool hasPassTrajectory = false;
        for (ccPolyline* trajectory : m_passTrajectories) {
            if (trajectory != nullptr) {
                hasPassTrajectory = true;
                break;
            }
        }
        m_trajectoryLegend->setVisible(hasGt || hasPassTrajectory);
        if (hasGt) {
            m_trajectoryLegend->setText(
                    tr("Trajectories: ground truth (charcoal) | "
                       "reconstructed (red #d62839)"));
        } else if (hasPassTrajectory) {
            m_trajectoryLegend->setText(
                    tr("Reconstructed trajectory: red (#d62839)"));
        }
    }
    updateExportAvailability();
}

void MultiViewReconLoopStudio::updateExportAvailability() {
    const MultiViewReconLoopPass* pass = currentPass();
    if (pass == nullptr || m_exportFormatCombo == nullptr) {
        if (m_exportButton != nullptr) m_exportButton->setEnabled(false);
        return;
    }
    const auto format = static_cast<MultiViewReconLoopExport::Format>(
            m_exportFormatCombo->currentData().toInt());
    QString reason;
    const bool ok = MultiViewReconLoopExport::available(m_result, *pass, format,
                                                        &reason);
    if (m_exportButton != nullptr) m_exportButton->setEnabled(ok);
    if (m_statusLabel != nullptr) {
        if (ok && m_result.loopPasses.size() <= 1) {
            m_statusLabel->setText(
                    tr("Selected pass is ready to export. Tick 'Decode all "
                       "passes' in the LoopMap page to replay every "
                       "refinement pass."));
        } else {
            m_statusLabel->setText(ok ? tr("Selected pass is ready to export.")
                                      : tr("Unavailable: %1").arg(reason));
        }
    }
}

MultiViewReconLoopExport::ExportOptions
MultiViewReconLoopStudio::exportOptionsFor(
        MultiViewReconLoopExport::Format format,
        const MultiViewReconLoopPass& pass) const {
    MultiViewReconLoopExport::ExportOptions options;
    if (format == MultiViewReconLoopExport::Format::Glb ||
        format == MultiViewReconLoopExport::Format::Colmap) {
        options.filters = currentFilters();
        options.nonSkyMasks = m_nonSkyMasks;
        if (format == MultiViewReconLoopExport::Format::Glb) {
            // Upstream render(): cameras and the SLAM trajectory follow the
            // show_cameras toggle; every pass's scene shares the K_stop
            // pass's center and camera size.
            const bool cameras = showCameras();
            options.includeCameras = cameras;
            options.includeTrajectory = cameras;
            for (const MultiViewReconLoopPass& candidate :
                 m_result.loopPasses) {
                if (candidate.isStop) {
                    options.sharedCenterPass = &candidate;
                    break;
                }
            }
        } else {
            // Upstream _export_colmap applies the viewer filters but not the
            // Frames dropdown.
            options.filters.frameIndex = -1;
        }
    }
    (void)pass;
    return options;
}

bool MultiViewReconLoopStudio::exportCurrentPassAll(const QString& dir,
                                                    QString* error) {
    const MultiViewReconLoopPass* pass = currentPass();
    if (pass == nullptr) {
        if (error != nullptr) *error = tr("no decoded pass is selected");
        return false;
    }
    QString dirError;
    if (!MultiViewReconLoopState::ensureWritableDirectory(dir, &dirError)) {
        if (error != nullptr) *error = dirError;
        return false;
    }
    QStringList written;
    for (MultiViewReconLoopExport::Format format :
         {MultiViewReconLoopExport::Format::Npz,
          MultiViewReconLoopExport::Format::Glb,
          MultiViewReconLoopExport::Format::Colmap,
          MultiViewReconLoopExport::Format::Tum,
          MultiViewReconLoopExport::Format::TrajectoryNpz}) {
        QString reason;
        if (!MultiViewReconLoopExport::available(m_result, *pass, format,
                                                 &reason)) {
            continue;
        }
        const QString fileName = MultiViewReconLoopExport::defaultFileName(
                format, pass->step, pass->isStop, m_result.loopSlam);
        const QString finalPath = QDir(dir).filePath(fileName);
        const QString tempPath = finalPath + QStringLiteral(".tmp");
        QFile::remove(tempPath);
        QString exportError;
        const auto options = exportOptionsFor(format, *pass);
        bool ok = MultiViewReconLoopExport::exportPass(
                m_result, *pass, format, tempPath, options, &exportError);
        if (ok) {
            ok = MultiViewReconLoopState::replaceFileAtomic(tempPath, finalPath,
                                                            &exportError);
        }
        if (!ok) {
            QFile::remove(tempPath);
            if (error != nullptr) {
                *error = tr("cannot write %1: %2").arg(finalPath, exportError);
            }
            return false;
        }
        written << finalPath;
    }
    m_lastExportDir = dir;
    m_exported = true;
    const QString message =
            tr("[MultiViewRecon] Exported pass K%1 (all formats) -> %2")
                    .arg(pass->step)
                    .arg(dir);
    if (m_statusLabel != nullptr) m_statusLabel->setText(message);
    emit logMessage(message);
    return true;
}

bool MultiViewReconLoopStudio::exportPassToFile(
        MultiViewReconLoopExport::Format format,
        const QString& path,
        QString* error) {
    const MultiViewReconLoopPass* pass = currentPass();
    if (pass == nullptr) {
        if (error != nullptr) *error = tr("no decoded pass is selected");
        return false;
    }
    QString reason;
    if (!MultiViewReconLoopExport::available(m_result, *pass, format,
                                             &reason)) {
        if (error != nullptr) *error = reason;
        return false;
    }
    QString exportError;
    bool exported = false;
    if (format == MultiViewReconLoopExport::Format::Glb ||
        format == MultiViewReconLoopExport::Format::Colmap) {
        const auto options = exportOptionsFor(format, *pass);
        exported = MultiViewReconLoopExport::exportPass(
                m_result, *pass, format, path, options, &exportError);
    } else {
        exported = MultiViewReconLoopExport::exportPass(m_result, *pass, format,
                                                        path, &exportError);
    }
    if (!exported) {
        if (error != nullptr) *error = exportError;
        return false;
    }
    m_lastExportDir = QFileInfo(path).absolutePath();
    m_exported = true;
    const QString message =
            tr("[MultiViewRecon] Exported %1 -> %2")
                    .arg(MultiViewReconLoopExport::displayName(format), path);
    m_statusLabel->setText(message);
    emit logMessage(message);
    return true;
}

void MultiViewReconLoopStudio::exportCurrent() {
    const MultiViewReconLoopPass* pass = currentPass();
    if (pass == nullptr || m_exportFormatCombo == nullptr) return;
    const auto format = static_cast<MultiViewReconLoopExport::Format>(
            m_exportFormatCombo->currentData().toInt());
    QString reason;
    if (!MultiViewReconLoopExport::available(m_result, *pass, format,
                                             &reason)) {
        emit logMessage(
                tr("[MultiViewRecon] Export unavailable: %1").arg(reason));
        return;
    }
    const QString suggested = MultiViewReconLoopExport::defaultFileName(
            format, pass->step, pass->isStop, m_result.loopSlam);
    const QString startDir =
            m_lastExportDir.isEmpty() ? QString() : m_lastExportDir;
    const QString path = QFileDialog::getSaveFileName(
            this, tr("Export LoopMap pass"),
            startDir + QLatin1Char('/') + suggested,
            MultiViewReconLoopExport::displayName(format) +
                    QStringLiteral(" (*") +
                    MultiViewReconLoopExport::suffix(format) +
                    QLatin1Char(')'));
    if (path.isEmpty()) return;
    QString error;
    if (!exportPassToFile(format, path, &error)) {
        const QString message =
                tr("[MultiViewRecon] Export failed: %1").arg(error);
        m_statusLabel->setText(message);
        emit logMessage(message);
    }
}

void MultiViewReconLoopStudio::rpcSetPlaying(const QVariant& playing) {
    const bool want = playing.toBool();
    if (m_playButton != nullptr && m_playButton->isChecked() != want) {
        if (m_playButton->isEnabled()) {
            m_playButton->click();
        } else if (!want) {
            setPlaying(false);
        }
    }
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcSetPass(const QVariant& index) {
    if (m_passSlider != nullptr) m_passSlider->setValue(index.toInt());
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcSetShowCameras(const QVariant& on) {
    if (m_showCamerasCheck != nullptr)
        m_showCamerasCheck->setChecked(on.toBool());
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcSetFrame(const QVariant& frame) {
    if (m_frameCombo == nullptr) {
        rpcReportState();
        return;
    }
    int wanted = -1;
    if (qtCompatVariantIsString(frame)) {
        const QString text = frame.toString().trimmed();
        if (!text.isEmpty() &&
            text.compare(QStringLiteral("All"), Qt::CaseInsensitive) != 0) {
            const QString head = text.section(QLatin1Char(':'), 0, 0).trimmed();
            bool ok = false;
            wanted = head.toInt(&ok);
            if (!ok) {
                CVLog::Warning(QStringLiteral("[MultiViewRecon][LoopStudio] "
                                              "rpcSetFrame: invalid "
                                              "frame selection '%1'")
                                       .arg(text));
                return;
            }
        }
    } else {
        wanted = frame.toInt();
    }
    int comboIndex = -1;
    for (int i = 0; i < m_frameCombo->count(); ++i) {
        if (m_frameCombo->itemData(i).toInt() == wanted) {
            comboIndex = i;
            break;
        }
    }
    if (comboIndex < 0) {
        CVLog::Warning(
                QStringLiteral("[MultiViewRecon][LoopStudio] rpcSetFrame: "
                               "frame %1 is out of range")
                        .arg(wanted));
        return;
    }
    if (m_frameCombo->currentIndex() != comboIndex) {
        m_frameCombo->setCurrentIndex(comboIndex);
    }
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcContinueLoop(const QVariant& morePasses) {
    if (!morePasses.isValid() || morePasses.isNull()) {
        rpcReportState();
        return;
    }
    bool ok = false;
    const int value = qtCompatVariantIsString(morePasses)
                              ? morePasses.toString().trimmed().toInt(&ok)
                              : (ok = true, morePasses.toInt());
    if (!ok) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcContinueLoop: invalid more "
                "passes value"));
        return;
    }
    if (m_morePassesSpin != nullptr) {
        m_morePassesSpin->setValue(
                std::max(m_morePassesSpin->minimum(),
                         std::min(m_morePassesSpin->maximum(), value)));
    }
    if (m_continueButton != nullptr && m_continueButton->isEnabled()) {
        m_continueButton->click();
    } else {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcContinueLoop: reconstruct "
                "first, then continue the loop"));
    }
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcSetDisplay(const QVariant& pointSize,
                                             const QVariant& opacity) {
    if (m_pointSizeSlider != nullptr) {
        m_pointSizeSlider->setValue(
                int(std::lround(pointSize.toDouble() * 10.0)));
    }
    if (m_opacitySlider != nullptr) {
        m_opacitySlider->setValue(int(std::lround(opacity.toDouble() * 100.0)));
    }
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcSetFilters(const QVariant& config) {
    QVariantMap map;
    if (qtCompatVariantIsMap(config)) {
        map = config.toMap();
    } else if (qtCompatVariantIsString(config)) {
        const QJsonDocument doc =
                QJsonDocument::fromJson(config.toString().toUtf8());
        if (!doc.isObject()) {
            CVLog::Warning(QStringLiteral(
                    "[MultiViewRecon][LoopStudio] rpcSetFilters: config "
                    "string is not a JSON object"));
            return;
        }
        map = doc.object().toVariantMap();
    } else {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcSetFilters: config must be "
                "a JSON object or map"));
        return;
    }
    bool changed = false;
    auto applyCheck = [&map, &changed](QCheckBox* box, const char* key) {
        if (box == nullptr || !map.contains(QLatin1String(key))) return;
        const bool want = map.value(QLatin1String(key)).toBool();
        if (box->isChecked() != want) {
            box->blockSignals(true);
            box->setChecked(want);
            box->blockSignals(false);
            changed = true;
        }
    };
    applyCheck(m_maskSkyCheck, "maskSky");
    applyCheck(m_filterBlackCheck, "filterBlack");
    applyCheck(m_filterWhiteCheck, "filterWhite");
    applyCheck(m_filterEdgesCheck, "filterEdges");
    if (changed) {
        if (m_maskSkyCheck != nullptr && m_maskSkyCheck->isChecked())
            m_skyUnavailable = false;
        ++m_filterEpoch;
    }
    applyViewerFilters();
    updateLabels();
    rpcReportState();
}

void MultiViewReconLoopStudio::onOverwriteCancel() {
    hideOverwriteBanner();
    emit logMessage(
            tr("[MultiViewRecon] Overwrite cancelled; the current "
               "result is kept."));
    rpcReportState();
}

void MultiViewReconLoopStudio::showOverwriteBanner(int reason, int morePasses) {
    m_overwriteReason = reason;
    m_pendingMorePasses = std::max(1, morePasses);
    Q_UNUSED(reason);
    if (m_overwriteLabel != nullptr) {
        m_overwriteLabel->setText(
                tr("The current in-memory result has not been "
                   "exported. Continuing will replace it. Export "
                   "first to keep it, or continue without "
                   "exporting."));
    }
    if (m_overwriteConfirmButton != nullptr) {
        m_overwriteConfirmButton->setText(tr("Continue without exporting"));
    }
    if (m_overwriteBanner != nullptr) m_overwriteBanner->setVisible(true);
    emit logMessage(
            tr("[MultiViewRecon] Current LoopMap result is not "
               "exported; confirm Continue the loop without "
               "exporting, export first, or cancel."));
}

void MultiViewReconLoopStudio::hideOverwriteBanner() {
    if (m_overwriteBanner != nullptr) m_overwriteBanner->setVisible(false);
    m_overwriteReason = OverwriteNone;
    m_pendingMorePasses = 1;
}

void MultiViewReconLoopStudio::onOverwriteExport() {
    const int reason = m_overwriteReason;
    const int morePasses = m_pendingMorePasses;
    QString startDir = m_lastExportDir;
    if (startDir.isEmpty() && !m_autoSaveDir.isEmpty()) {
        startDir = m_autoSaveDir;
    }
    if (startDir.isEmpty()) startDir = QDir::homePath();
    const QString dir = QFileDialog::getExistingDirectory(
            this, tr("Export current LoopMap pass (all formats)"), startDir);
    if (dir.isEmpty()) return;
    QString error;
    if (!exportCurrentPassAll(dir, &error)) {
        const QString message =
                tr("[MultiViewRecon] Export failed: %1").arg(error);
        if (m_statusLabel != nullptr) m_statusLabel->setText(message);
        emit logMessage(message);
        return;
    }
    hideOverwriteBanner();
    if (reason == OverwriteContinue) {
        emit continueLoopRequested(morePasses);
    }
    rpcReportState();
}

void MultiViewReconLoopStudio::onOverwriteConfirm() {
    const int reason = m_overwriteReason;
    const int morePasses = m_pendingMorePasses;
    hideOverwriteBanner();
    if (reason == OverwriteContinue) {
        emit continueLoopRequested(morePasses);
    }
    rpcReportState();
}

bool MultiViewReconLoopStudio::needsOverwritePrompt() const {
    const bool autoSavedValid =
            m_autoSaveEnabled &&
            MultiViewReconLoopState::autoSaveDirectoryValid(m_autoSaveDir);
    return MultiViewReconLoopState::needsOverwritePrompt(
            hasPasses(), m_exported, autoSavedValid);
}

bool MultiViewReconLoopStudio::overwritePromptVisible() const {
    return m_overwriteBanner != nullptr && !m_overwriteBanner->isHidden();
}

void MultiViewReconLoopStudio::setAutoSaveConfig(bool enabled,
                                                 const QString& dir) {
    const QString trimmed = dir.trimmed();
    const bool changed =
            m_autoSaveEnabled != enabled || m_autoSaveDir != trimmed;
    m_autoSaveEnabled = enabled;
    m_autoSaveDir = trimmed;
    if (!enabled || changed) m_autoSaved = false;
    updateAutoSaveStatus();
}

void MultiViewReconLoopStudio::notifyAutoSaveResult(bool ok,
                                                    const QString& dir,
                                                    const QString& error) {
    if (ok) {
        m_autoSaved = true;
        if (m_autoSaveDir.isEmpty() && !dir.trimmed().isEmpty()) {
            m_autoSaveDir = dir.trimmed();
        }
    } else {
        m_autoSaved = false;
    }
    updateAutoSaveStatus();
    if (!ok) {
        Q_UNUSED(error);
    }
}

void MultiViewReconLoopStudio::updateAutoSaveStatus() {
    if (m_autoSaveStatusLabel == nullptr) return;
    if (!m_autoSaveEnabled) {
        m_autoSaveStatusLabel->setText(tr("Auto-save: off"));
        return;
    }
    QString reason;
    if (!MultiViewReconLoopState::autoSaveDirectoryValid(m_autoSaveDir,
                                                         &reason)) {
        m_autoSaveStatusLabel->setText(
                tr("Auto-save: invalid folder (%1)").arg(reason));
        return;
    }
    m_autoSaveStatusLabel->setText(
            m_autoSaved ? tr("Auto-save: saved to %1").arg(m_autoSaveDir)
                        : tr("Auto-save: on -> %1").arg(m_autoSaveDir));
}

void MultiViewReconLoopStudio::rpcConfirmOverwrite() {
    if (overwritePromptVisible()) {
        onOverwriteConfirm();
    } else {
        rpcReportState();
    }
}

void MultiViewReconLoopStudio::rpcCancelOverwrite() {
    if (overwritePromptVisible()) {
        onOverwriteCancel();
    } else {
        rpcReportState();
    }
}

void MultiViewReconLoopStudio::rpcExportCurrentAll(const QVariant& dir) {
    const QString output = dir.toString().trimmed();
    if (output.isEmpty()) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcExportCurrentAll: folder "
                "required"));
        return;
    }
    QString error;
    if (!exportCurrentPassAll(output, &error)) {
        CVLog::Warning(
                QStringLiteral(
                        "[MultiViewRecon][LoopStudio] export all failed: %1")
                        .arg(error));
        return;
    }
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcSetAutoSave(const QVariant& config) {
    QVariantMap map;
    if (qtCompatVariantIsMap(config)) {
        map = config.toMap();
    } else if (qtCompatVariantIsString(config)) {
        const QString text = config.toString().trimmed();
        const QJsonDocument doc = QJsonDocument::fromJson(text.toUtf8());
        if (doc.isObject()) {
            map = doc.object().toVariantMap();
        } else if (!text.isEmpty()) {
            map.insert(QStringLiteral("enabled"), true);
            map.insert(QStringLiteral("dir"), text);
        }
    }
    if (map.isEmpty() && !qtCompatVariantIsMap(config)) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcSetAutoSave: config must "
                "be a map/JSON object or a folder path"));
        return;
    }
    const bool enabled = map.value(QStringLiteral("enabled"), true).toBool();
    QString dir = map.value(QStringLiteral("dir")).toString();
    if (dir.isEmpty()) {
        dir = map.value(QStringLiteral("directory")).toString();
    }
    if (dir.isEmpty()) {
        dir = map.value(QStringLiteral("autoSaveDir")).toString();
    }
    m_autoSaveEnabled = enabled;
    m_autoSaveDir = dir.trimmed();
    if (!enabled) m_autoSaved = false;
    updateAutoSaveStatus();
    emit logMessage(
            tr("[MultiViewRecon] LoopMap auto-save: %1%2")
                    .arg(enabled ? tr("on") : tr("off"))
                    .arg(enabled && !m_autoSaveDir.isEmpty()
                                 ? QStringLiteral(" -> ") + m_autoSaveDir
                                 : QString()));
    emit autoSaveConfigRequested(enabled, m_autoSaveDir);
    rpcReportState();
}

void MultiViewReconLoopStudio::rpcExportPass(const QVariant& format,
                                             const QVariant& path) {
    MultiViewReconLoopExport::Format fmt =
            MultiViewReconLoopExport::Format::Npz;
    if (!parseLoopExportFormat(format, &fmt)) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcExportPass: unknown "
                "format"));
        return;
    }
    const QString output = path.toString().trimmed();
    if (output.isEmpty()) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][LoopStudio] rpcExportPass: path "
                "required"));
        return;
    }
    QString error;
    if (!exportPassToFile(fmt, output, &error)) {
        CVLog::Warning(
                QStringLiteral("[MultiViewRecon][LoopStudio] export failed: %1")
                        .arg(error));
        return;
    }
    CVLog::Print(
            QStringLiteral("[MultiViewRecon][LoopStudio] exported %1 -> %2")
                    .arg(MultiViewReconLoopExport::displayName(fmt), output));
}

void MultiViewReconLoopStudio::rpcReportState() {
    QJsonObject state;
    state.insert(QStringLiteral("hasResult"), m_hasResult);
    state.insert(QStringLiteral("passCount"), m_result.loopPasses.size());
    state.insert(QStringLiteral("currentIndex"), m_current);
    state.insert(QStringLiteral("currentStep"), currentStep());
    const MultiViewReconLoopPass* pass = currentPass();
    state.insert(QStringLiteral("isStop"), pass != nullptr && pass->isStop);
    state.insert(QStringLiteral("playing"), m_playing);
    state.insert(QStringLiteral("playEnabled"),
                 m_playButton != nullptr && m_playButton->isEnabled());
    state.insert(QStringLiteral("showCameras"), showCameras());
    state.insert(
            QStringLiteral("camerasControlEnabled"),
            m_showCamerasCheck != nullptr && m_showCamerasCheck->isEnabled());
    state.insert(QStringLiteral("pointSize"), m_pointSize);
    state.insert(QStringLiteral("opacity"), m_opacity);
    state.insert(QStringLiteral("filtersEnabled"),
                 m_maskSkyCheck != nullptr && m_maskSkyCheck->isEnabled());
    state.insert(QStringLiteral("maskSky"),
                 m_maskSkyCheck != nullptr && m_maskSkyCheck->isChecked());
    state.insert(
            QStringLiteral("filterBlack"),
            m_filterBlackCheck != nullptr && m_filterBlackCheck->isChecked());
    state.insert(
            QStringLiteral("filterWhite"),
            m_filterWhiteCheck != nullptr && m_filterWhiteCheck->isChecked());
    state.insert(
            QStringLiteral("filterEdges"),
            m_filterEdgesCheck != nullptr && m_filterEdgesCheck->isChecked());
    state.insert(QStringLiteral("frame"), m_frameIndex);
    state.insert(QStringLiteral("frameCount"), m_result.viewCount);
    state.insert(QStringLiteral("frameControlEnabled"),
                 m_frameCombo != nullptr && m_frameCombo->isEnabled());
    state.insert(QStringLiteral("morePasses"),
                 m_morePassesSpin != nullptr ? m_morePassesSpin->value() : 0);
    state.insert(QStringLiteral("continueEnabled"),
                 m_continueButton != nullptr && m_continueButton->isEnabled());
    state.insert(QStringLiteral("maskSkyApplied"),
                 m_skyMasksReady && m_maskSkyCheck != nullptr &&
                         m_maskSkyCheck->isChecked());
    state.insert(QStringLiteral("skyBusy"), m_skyBusy || m_skyDownloading);
    state.insert(QStringLiteral("skyStatus"), m_skyStatus);
    state.insert(QStringLiteral("filterEpoch"),
                 static_cast<qint64>(m_filterEpoch));
    int displayedPoints = 0;
    if (m_current >= 0 && m_current < m_passClouds.size() &&
        m_passClouds[m_current] != nullptr) {
        displayedPoints = int(m_passClouds[m_current]->size());
    } else if (pass != nullptr) {
        displayedPoints = pass->previewCount;
    }
    state.insert(QStringLiteral("displayedPoints"), displayedPoints);
    state.insert(QStringLiteral("passFolder"), m_passFolder != nullptr);
    state.insert(QStringLiteral("passClouds"), m_passClouds.size());
    int visibleCloud = -1;
    int visibleClouds = 0;
    for (int i = 0; i < m_passClouds.size(); ++i) {
        if (m_passClouds[i] != nullptr && m_passClouds[i]->isVisible()) {
            visibleCloud = i;
            ++visibleClouds;
        }
    }
    state.insert(QStringLiteral("visibleCloudIndex"), visibleCloud);
    state.insert(QStringLiteral("visibleClouds"), visibleClouds);
    int visibleSensors = 0;
    for (const QVector<ccCameraSensor*>& sensors : m_passCameras) {
        for (ccCameraSensor* sensor : sensors) {
            if (sensor != nullptr && sensor->isVisible()) ++visibleSensors;
        }
    }
    state.insert(QStringLiteral("visibleCameraSensors"), visibleSensors);
    int passTrajectoryCount = 0;
    int visiblePassTrajectory = -1;
    for (int i = 0; i < m_passTrajectories.size(); ++i) {
        ccPolyline* trajectory = m_passTrajectories[i];
        if (trajectory == nullptr) continue;
        ++passTrajectoryCount;
        if (trajectory->isVisible()) visiblePassTrajectory = i;
    }
    state.insert(QStringLiteral("hasGtTrajectory"),
                 !m_result.gtTrajectoryPoints.isEmpty());
    state.insert(QStringLiteral("passTrajectoryCount"), passTrajectoryCount);
    state.insert(QStringLiteral("visiblePassTrajectory"),
                 visiblePassTrajectory);
    bool gtTrajectoryVisible = false;
    if (m_rootGroup != nullptr) {
        for (unsigned i = 0; i < m_rootGroup->getChildrenNumber(); ++i) {
            ccHObject* child = m_rootGroup->getChild(i);
            if (child != nullptr && child->getName().startsWith(QStringLiteral(
                                            "MultiViewReconGtTrajectory_"))) {
                gtTrajectoryVisible = child->isVisible() && child->isEnabled();
                if (gtTrajectoryVisible) break;
            }
        }
    }
    state.insert(QStringLiteral("gtTrajectoryVisible"), gtTrajectoryVisible);
    state.insert(QStringLiteral("loopSlam"), m_result.loopSlam);
    state.insert(QStringLiteral("sourceFrames"), m_result.loopSourceFrameCount);
    state.insert(QStringLiteral("keyframes"),
                 m_result.loopKeyframePositions.size());
    state.insert(QStringLiteral("timestamps"), m_result.loopTimestamps.size());
    state.insert(QStringLiteral("stopStep"), m_result.loopStopStep);
    state.insert(QStringLiteral("exportReady"),
                 m_exportButton != nullptr && m_exportButton->isEnabled());
    state.insert(QStringLiteral("lastExportDir"), m_lastExportDir);
    state.insert(QStringLiteral("exported"), m_exported);
    state.insert(QStringLiteral("autoSaveEnabled"), m_autoSaveEnabled);
    state.insert(QStringLiteral("autoSaveDir"), m_autoSaveDir);
    state.insert(QStringLiteral("autoSaved"), m_autoSaved);
    state.insert(QStringLiteral("overwritePromptVisible"),
                 overwritePromptVisible());
    state.insert(QStringLiteral("overwritePromptReason"), m_overwriteReason);
    state.insert(QStringLiteral("loopStateSaved"), m_result.loopStateSaved);
    state.insert(QStringLiteral("loopStateReused"), m_result.loopStateReused);
    state.insert(QStringLiteral("continueMode"), m_result.loopContinueMode);
    state.insert(QStringLiteral("loopMaxSteps"), m_result.loopMaxSteps);
    state.insert(QStringLiteral("loopExecutedSteps"),
                 m_result.loopExecutedSteps);
    emit logMessage(QStringLiteral("[MultiViewRecon][LoopStudio] state: %1")
                            .arg(QString::fromUtf8(QJsonDocument(state).toJson(
                                    QJsonDocument::Compact))));
}
