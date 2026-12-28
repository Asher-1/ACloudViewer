// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconDialog.h"

#include <QCloseEvent>
#include <QCoreApplication>
#include <QDir>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QMessageBox>
#include <QProgressBar>
#include <QScrollArea>
#include <QSettings>
#include <QShowEvent>
#include <QSplitter>
#include <QVBoxLayout>

#ifdef HAS_OPENCV_FACE_CAPTURE
#include "VideoPlaybackWidget.h"
#endif

#include "MultiViewReconBundleAdjust.h"
#include "QtCompat.h"
#include "aicore/inference_log.h"
#include "ecvAICoreDeviceUiHelper.h"
#include "ecvAICoreUiHelper.h"
#include "ecvPersistentSettings.h"

namespace {

// C++17: a using-declaration cannot import a scoped-enum TYPE name, so
// alias it instead.
using Dataset = ecvTestDataRepository::Dataset;

// Multi-view page view cap. 64 views is the upstream single-pass budget for
// the lightweight feed-forward families. LoopMap's unified schedule
// (default auto: GPU chunked balanced schedule without offload at short
// sequence lengths) chunks internally while keeping
// one joint attention over all views, so the cap stays a UI/working-set bound
// rather than an OOM limit; beyond MAX_FRAMES_PER_PASS or on a device refusal
// the driver halves the pass and streams overlapping chunks.
constexpr int kMaxViews = 64;

// Scene combo index <-> Dataset kind (order matches kMultiViewReconScenes;
// the last row is the official Pi4 Space example video bundle).
const Dataset kSceneKinds[] = {
        Dataset::MultiViewReconCourtyard,  Dataset::MultiViewReconDeliveryArea,
        Dataset::MultiViewReconElectro,    Dataset::MultiViewReconFacade,
        Dataset::MultiViewReconKicker,     Dataset::MultiViewReconMeadow,
        Dataset::MultiViewReconOffice,     Dataset::MultiViewReconPipes,
        Dataset::MultiViewReconPlayground, Dataset::MultiViewReconRelief,
        Dataset::MultiViewReconRelief2,    Dataset::MultiViewReconTerrace,
        Dataset::MultiViewReconTerrains,   Dataset::Pi4Examples};

constexpr int kPi4ViewCap = 300;  // official Space: 1..300 images

// Video-file-only projection of the shared playback widget: the pi4 page
// owns the path field, so the shared widget hides its source/camera/video
// pickers and supplies the preview + Play/Pause + draggable seek slider +
// speed. Fills land paused on the first frame (startVideoFilePaused).
#ifdef HAS_OPENCV_FACE_CAPTURE
class Pi4VideoPreview : public VideoPlaybackWidget {
public:
    explicit Pi4VideoPreview(QWidget* parent = nullptr)
        : VideoPlaybackWidget(parent) {
        selectVideoFileSource();
        setSourceSelectorsVisible(false);
    }
};
#endif

}  // namespace

// examples/catalog.json of the official Pi4 Space (yyfz233/Pi4
// @ 37c4217343ca5bbf19cd49716437d0dbee23786e), catalog order.
const QVector<MultiViewReconPi4Example>& multiViewReconPi4Examples() {
    static const QVector<MultiViewReconPi4Example> kExamples{
            {"bmx_pump_track.mp4", "BMX \u00b7 Pump Track",
             "148 frames \u00b7 ~49 s", 10, 30},
            {"figure_skating.mp4", "Figure Skating", "150 frames \u00b7 ~12 s",
             1, 30},
            {"kart.mp4", "Kart \u00b7 driving", "150 frames \u00b7 ~20 s", 2,
             30},
            {"cycling.mp4", "Cycling \u00b7 seaside", "150 frames \u00b7 ~10 s",
             2, 30},
            {"modern_home.mp4", "Modern Home", "145 frames \u00b7 ~24 s", 5,
             30},
            {"waterfall_surfing.mp4", "Waterfall Surfing",
             "150 frames \u00b7 ~25 s", 5, 30},
            {"rooftop_pursuit.mp4", "Rooftop Pursuit",
             "150 frames \u00b7 ~25 s", 2, 210},
    };
    return kExamples;
}

MultiViewReconDialog::MultiViewReconDialog(QWidget* parent) : QDialog(parent) {
    setWindowTitle(
            tr("MultiViewRecon — Universal Feed-Forward Metric 3D "
               "Reconstruction"));
    setupUi();
    populatePanels();
    loadSettings();
    syncVideoPreview();
}

MultiViewReconDialog::~MultiViewReconDialog() { saveSettings(); }

void MultiViewReconDialog::setAppInterface(ecvMainAppInterface* app) {
    m_app = app;
}

QString MultiViewReconDialog::modelCacheDir() {
    return MultiViewReconHelpers::modelCacheDir();
}

void MultiViewReconDialog::setupUi() {
    resize(1080, 720);
    m_downloader = new ecvModelDownloader(this);
    // Wire the downloader once at construction (same contract as qDA3): a
    // per-download connect/disconnect risks missing the first progress burst
    // and left the dialog with no visible download state until the first
    // callback.
    connect(m_downloader, &ecvModelDownloader::progress, this,
            &MultiViewReconDialog::onModelDownloadProgress);
    connect(m_downloader, &ecvModelDownloader::logMessage, this,
            &MultiViewReconDialog::onModelDownloadLog);
    connect(m_downloader, &ecvModelDownloader::finished, this,
            &MultiViewReconDialog::onModelDownloadFinished);
    connect(this, &QDialog::finished, this, [this] {
        if (m_downloadInProgress) m_downloadCancelled = true;
        m_testDataBusy = false;
        m_pendingPi4Example = -1;
        m_testDataBtn->setEnabled(!m_taskRunning);
        m_runBtn->setEnabled(!m_taskRunning);
        m_cancelBtn->setEnabled(m_taskRunning);
        if (!m_taskRunning) {
            m_progress->setRange(0, 100);
            m_progress->setValue(0);
            m_taskStatusLabel->clear();
        }
    });
    connect(this, &QDialog::finished, m_downloader,
            &ecvModelDownloader::cancel);

    auto* rootLayout = new QVBoxLayout(this);

    // Global runtime parameters (qYOLO layout: one row above the list).
    auto* globalRow = new QHBoxLayout();
    globalRow->addWidget(new QLabel(tr("Device:"), this));
    m_deviceCombo = new QComboBox(this);
    ecvAICoreUi::populateDeviceCombo(m_deviceCombo);
    globalRow->addWidget(m_deviceCombo);
    globalRow->addWidget(new QLabel(tr("Threads:"), this));
    m_threads = new QSpinBox(this);
    m_threads->setRange(0, 256);
    m_threads->setValue(0);
    m_threads->setSpecialValueText(tr("auto"));
    globalRow->addWidget(m_threads);
    globalRow->addStretch(1);
    m_downloadLabel = new QLabel(this);
    m_downloadLabel->setObjectName(
            QStringLiteral("multiViewReconDownloadLabel"));
    globalRow->addWidget(m_downloadLabel);
    rootLayout->addLayout(globalRow);

    // Body splitter: model list | stacked pages (qYOLO layout).
    m_bodySplitter = new QSplitter(Qt::Horizontal, this);
    m_modelList = new QListWidget(m_bodySplitter);
    m_modelList->setObjectName(QStringLiteral("multiViewReconModelList"));
    m_modelStack = new QStackedWidget(m_bodySplitter);
    m_bodySplitter->addWidget(m_modelList);
    m_bodySplitter->addWidget(m_modelStack);
    m_bodySplitter->setStretchFactor(0, 0);
    m_bodySplitter->setStretchFactor(1, 1);
    rootLayout->addWidget(m_bodySplitter, 1);

    connect(m_modelList, &QListWidget::currentRowChanged, m_modelStack,
            &QStackedWidget::setCurrentIndex);

    // Shared input block (common to every model page).
    auto* inputBox = new QWidget(this);
    auto* inputLayout = new QHBoxLayout(inputBox);
    inputLayout->setContentsMargins(0, 0, 0, 0);
    auto* listColumn = new QVBoxLayout();
    m_inputLabel = new QLabel(
            tr("Multi-view input (%1 views max):").arg(kMaxViews), inputBox);
    listColumn->addWidget(m_inputLabel);
    m_imageList = new QListWidget(inputBox);
    m_imageList->setObjectName(QStringLiteral("multiViewReconImageList"));
    m_imageList->setSelectionMode(QAbstractItemView::ExtendedSelection);
    m_imageList->setMaximumHeight(140);
    listColumn->addWidget(m_imageList);
    auto* listBtnRow = new QHBoxLayout();
    m_addImagesBtn = new QPushButton(tr("Add images..."), inputBox);
    m_removeImageBtn = new QPushButton(tr("Remove"), inputBox);
    m_clearImagesBtn = new QPushButton(tr("Clear"), inputBox);
    m_importDbBtn = new QPushButton(tr("Import from DB..."), inputBox);
    listBtnRow->addWidget(m_addImagesBtn);
    listBtnRow->addWidget(m_removeImageBtn);
    listBtnRow->addWidget(m_clearImagesBtn);
    listBtnRow->addWidget(m_importDbBtn);
    listBtnRow->addStretch(1);
    listColumn->addLayout(listBtnRow);
    m_referenceFrameCheck =
            new QCheckBox(tr("Anchor to the benchmark frame (scene_meta.json "
                             "beside images/)"),
                          inputBox);
    m_referenceFrameCheck->setObjectName(
            QStringLiteral("multiViewReconAnchorRef"));
    m_referenceFrameCheck->setChecked(true);
    m_referenceFrameCheck->setToolTip(
            tr("Optional, for benchmark scenes only; ordinary image sets need "
               "no extra file. Every model reconstructs from the images alone "
               "in the frame its official release uses (VGGT family / "
               "MapAnything / DUSt3R: first camera at the origin; Pi3 / Pi3X / "
               "Pi4: reference-free frame) and unit (MapAnything and Pi4 "
               "metric, Pi3X approximately metric, the others normalised). "
               "When the inputs "
               "come from a WAI benchmark scene (<scene>/images + "
               "<scene>/scene_meta.json, e.g. the ETH3D test scenes), fit a "
               "robust Sim3 from the predicted camera centers to the "
               "ground-truth ones and express the cloud and cameras in that "
               "metric frame - the frame of the upstream reference "
               "e2e point clouds. Other inputs are unaffected; to place your "
               "own images in a real-world frame, give known camera "
               "positions under Reference cameras."));
    listColumn->addWidget(m_referenceFrameCheck);
    // Shared (every model page) optional bundle-adjustment post-processing.
    // Default off: the feed-forward models already publish a consistent
    // solution, and a GPU BA is not automatically faster on small problems.
    m_bundleAdjustCheck = new QCheckBox(
            tr("Bundle-adjust the result (optional, slower)"), inputBox);
    m_bundleAdjustCheck->setObjectName(
            QStringLiteral("multiViewReconBundleAdjust"));
    m_bundleAdjustCheck->setChecked(false);
    if (!MultiViewReconBundleAdjust::available()) {
        m_bundleAdjustCheck->setEnabled(false);
        m_bundleAdjustCheck->setToolTip(
                tr("Unavailable: %1")
                        .arg(QString::fromLatin1(MultiViewReconBundleAdjust::
                                                         unavailableReason())));
    } else {
        m_bundleAdjustCheck->setToolTip(
                tr("Refines the predicted camera poses with a COLMAP bundle "
                   "adjustment (Caspar-first, Ceres fallback) over tracks "
                   "built from the dense points, then re-lifts the cloud "
                   "through the refined cameras. The output frame and unit "
                   "are unchanged. DUSt3R publishes no pose, so the stage "
                   "refuses it."));
    }
    listColumn->addWidget(m_bundleAdjustCheck);
    // User reference cameras: the COLMAP model_aligner --ref_images_path
    // format, so a file prepared for COLMAP geo-registration works as is.
    auto* refRow = new QHBoxLayout();
    refRow->addWidget(new QLabel(tr("Reference cameras:"), inputBox));
    m_refImagesEdit = new QLineEdit(inputBox);
    m_refImagesEdit->setObjectName(QStringLiteral("multiViewReconRefImages"));
    m_refImagesEdit->setPlaceholderText(
            tr("optional: \"<image_name> X Y Z\" per line (COLMAP "
               "model_aligner)"));
    m_refImagesEdit->setClearButtonEnabled(true);
    const QString refTip = tr(
            "Optional. Puts the result in YOUR coordinate frame and unit from "
            "known camera positions, the same text file COLMAP model_aligner "
            "takes (--ref_images_path): one \"<image_name> X Y Z\" line per "
            "image, e.g. \"DSC_0286.JPG 3.25 -1.70 1.52\"; image_name is the "
            "file name or a trailing path of it. At least 3 images, not all "
            "on one straight line. A robust Sim3 from the predicted camera "
            "centers to these positions moves the cloud and the cameras. "
            "Wins over a benchmark scene_meta.json. Large coordinates "
            "(UTM, national grids) are kept exact through the cloud's "
            "global shift.");
    m_refImagesEdit->setToolTip(refTip);
    auto* refBrowse = new QToolButton(inputBox);
    refBrowse->setText(QStringLiteral("..."));
    refBrowse->setToolTip(refTip);
    m_refCoordsCombo = new QComboBox(inputBox);
    m_refCoordsCombo->addItem(tr("X Y Z"));
    m_refCoordsCombo->addItem(tr("GPS lat lon alt"));
    m_refCoordsCombo->setToolTip(
            tr("X Y Z: cartesian coordinates, kept as given. GPS lat lon "
               "alt: WGS84 latitude / longitude in degrees and altitude in "
               "metres, converted to local East-North-Up metres about the "
               "file's first line (model_aligner --ref_is_gps 1 "
               "--alignment_type enu)."));
    refRow->addWidget(m_refImagesEdit, 1);
    refRow->addWidget(refBrowse);
    refRow->addWidget(m_refCoordsCombo);
    listColumn->addLayout(refRow);
    connect(refBrowse, &QToolButton::clicked, this,
            &MultiViewReconDialog::onBrowseReferenceCameras);
    inputLayout->addLayout(listColumn, 2);
    auto* previewColumn = new QVBoxLayout();
    m_previewLabel = new ecvClickableImageLabel(inputBox);
    m_previewLabel->setMinimumSize(180, 120);
    previewColumn->addWidget(m_previewLabel, 1);
    // pi4 Video-mode preview: the shared playback widget supplies the
    // draggable seek slider + playback; the image label/transport below
    // serve the Images mode and every other model family.
#ifdef HAS_OPENCV_FACE_CAPTURE
    m_videoPreview = new Pi4VideoPreview(inputBox);
    m_videoPreview->setObjectName(QStringLiteral("mapPi4VideoPreview"));
    m_videoPreview->setVisible(false);
    previewColumn->addWidget(m_videoPreview, 1);
#endif
    // Preview transport (qLingbotMap replay semantics): Prev / Play /
    // Pause / Reset plus a frame counter. The reconstruction takes the
    // preview over while it runs (progress events step the frames).
    m_previewTransportBox = new QWidget(inputBox);
    auto* transportRow = new QHBoxLayout(m_previewTransportBox);
    transportRow->setContentsMargins(0, 0, 0, 0);
    m_previewPrevBtn = new QPushButton(QStringLiteral("<"), inputBox);
    m_previewPrevBtn->setToolTip(tr("Previous frame"));
    m_previewPrevBtn->setMaximumWidth(32);
    m_previewPlayBtn = new QPushButton(tr("Play"), inputBox);
    m_previewPauseBtn = new QPushButton(tr("Pause"), inputBox);
    m_previewResetBtn = new QPushButton(tr("Reset"), inputBox);
    m_frameLabel = new QLabel(QStringLiteral("0 / 0"), inputBox);
    transportRow->addWidget(m_previewPrevBtn);
    transportRow->addWidget(m_previewPlayBtn);
    transportRow->addWidget(m_previewPauseBtn);
    transportRow->addWidget(m_previewResetBtn);
    transportRow->addStretch(1);
    transportRow->addWidget(m_frameLabel);
    previewColumn->addWidget(m_previewTransportBox);
    m_playTimer = new QTimer(this);
    m_playTimer->setInterval(700);  // ~1.4 fps flip-through of the views
    inputLayout->addLayout(previewColumn, 1);
    rootLayout->addWidget(inputBox);

    connect(m_previewPrevBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onPreviewPrev);
    connect(m_previewPlayBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onPreviewPlay);
    connect(m_previewPauseBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onPreviewPause);
    connect(m_previewResetBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onPreviewReset);
    connect(m_playTimer, &QTimer::timeout, this,
            &MultiViewReconDialog::onPlayTick);

    connect(m_addImagesBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onAddImages);
    connect(m_removeImageBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onRemoveSelectedImages);
    connect(m_clearImagesBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onClearImages);
    connect(m_importDbBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::importDbImagesRequested);
    connect(m_imageList, &QListWidget::itemSelectionChanged, this,
            &MultiViewReconDialog::onInputSelectionChanged);

    // Shared run row + Use-test-data controls.
    auto* runRow = new QHBoxLayout();
    m_runBtn = new QPushButton(tr("Run"), this);
    m_runBtn->setObjectName(QStringLiteral("multiViewReconRun"));
    m_runBtn->setDefault(true);
    m_cancelBtn = new QPushButton(tr("Cancel"), this);
    m_cancelBtn->setObjectName(QStringLiteral("multiViewReconCancel"));
    m_cancelBtn->setEnabled(false);
    m_testSceneCombo = new QComboBox(this);
    // No "Use test data:" prefix — the button next to the combo already
    // names the action (matches the other AI plugin sample rows).
    for (const auto* label :
         {"courtyard (ETH3D)", "delivery_area (ETH3D)", "electro (ETH3D)",
          "facade (ETH3D)", "kicker (ETH3D)", "meadow (ETH3D)",
          "office (ETH3D)", "pipes (ETH3D)", "playground (ETH3D)",
          "relief (ETH3D)", "relief_2 (ETH3D)", "terrace (ETH3D)",
          "terrains (ETH3D)", "Pi4 example videos (official)"}) {
        m_testSceneCombo->addItem(QString::fromLatin1(label));
    }
    m_testDataBtn = ecvAICoreUi::makeSampleDataBtn(this);
    m_testDataBtn->setToolTip(
            tr("Download and load an official MapAnything ETH3D test scene "
               "into the shared multi-view input list; the Pi4 row loads the "
               "official example video selected on the Pi4 page with its "
               "sampling preset into the preview (press Run to reconstruct)"));
    runRow->addWidget(m_runBtn);
    runRow->addWidget(m_cancelBtn);
    runRow->addWidget(m_testSceneCombo, 1);
    runRow->addWidget(m_testDataBtn);
    rootLayout->addLayout(runRow);

    connect(m_runBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onRun);
    connect(m_cancelBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onCancel);
    connect(m_testDataBtn, &QPushButton::clicked, this,
            &MultiViewReconDialog::onUseTestData);
    // The shared test-data row follows the active page: entering pi4
    // selects the official example-video row so one click prepares the
    // official clip (a stale ETH3D row used to fill images that the pi4
    // Video mode then ignored).
    connect(m_modelList, &QListWidget::currentRowChanged, this,
            &MultiViewReconDialog::onModelPageChanged);

    // Progress + status. Logging routes through the shared AICore log
    // (CVLog → main-window console + session log file); plugins must not
    // host their own log widgets.
    m_progress = new QProgressBar(this);
    m_progress->setObjectName(QStringLiteral("multiViewReconProgress"));
    m_progress->setRange(0, 100);
    m_progress->setValue(0);
    rootLayout->addWidget(m_progress);
    m_taskStatusLabel = new QLabel(this);
    m_taskStatusLabel->setObjectName(QStringLiteral("multiViewReconStatus"));
    rootLayout->addWidget(m_taskStatusLabel);

    // Repository signals: connected ONCE here — the repository is a
    // process-wide singleton and re-connecting per click would multiply
    // the slots. The chain itself (download→extract) lives in the shared
    // ensureDatasetReady API; the dialog only consumes datasetReady.
    auto& testDataRepo = ecvTestDataRepository::instance();
    connect(&testDataRepo, &ecvTestDataRepository::downloadProgress, this,
            &MultiViewReconDialog::onTestDataProgress);
    connect(&testDataRepo, &ecvTestDataRepository::extractionProgress, this,
            [this](int current, int total) {
                if (!m_testDataBusy || total <= 0) return;
                if (m_progress->minimum() == m_progress->maximum()) {
                    m_progress->setRange(0, 100);
                }
                const int pct = int(
                        std::min<qint64>(100, qint64(current) * 100 / total));
                m_progress->setFormat(QStringLiteral("%p%"));
                if (m_progress->value() == pct) return;
                setProgress(pct, 100);
                const auto info =
                        ecvTestDataRepository::getDatasetInfo(m_pendingScene);
                m_taskStatusLabel->setText(tr("Extracting %1 ... (%2%)")
                                                   .arg(info.displayName)
                                                   .arg(pct));
                // Extraction runs synchronously in the repository; flush paint
                // events (no user input) so the slow unzip visibly advances
                // instead of freezing at the last download percentage.
                QCoreApplication::processEvents(
                        QEventLoop::ExcludeUserInputEvents);
            });
    connect(&testDataRepo, &ecvTestDataRepository::downloadLogMessage, this,
            &MultiViewReconDialog::onTestDataLog);
    connect(&testDataRepo, &ecvTestDataRepository::datasetReady, this,
            &MultiViewReconDialog::onTestDataReady);
}

void MultiViewReconDialog::populatePanels() {
    const QStringList variants = MultiViewReconHelpers::catalogVariants();
    int panelIndex = 0;
    for (const QString& variant : variants) {
        MultiViewReconPanel panel;
        panel.variant = variant;
        panel.page = new QWidget(m_modelStack);
        // The LoopMap page carries the refinement loop, SLAM and video
        // controls; scroll its configuration so the shared input block, Run
        // row and progress stay visible at the dialog's minimum size.
        QWidget* formHost = panel.page;
        if (variant == QStringLiteral("loopmap")) {
            auto* scroll = new QScrollArea(panel.page);
            scroll->setWidgetResizable(true);
            scroll->setFrameShape(QFrame::NoFrame);
            auto* pageLayout = new QVBoxLayout(panel.page);
            pageLayout->setContentsMargins(0, 0, 0, 0);
            pageLayout->addWidget(scroll);
            formHost = new QWidget(scroll);
            scroll->setWidget(formHost);
        }
        // RPC-automation handles: unique per-panel objectNames (qt.invokeMethod
        // resolves targets by class+objectName; duplicate names across the
        // per-variant pages would be ambiguous).
        const QString panelTag = QString::number(panelIndex++);
        auto* form = new QFormLayout(formHost);

        panel.modelCombo = new QComboBox(panel.page);
        form->addRow(tr("Checkpoint:"), panel.modelCombo);
        panel.customModelPath = new QLineEdit(panel.page);
        auto* customBrowse = new QPushButton(tr("..."), panel.page);
        customBrowse->setMaximumWidth(32);
        auto* customRow = new QWidget(panel.page);
        auto* customLayout = new QHBoxLayout(customRow);
        customLayout->setContentsMargins(0, 0, 0, 0);
        customLayout->addWidget(panel.customModelPath, 1);
        customLayout->addWidget(customBrowse);
        panel.customModelRow = customRow;
        form->addRow(tr("Custom GGUF:"), customRow);

        // The pi4 page follows the official Space input contract: every
        // sampled frame goes to the model at the loader target (512 px,
        // no crop) and the worker pins AICore to that pass-through, so the
        // generic size / resize-mode rows do not apply there (the pointers
        // stay null).
        if (variant != QStringLiteral("pi4")) {
            panel.imageSizeSpin = new QSpinBox(panel.page);
            panel.imageSizeSpin->setRange(0, 2048);
            panel.imageSizeSpin->setSingleStep(14);
            panel.imageSizeSpin->setSpecialValueText(tr("checkpoint default"));
            form->addRow(tr("Image size:"), panel.imageSizeSpin);
            panel.resizeModeCombo = new QComboBox(panel.page);
            if (variant == QStringLiteral("loopmap")) {
                // LoopMap upstream load_images semantics: long-side grid from
                // the first image, patch-multiple sides (strict also rejects
                // >1% aspect mismatches); the legacy modes stay available.
                panel.resizeModeCombo->addItem(QStringLiteral("strict"));
                panel.resizeModeCombo->addItem(QStringLiteral("crop_resize"));
                panel.resizeModeCombo->addItem(QStringLiteral("stretch"));
                panel.resizeModeCombo->addItem(QStringLiteral("balanced"));
                panel.resizeModeCombo->addItem(QStringLiteral("max_size"));
            } else {
                panel.resizeModeCombo->addItem(QStringLiteral("balanced"));
                panel.resizeModeCombo->addItem(QStringLiteral("max_size"));
                panel.resizeModeCombo->addItem(QStringLiteral("square"));
            }
            form->addRow(tr("Resize mode:"), panel.resizeModeCombo);
            if (variant == QStringLiteral("loopmap")) {
                // Official adaptive stopping rule
                // (loopmap.models.adaptive_stopping): stop once the
                // latent-token RMSE stays below cutoff for patience consecutive
                // transitions, at most max_steps passes.
                panel.loopModeCombo = new QComboBox(panel.page);
                panel.loopModeCombo->setObjectName(
                        QStringLiteral("mapLoopMode%1").arg(panelTag));
                panel.loopModeCombo->addItem(tr("Reconstruction"));
                panel.loopModeCombo->addItem(tr("SLAM (keyframes)"));
                panel.loopModeCombo->setToolTip(tr(
                        "Upstream demo Mode. Reconstruction runs LoopMap on "
                        "every input frame (or the video frames sampled at "
                        "Video frames/s). SLAM (keyframes) picks uniformly "
                        "strided keyframes from the token budget and rate "
                        "limits, runs LoopMap on them and interpolates every "
                        "other frame's camera."));
                form->addRow(tr("Mode:"), panel.loopModeCombo);
                panel.loopMaxStepsSpin = new QSpinBox(panel.page);
                panel.loopMaxStepsSpin->setObjectName(
                        QStringLiteral("mapLoopMaxSteps%1").arg(panelTag));
                panel.loopMaxStepsSpin->setRange(1, 64);
                panel.loopMaxStepsSpin->setValue(
                        MultiViewReconLoopState::kDefaultLoopMaxSteps);
                panel.loopMaxStepsSpin->setToolTip(
                        tr("Upper bound on the recurrent refinement passes "
                           "(official AdaptiveStopping default 32, range "
                           "1-64; K_stop when the adaptive rule fires "
                           "earlier)."));
                form->addRow(tr("Max refinement passes:"),
                             panel.loopMaxStepsSpin);
                panel.loopCutoffSpin = new QDoubleSpinBox(panel.page);
                panel.loopCutoffSpin->setObjectName(
                        QStringLiteral("mapLoopCutoff%1").arg(panelTag));
                panel.loopCutoffSpin->setRange(0.0, 10.0);
                panel.loopCutoffSpin->setDecimals(3);
                panel.loopCutoffSpin->setSingleStep(0.01);
                panel.loopCutoffSpin->setValue(
                        MultiViewReconLoopState::kDefaultLoopCutoff);
                panel.loopCutoffSpin->setToolTip(
                        tr("Latent-token RMSE cutoff (official default 0.2); "
                           "0 disables adaptive stopping and runs exactly "
                           "the maximum number of passes."));
                form->addRow(tr("Stopping cutoff (latent RMSE):"),
                             panel.loopCutoffSpin);
                panel.loopPatienceSpin = new QSpinBox(panel.page);
                panel.loopPatienceSpin->setObjectName(
                        QStringLiteral("mapLoopPatience%1").arg(panelTag));
                panel.loopPatienceSpin->setRange(1, 16);
                panel.loopPatienceSpin->setValue(
                        MultiViewReconLoopState::kDefaultLoopPatience);
                panel.loopPatienceSpin->setToolTip(
                        tr("Consecutive transitions below the cutoff required "
                           "to stop (official default 1)."));
                form->addRow(tr("Stopping patience:"), panel.loopPatienceSpin);
                panel.loopDecodeStepsEdit = new QLineEdit(panel.page);
                panel.loopDecodeStepsEdit->setObjectName(
                        QStringLiteral("mapLoopDecodeSteps%1").arg(panelTag));
                panel.loopDecodeStepsEdit->setPlaceholderText(
                        tr("e.g. 4,8 (optional)"));
                panel.loopDecodeStepsEdit->setToolTip(
                        tr("Extra refinement passes to decode besides K_stop "
                           "(comma-separated, each in [1, Max refinement "
                           "passes]); empty decodes K_stop only."));
                form->addRow(tr("Extra decoded passes:"),
                             panel.loopDecodeStepsEdit);
                panel.loopDecodeAllCheck = new QCheckBox(
                        tr("Decode all passes (retain every executed pass "
                           "1..K_stop)"),
                        panel.page);
                panel.loopDecodeAllCheck->setObjectName(
                        QStringLiteral("mapLoopDecodeAll%1").arg(panelTag));
                panel.loopDecodeAllCheck->setChecked(
                        MultiViewReconLoopState::kDefaultLoopDecodeAll);
                panel.loopDecodeAllCheck->setToolTip(
                        tr("Upstream demo 'Decode all passes' (default on): "
                           "decode and keep every refinement pass the "
                           "adaptive loop actually executes (1..K_stop, "
                           "capped by Max refinement passes; ignores the "
                           "extra decoded passes list). LoopMap Studio "
                           "playback steps through all of them."));
                form->addRow(QString(), panel.loopDecodeAllCheck);
                QObject::connect(
                        panel.loopDecodeAllCheck, &QCheckBox::toggled,
                        panel.page, [panel](bool on) {
                            if (panel.loopDecodeStepsEdit != nullptr)
                                panel.loopDecodeStepsEdit->setEnabled(!on);
                        });
                panel.loopDecodeStepsEdit->setEnabled(
                        !panel.loopDecodeAllCheck->isChecked());
                panel.loopVideoPathEdit = new QLineEdit(panel.page);
                panel.loopVideoPathEdit->setObjectName(
                        QStringLiteral("mapLoopVideo%1").arg(panelTag));
                panel.loopVideoPathEdit->setPlaceholderText(
                        tr("optional video file (ignores the image list)"));
                panel.loopVideoPathEdit->setClearButtonEnabled(true);
                auto* loopVideoBrowse = new QPushButton(tr("..."), panel.page);
                loopVideoBrowse->setMaximumWidth(32);
                auto* loopVideoRow = new QWidget(panel.page);
                auto* loopVideoLayout = new QHBoxLayout(loopVideoRow);
                loopVideoLayout->setContentsMargins(0, 0, 0, 0);
                loopVideoLayout->addWidget(panel.loopVideoPathEdit, 1);
                loopVideoLayout->addWidget(loopVideoBrowse);
                form->addRow(tr("Video:"), loopVideoRow);
                panel.loopVideoFpsSpin = new QDoubleSpinBox(panel.page);
                panel.loopVideoFpsSpin->setObjectName(
                        QStringLiteral("mapLoopVideoFps%1").arg(panelTag));
                panel.loopVideoFpsSpin->setRange(0.5, 10.0);
                panel.loopVideoFpsSpin->setSingleStep(0.5);
                panel.loopVideoFpsSpin->setDecimals(1);
                panel.loopVideoFpsSpin->setValue(1.0);
                panel.loopVideoFpsSpin->setToolTip(
                        tr("Video frames per second to keep in Reconstruction "
                           "mode (upstream demo slider 0.5-10). SLAM mode "
                           "uses every source frame."));
                form->addRow(tr("Video frames/s:"), panel.loopVideoFpsSpin);
                auto* slamGroup =
                        new QGroupBox(tr("SLAM keyframes"), panel.page);
                slamGroup->setObjectName(
                        QStringLiteral("mapLoopSlamGroup%1").arg(panelTag));
                auto* slamForm = new QFormLayout(slamGroup);
                panel.loopSlamFpsSpin = new QDoubleSpinBox(slamGroup);
                panel.loopSlamFpsSpin->setObjectName(
                        QStringLiteral("mapLoopSlamFps%1").arg(panelTag));
                panel.loopSlamFpsSpin->setRange(0.0, 1000.0);
                panel.loopSlamFpsSpin->setDecimals(1);
                panel.loopSlamFpsSpin->setValue(20.0);
                panel.loopSlamFpsSpin->setSpecialValueText(tr("No rate"));
                panel.loopSlamFpsSpin->setToolTip(
                        tr("Image sequence rate in Hz (upstream default 20): "
                           "timestamps for image sequences; video uses its "
                           "original frame rate (0: frame index)."));
                slamForm->addRow(tr("Sequence rate (Hz):"),
                                 panel.loopSlamFpsSpin);
                panel.loopSlamMaxKeyframesSpin = new QSpinBox(slamGroup);
                panel.loopSlamMaxKeyframesSpin->setObjectName(
                        QStringLiteral("mapLoopSlamMaxKeyframes%1")
                                .arg(panelTag));
                panel.loopSlamMaxKeyframesSpin->setRange(0, 100000);
                panel.loopSlamMaxKeyframesSpin->setSingleStep(10);
                panel.loopSlamMaxKeyframesSpin->setValue(200);
                panel.loopSlamMaxKeyframesSpin->setSpecialValueText(
                        tr("No limit"));
                panel.loopSlamMaxKeyframesSpin->setToolTip(
                        tr("Upper bound on keyframes (upstream default 200; "
                           "0: no limit). The first and last frame always "
                           "count."));
                slamForm->addRow(tr("Max keyframes:"),
                                 panel.loopSlamMaxKeyframesSpin);
                panel.loopSlamTokenBudgetSpin = new QSpinBox(slamGroup);
                panel.loopSlamTokenBudgetSpin->setObjectName(
                        QStringLiteral("mapLoopSlamTokenBudget%1")
                                .arg(panelTag));
                panel.loopSlamTokenBudgetSpin->setRange(0, 2000000000);
                panel.loopSlamTokenBudgetSpin->setSingleStep(65536);
                panel.loopSlamTokenBudgetSpin->setValue(1147968);
                panel.loopSlamTokenBudgetSpin->setSpecialValueText(
                        tr("No limit"));
                panel.loopSlamTokenBudgetSpin->setToolTip(
                        tr("Keyframes x patches budget (upstream default "
                           "1,147,968, the SLAM benchmark's H100 budget; "
                           "0: no limit)."));
                slamForm->addRow(tr("Token budget:"),
                                 panel.loopSlamTokenBudgetSpin);
                panel.loopSlamKeyframeHzSpin = new QDoubleSpinBox(slamGroup);
                panel.loopSlamKeyframeHzSpin->setObjectName(
                        QStringLiteral("mapLoopSlamKeyframeHz%1")
                                .arg(panelTag));
                panel.loopSlamKeyframeHzSpin->setRange(0.0, 1000.0);
                panel.loopSlamKeyframeHzSpin->setDecimals(2);
                panel.loopSlamKeyframeHzSpin->setSingleStep(0.5);
                panel.loopSlamKeyframeHzSpin->setSpecialValueText(tr("Off"));
                panel.loopSlamKeyframeHzSpin->setToolTip(
                        tr("Maximum keyframe rate in Hz (upstream keyframe_hz; "
                           "0: off)."));
                slamForm->addRow(tr("Max keyframe rate (Hz):"),
                                 panel.loopSlamKeyframeHzSpin);
                panel.loopSlamMinKeyframeHzSpin = new QDoubleSpinBox(slamGroup);
                panel.loopSlamMinKeyframeHzSpin->setObjectName(
                        QStringLiteral("mapLoopSlamMinKeyframeHz%1")
                                .arg(panelTag));
                panel.loopSlamMinKeyframeHzSpin->setRange(0.0, 1000.0);
                panel.loopSlamMinKeyframeHzSpin->setDecimals(2);
                panel.loopSlamMinKeyframeHzSpin->setSingleStep(0.5);
                panel.loopSlamMinKeyframeHzSpin->setSpecialValueText(tr("Off"));
                panel.loopSlamMinKeyframeHzSpin->setToolTip(
                        tr("Minimum keyframe rate in Hz (upstream "
                           "min_keyframe_hz; 0: off). Overrides the token "
                           "budget and maximum rate; cannot exceed the "
                           "sequence rate."));
                slamForm->addRow(tr("Min keyframe rate (Hz):"),
                                 panel.loopSlamMinKeyframeHzSpin);
                panel.loopSlamGroup = slamGroup;
                slamGroup->setVisible(false);
                form->addRow(slamGroup);
                QObject::connect(
                        panel.loopModeCombo,
                        QOverload<int>::of(&QComboBox::currentIndexChanged),
                        panel.page, [panel](int index) {
                            if (panel.loopSlamGroup != nullptr)
                                panel.loopSlamGroup->setVisible(index == 1);
                            if (panel.loopVideoFpsSpin != nullptr)
                                panel.loopVideoFpsSpin->setEnabled(index == 0);
                        });
                connect(loopVideoBrowse, &QPushButton::clicked, this,
                        &MultiViewReconDialog::onBrowseLoopVideo);
                panel.loopF32AccuracyCheck = new QCheckBox(
                        tr("F32 accuracy profile (upstream default)"),
                        panel.page);
                panel.loopF32AccuracyCheck->setObjectName(
                        QStringLiteral("mapLoopF32Accuracy%1").arg(panelTag));
                panel.loopF32AccuracyCheck->setChecked(true);
                panel.loopF32AccuracyCheck->setToolTip(
                        tr("LoopMap only: exact F32 attention/weights on "
                           "CUDA (uncheck for the faster F16 kernels)."));
                form->addRow(QString(), panel.loopF32AccuracyCheck);
                panel.loopAccelerateCombo = new QComboBox(panel.page);
                panel.loopAccelerateCombo->setObjectName(
                        QStringLiteral("mapLoopAccelerate%1").arg(panelTag));
                panel.loopAccelerateCombo->addItem(
                        tr("Auto (GPU: balanced fast path)"),
                        QStringLiteral("auto"));
                panel.loopAccelerateCombo->addItem(tr("Balanced"),
                                                   QStringLiteral("balanced"));
                panel.loopAccelerateCombo->addItem(
                        tr("Sparse global attention (ASAP3R)"),
                        QStringLiteral("sparse"));
                panel.loopAccelerateCombo->addItem(tr("Low VRAM"),
                                                   QStringLiteral("low_vram"));
                panel.loopAccelerateCombo->addItem(tr("Off"),
                                                   QStringLiteral("off"));
                panel.loopAccelerateCombo->setToolTip(
                        tr("LoopMap only: unified accelerate preset "
                           "(upstream auto = balanced on GPU, off on CPU; "
                           "sparse uses sampled global attention)."));
                form->addRow(tr("Accelerate:"), panel.loopAccelerateCombo);
                panel.loopAccelerateBackendCombo = new QComboBox(panel.page);
                panel.loopAccelerateBackendCombo->setObjectName(
                        QStringLiteral("mapLoopAccelerateBackend%1")
                                .arg(panelTag));
                panel.loopAccelerateBackendCombo->addItem(
                        tr("Auto (native ggml)"), QStringLiteral("auto"));
                panel.loopAccelerateBackendCombo->addItem(
                        tr("Triton class (CUDA/Vulkan)"),
                        QStringLiteral("triton"));
                panel.loopAccelerateBackendCombo->addItem(
                        tr("PyTorch portable (native path)"),
                        QStringLiteral("pytorch"));
                panel.loopAccelerateBackendCombo->setToolTip(
                        tr("LoopMap only: upstream "
                           "AcceleratedInference.backend selector. Auto and "
                           "pytorch resolve to the native ggml accelerated "
                           "path on every backend; triton is accepted only "
                           "on CUDA/Vulkan and rejected on CPU/Metal."));
                form->addRow(tr("Accelerate backend:"),
                             panel.loopAccelerateBackendCombo);
                panel.loopMemoryModeCombo = new QComboBox(panel.page);
                panel.loopMemoryModeCombo->setObjectName(
                        QStringLiteral("mapLoopMemoryMode%1").arg(panelTag));
                panel.loopMemoryModeCombo->addItem(
                        tr("Auto (upstream default)"), QStringLiteral("auto"));
                panel.loopMemoryModeCombo->addItem(
                        tr("Memory-efficient + offload"),
                        QStringLiteral("offload"));
                panel.loopMemoryModeCombo->addItem(tr("Memory-efficient"),
                                                   QStringLiteral("on"));
                panel.loopMemoryModeCombo->addItem(
                        tr("Low VRAM (chunk 16384, offload > 250k patches)"),
                        QStringLiteral("low_vram"));
                panel.loopMemoryModeCombo->addItem(tr("Plain (no chunking)"),
                                                   QStringLiteral("off"));
                panel.loopMemoryModeCombo->setToolTip(tr(
                        "LoopMap only: unified memory_efficient preset "
                        "(upstream default auto: GPU uses 65536-token chunks, "
                        "host offload above 1,000,000 patches and W8A16; "
                        "CPU resolves to off)."));
                form->addRow(tr("Memory preset:"), panel.loopMemoryModeCombo);
                panel.loopQuantizeCombo = new QComboBox(panel.page);
                panel.loopQuantizeCombo->setObjectName(
                        QStringLiteral("mapLoopQuantizeWeights%1")
                                .arg(panelTag));
                panel.loopQuantizeCombo->addItem(
                        tr("Auto (follow memory preset)"), -1);
                panel.loopQuantizeCombo->addItem(tr("Off"), 0);
                panel.loopQuantizeCombo->addItem(tr("On (W8A16 INT8 trunk)"),
                                                 1);
                panel.loopQuantizeCombo->setToolTip(
                        tr("LoopMap only: per-channel INT8 trunk weight "
                           "quantization (W8A16). Auto enables it on GPU "
                           "memory-efficient schedules."));
                form->addRow(tr("Quantize weights:"), panel.loopQuantizeCombo);
                panel.loopChunkTokensSpin = new QSpinBox(panel.page);
                panel.loopChunkTokensSpin->setObjectName(
                        QStringLiteral("mapLoopChunkTokens%1").arg(panelTag));
                panel.loopChunkTokensSpin->setRange(0, 4194304);
                panel.loopChunkTokensSpin->setSingleStep(8192);
                panel.loopChunkTokensSpin->setSpecialValueText(tr("Auto"));
                panel.loopChunkTokensSpin->setValue(0);
                panel.loopChunkTokensSpin->setToolTip(
                        tr("Memory-efficient schedule: token rows per chunk "
                           "override. Auto follows the resolved preset "
                           "(65536; 16384 for low_vram)."));
                form->addRow(tr("Chunk tokens:"), panel.loopChunkTokensSpin);
                panel.loopRetainedOutputsCombo = new QComboBox(panel.page);
                panel.loopRetainedOutputsCombo->setObjectName(
                        QStringLiteral("mapLoopRetainedOutputs%1")
                                .arg(panelTag));
                panel.loopRetainedOutputsCombo->addItem(QStringLiteral("auto"),
                                                        -1);
                panel.loopRetainedOutputsCombo->addItem(QStringLiteral("dense"),
                                                        0);
                panel.loopRetainedOutputsCombo->addItem(
                        QStringLiteral("camera"), 1);
                panel.loopRetainedOutputsCombo->addItem(QStringLiteral("none"),
                                                        2);
                panel.loopRetainedOutputsCombo->setToolTip(
                        tr("Memory-efficient schedule: retained outputs "
                           "(auto = dense only on endpoint/decode passes; "
                           "dense = all cached taps, camera = final "
                           "camera/register rows, none = refine only)."));
                form->addRow(tr("Retained outputs:"),
                             panel.loopRetainedOutputsCombo);
                panel.loopNumGpusSpin = new QSpinBox(panel.page);
                panel.loopNumGpusSpin->setObjectName(
                        QStringLiteral("mapLoopNumGpus%1").arg(panelTag));
                panel.loopNumGpusSpin->setRange(1, 16);
                panel.loopNumGpusSpin->setValue(1);
                panel.loopNumGpusSpin->setToolTip(
                        tr("LoopMap only: sequence-parallel rank/device count "
                           "(upstream --num-gpus). > 1 splits the views across "
                           "that many visible GPUs of the selected family, or "
                           "reuses an explicit indexed device / CPU for "
                           "single-device protocol validation; requires a "
                           "memory-efficient schedule."));
                form->addRow(tr("Sequence-parallel GPUs:"),
                             panel.loopNumGpusSpin);
                panel.loopAutoSaveCheck =
                        new QCheckBox(tr("Auto-save run folder"), panel.page);
                panel.loopAutoSaveCheck->setObjectName(
                        QStringLiteral("mapLoopAutoSave%1").arg(panelTag));
                panel.loopAutoSaveCheck->setChecked(false);
                panel.loopAutoSaveCheck->setToolTip(tr(
                        "Default off. When enabled, every completed run "
                        "(including Continue the loop) writes the "
                        "headless run-folder artifact set "
                        "(trajectory.npz, trajectory_tum.txt, "
                        "keyframes_K_stop.npz / keyframes_K<k>.npz, "
                        "keyframes.ply, scene.glb, summary.json) into the "
                        "chosen folder using atomic .tmp -> rename writes."));
                form->addRow(QString(), panel.loopAutoSaveCheck);
                panel.loopAutoSaveRow = new QWidget(panel.page);
                auto* autoSaveLayout = new QHBoxLayout(panel.loopAutoSaveRow);
                autoSaveLayout->setContentsMargins(0, 0, 0, 0);
                panel.loopAutoSaveDirEdit =
                        new QLineEdit(panel.loopAutoSaveRow);
                panel.loopAutoSaveDirEdit->setObjectName(
                        QStringLiteral("mapLoopAutoSaveDir%1").arg(panelTag));
                panel.loopAutoSaveDirEdit->setPlaceholderText(
                        tr("folder for the run artifacts"));
                panel.loopAutoSaveDirEdit->setClearButtonEnabled(true);
                panel.loopAutoSaveBrowseButton =
                        new QPushButton(tr("..."), panel.loopAutoSaveRow);
                panel.loopAutoSaveBrowseButton->setObjectName(
                        QStringLiteral("mapLoopAutoSaveBrowse%1")
                                .arg(panelTag));
                panel.loopAutoSaveBrowseButton->setMaximumWidth(32);
                autoSaveLayout->addWidget(panel.loopAutoSaveDirEdit, 1);
                autoSaveLayout->addWidget(panel.loopAutoSaveBrowseButton);
                form->addRow(tr("Auto-save folder:"), panel.loopAutoSaveRow);
                panel.loopAutoSaveRow->setVisible(false);
                QObject::connect(
                        panel.loopAutoSaveCheck, &QCheckBox::toggled,
                        panel.page, [this, panel](bool checked) {
                            // An explicit user edit overrides any RPC-injected
                            // transient auto-save value: persist it on close.
                            m_rpcTransientAutoSave = false;
                            if (panel.loopAutoSaveRow != nullptr) {
                                panel.loopAutoSaveRow->setVisible(checked);
                            }
                            if (checked &&
                                panel.loopAutoSaveDirEdit != nullptr &&
                                panel.loopAutoSaveDirEdit->text()
                                        .trimmed()
                                        .isEmpty()) {
                                onBrowseLoopAutoSaveDir();
                                if (panel.loopAutoSaveDirEdit->text()
                                            .trimmed()
                                            .isEmpty()) {
                                    panel.loopAutoSaveCheck->blockSignals(true);
                                    panel.loopAutoSaveCheck->setChecked(false);
                                    panel.loopAutoSaveCheck->blockSignals(
                                            false);
                                    if (panel.loopAutoSaveRow != nullptr) {
                                        panel.loopAutoSaveRow->setVisible(
                                                false);
                                    }
                                }
                            }
                            emit loopAutoSaveChanged(
                                    panel.loopAutoSaveCheck->isChecked(),
                                    panel.loopAutoSaveDirEdit != nullptr
                                            ? panel.loopAutoSaveDirEdit->text()
                                                      .trimmed()
                                            : QString());
                        });
                QObject::connect(
                        panel.loopAutoSaveBrowseButton, &QPushButton::clicked,
                        this, &MultiViewReconDialog::onBrowseLoopAutoSaveDir);
                QObject::connect(
                        panel.loopAutoSaveDirEdit, &QLineEdit::textEdited,
                        panel.page, [this, panel](const QString& text) {
                            m_rpcTransientAutoSave = false;
                            emit loopAutoSaveChanged(
                                    panel.loopAutoSaveCheck != nullptr &&
                                            panel.loopAutoSaveCheck
                                                    ->isChecked(),
                                    text.trimmed());
                        });
                QObject::connect(
                        panel.loopMemoryModeCombo,
                        QOverload<int>::of(&QComboBox::currentIndexChanged),
                        panel.page, [panel](int) {
                            const bool chunked =
                                    panel.loopMemoryModeCombo != nullptr &&
                                    panel.loopMemoryModeCombo->currentData()
                                                    .toString() !=
                                            QStringLiteral("off");
                            if (panel.loopChunkTokensSpin != nullptr)
                                panel.loopChunkTokensSpin->setEnabled(chunked);
                            if (panel.loopRetainedOutputsCombo != nullptr)
                                panel.loopRetainedOutputsCombo->setEnabled(
                                        chunked);
                        });
                auto* loopHint = new QLabel(
                        tr("LoopMap encodes once and repeats the refinement "
                           "loop until the latent tokens settle (adaptive "
                           "stopping); the K_stop pass is the result. Decoded "
                           "passes feed the LoopMap Studio dock (Play steps "
                           "through them; NPZ/GLB/COLMAP/TUM/SLAM trajectory "
                           "exports)."),
                        panel.page);
                loopHint->setObjectName(
                        QStringLiteral("mapLoopHint%1").arg(panelTag));
                loopHint->setWordWrap(true);
                form->addRow(loopHint);
                loopHint->installEventFilter(this);
            }
            if (MultiViewReconHelpers::isMonocularVariant(variant)) {
                panel.outSizeOriginalCheck = new QCheckBox(
                        tr("Resize output to original image size"), panel.page);
                panel.outSizeOriginalCheck->setObjectName(
                        QStringLiteral("mapOutSizeOriginal%1").arg(panelTag));
                panel.outSizeOriginalCheck->setChecked(false);
                panel.outSizeOriginalCheck->setToolTip(
                        tr("MoGe-2/MoGe-3 only: resample the model heads "
                           "to the original input image's width x height "
                           "(upstream vggt-cli --out-size H W; the official "
                           "MoGe models do this). Unchecked keeps the "
                           "patch-aligned preprocessing grid."));
                form->addRow(QString(), panel.outSizeOriginalCheck);
            }
        }

        panel.addPointCloudCheck = new QCheckBox(
                tr("Add merged world-frame point cloud to DB"), panel.page);
        panel.addPointCloudCheck->setChecked(true);
        panel.addDepthCheck = new QCheckBox(
                tr("Add per-view depth rasters to DB"), panel.page);
        panel.addDepthCheck->setChecked(true);
        panel.addPerViewCheck = new QCheckBox(
                tr("Add per-view point clouds to DB (large)"), panel.page);
        panel.addPerViewCheck->setChecked(false);
        panel.addPerViewCheck->setObjectName(
                QStringLiteral("mapPerViewCheck%1").arg(panelTag));
        panel.responsiveCheck = new QCheckBox(
                tr("Responsive streaming (chunked forwards: progress + "
                   "cancellable, slightly lower quality)"),
                panel.page);
        panel.responsiveCheck->setChecked(false);
        panel.responsiveCheck->setObjectName(
                QStringLiteral("mapResponsiveCheck%1").arg(panelTag));
        form->addRow(QString(), panel.addPointCloudCheck);
        form->addRow(QString(), panel.addDepthCheck);
        form->addRow(QString(), panel.addPerViewCheck);
        form->addRow(QString(), panel.responsiveCheck);
        panel.minConfSpin = new QDoubleSpinBox(panel.page);
        panel.minConfSpin->setObjectName(
                QStringLiteral("mapMinConf%1").arg(panelTag));
        panel.minConfSpin->setRange(0.0, 0.99);
        panel.minConfSpin->setSingleStep(0.05);
        // 0.67 aligns with the upstream demo default (raw conf >= 3.0 on
        // the 1+exp scale <=> (conf-1)/conf >= 0.67) — keeps the sky /
        // occlusion sheets out of the fused cloud.
        panel.minConfSpin->setValue(0.67);
        panel.minConfSpin->setToolTip(
                tr("Normalized confidence floor in [0,1), family-unified: "
                   "sigmoid(logit) for the pi3 family, the published "
                   "probability for pi4, (conf-1)/conf for the "
                   "1+exp families (0.5 <=> raw conf >= 2.0; 0.67 <=> raw "
                   "conf >= 3.0, the upstream demo default). Raise it to "
                   "drop floating sheets from sky/occlusion regions."));
        form->addRow(tr("Min confidence:"), panel.minConfSpin);

        // ---- pi4 page: the official Pi4 Space input contract ------------
        if (variant == QStringLiteral("pi4")) {
            // Two shipped tiers are an upstream accuracy decision, not a
            // catalog gap: make the fact visible where the user looks.
            panel.modelCombo->setToolTip(
                    tr("Pi4 ships two checkpoints (F16 and Q8_0): upstream "
                       "measured the Q6_K / Q5_K tiers and retired them - they "
                       "failed the accuracy gates and are no smaller than "
                       "Q8_0 (Pi4 keeps its non-Linear parameters F32 in every "
                       "tier)."));
            panel.inputTypeCombo = new QComboBox(panel.page);
            panel.inputTypeCombo->setObjectName(
                    QStringLiteral("mapPi4InputType%1").arg(panelTag));
            panel.inputTypeCombo->addItem(tr("Video"));
            panel.inputTypeCombo->addItem(tr("Images"));
            form->addRow(tr("Input type:"), panel.inputTypeCombo);
            panel.videoPath = new QLineEdit(panel.page);
            panel.videoPath->setObjectName(
                    QStringLiteral("mapPi4Video%1").arg(panelTag));
            panel.videoPath->setPlaceholderText(
                    tr("video file: every Nth source frame is sampled"));
            panel.videoPath->setClearButtonEnabled(true);
            auto* videoBrowse = new QPushButton(tr("..."), panel.page);
            videoBrowse->setMaximumWidth(32);
            panel.videoRow = new QWidget(panel.page);
            auto* videoLayout = new QHBoxLayout(panel.videoRow);
            videoLayout->setContentsMargins(0, 0, 0, 0);
            videoLayout->addWidget(panel.videoPath, 1);
            videoLayout->addWidget(videoBrowse);
            form->addRow(tr("Video:"), panel.videoRow);
            panel.trackingCheck = new QCheckBox(
                    tr("Enable dense motion tracking"), panel.page);
            panel.trackingCheck->setObjectName(
                    QStringLiteral("mapPi4Tracking%1").arg(panelTag));
            panel.trackingCheck->setChecked(true);
            panel.trackingCheck->setToolTip(
                    tr("Pi4 tracks every pixel of the query frame through "
                       "all sampled frames (motion decoder + tracker + "
                       "dynamic mask). Disable it for a single image."));
            form->addRow(QString(), panel.trackingCheck);
            panel.strideSpin = new QSpinBox(panel.page);
            panel.strideSpin->setObjectName(
                    QStringLiteral("mapPi4Stride%1").arg(panelTag));
            panel.strideSpin->setRange(1, 60);
            panel.strideSpin->setValue(1);
            form->addRow(tr("Take every Nth source frame:"), panel.strideSpin);
            panel.maxFramesSpin = new QSpinBox(panel.page);
            panel.maxFramesSpin->setObjectName(
                    QStringLiteral("mapPi4MaxFrames%1").arg(panelTag));
            panel.maxFramesSpin->setRange(1, 150);
            panel.maxFramesSpin->setValue(150);
            form->addRow(tr("Maximum sampled frames:"), panel.maxFramesSpin);
            panel.queryFrameSpin = new QSpinBox(panel.page);
            panel.queryFrameSpin->setObjectName(
                    QStringLiteral("mapPi4QueryFrame%1").arg(panelTag));
            panel.queryFrameSpin->setRange(0, 149);
            form->addRow(tr("Tracking query frame (after sampling):"),
                         panel.queryFrameSpin);
            auto* samplingHint = new QLabel(
                    tr("All sampled frames run together in one forward "
                       "(512 px, official loader). Lower the frame limit "
                       "for less GPU memory use."),
                    panel.page);
            samplingHint->setObjectName(
                    QStringLiteral("mapPi4SamplingHint%1").arg(panelTag));
            samplingHint->setWordWrap(true);
            // Span both form columns: a field-column-only hint wraps into a
            // narrow strip and QFormLayout sizes the row from the unwrapped
            // sizeHint, so the wrapped lines collide with the next row.
            form->addRow(samplingHint);
            samplingHint->installEventFilter(this);
            panel.exampleCombo = new QComboBox(panel.page);
            panel.exampleCombo->setObjectName(
                    QStringLiteral("mapPi4Example%1").arg(panelTag));
            for (const MultiViewReconPi4Example& example :
                 multiViewReconPi4Examples()) {
                panel.exampleCombo->addItem(
                        QStringLiteral("%1 (%2, stride %3)")
                                .arg(QString::fromUtf8(example.title),
                                     QString::fromUtf8(example.meta))
                                .arg(example.stride),
                        QString::fromLatin1(example.file));
            }
            panel.exampleCombo->setCurrentIndex(panel.exampleCombo->findData(
                    QStringLiteral("figure_skating.mp4")));
            auto* exampleRow = new QWidget(panel.page);
            auto* exampleLayout = new QHBoxLayout(exampleRow);
            exampleLayout->setContentsMargins(0, 0, 0, 0);
            exampleLayout->addWidget(panel.exampleCombo, 1);
            auto* exampleBtn = new QPushButton(tr("Load"), panel.page);
            exampleBtn->setObjectName(
                    QStringLiteral("mapPi4ExampleLoad%1").arg(panelTag));
            exampleBtn->setToolTip(
                    tr("Loads the official example video (downloaded once "
                       "into the shared test-data cache) with its published "
                       "sampling preset: Video input, tracking on, query "
                       "frame 0, 150 frames. Click Run to reconstruct."));
            exampleLayout->addWidget(exampleBtn);
            form->addRow(tr("Official example:"), exampleRow);

            auto* importScene =
                    new QPushButton(tr("Import scene ZIP..."), panel.page);
            importScene->setObjectName(QStringLiteral("mapPi4ImportScene"));
            form->addRow(QString(), importScene);
            connect(importScene, &QPushButton::clicked, this,
                    &MultiViewReconDialog::pi4SceneImportRequested);

            // One-click Pi4 chrome switch: lives HERE (the control surface),
            // never on the render window - a persistent button there would
            // occlude the scene and the bubble-view hot zone.
            panel.pi4ChromeToggle =
                    new QPushButton(tr("Hide Pi4 UI"), panel.page);
            panel.pi4ChromeToggle->setObjectName(
                    QStringLiteral("pi4ChromeToggle"));
            panel.pi4ChromeToggle->setCheckable(true);
            panel.pi4ChromeToggle->setChecked(true);
            // Always live: before the first run the click records the wanted
            // chrome state, applied when the studio is created; after a run
            // it drives the studio directly. A disabled button reads as a
            // missing control.
            panel.pi4ChromeToggle->setEnabled(true);
            panel.pi4ChromeToggle->setToolTip(
                    tr("Shows / hides the Pi4 Scene Studio dock and the "
                       "render-window panels. Before the first run the "
                       "choice is remembered and applied when the studio "
                       "appears; playback keeps running while hidden."));
            form->addRow(QString(), panel.pi4ChromeToggle);

            connect(videoBrowse, &QPushButton::clicked, this,
                    &MultiViewReconDialog::onBrowseVideo);
            connect(panel.videoPath, &QLineEdit::textChanged, this,
                    &MultiViewReconDialog::syncVideoPreview);
            connect(panel.inputTypeCombo,
                    qOverload<int>(&QComboBox::currentIndexChanged), this,
                    &MultiViewReconDialog::onPi4InputTypeChanged);
            connect(panel.trackingCheck, &QCheckBox::toggled, this,
                    &MultiViewReconDialog::onPi4TrackingToggled);
            connect(exampleBtn, &QPushButton::clicked, this,
                    &MultiViewReconDialog::onLoadPi4Example);
            connect(panel.pi4ChromeToggle, &QPushButton::toggled, this,
                    [this, toggle = panel.pi4ChromeToggle](bool on) {
                        toggle->setText(on ? tr("Hide Pi4 UI")
                                           : tr("Show Pi4 UI"));
                        emit pi4ChromeVisibilityRequested(on);
                    });
        }

        const QString display = variant;
        new QListWidgetItem(display, m_modelList);
        m_modelStack->addWidget(panel.page);
        m_panels.append(panel);

        connect(panel.modelCombo,
                qOverload<int>(&QComboBox::currentIndexChanged), this,
                &MultiViewReconDialog::onModelComboChanged);
        connect(customBrowse, &QPushButton::clicked, this,
                &MultiViewReconDialog::onBrowseCustomModel);
    }
    if (m_modelList->count() > 0) m_modelList->setCurrentRow(0);
    populateModelCombo(m_panels.first());
}

void MultiViewReconDialog::populateModelCombo(MultiViewReconPanel& panel,
                                              const QString& keepFilename) {
    if (panel.modelCombo == nullptr) return;
    panel.modelCombo->blockSignals(true);
    panel.modelCombo->clear();
    const auto models = MultiViewReconHelpers::modelsForVariant(panel.variant);
    int defaultRow = -1;
    int q8FallbackRow = -1;
    for (const auto& model : models) {
        // Item text MUST carry the quantization note: displayName is
        // constant across the quantization rows of one variant, so the
        // bare displayName renders 4 indistinguishable entries (qYOLO's
        // modelDisplayLabel contract).
        panel.modelCombo->addItem(
                MultiViewReconHelpers::modelDisplayLabel(model),
                model.filename);
        if (model.quantNote.contains(QStringLiteral("(recommended)"))) {
            defaultRow = panel.modelCombo->count() - 1;
        } else if (q8FallbackRow < 0 &&
                   model.filename.contains(QStringLiteral("q8_0"))) {
            // Belt-and-braces fallback if a future catalog row loses the
            // marker: the smallest fast default stays the pick.
            q8FallbackRow = panel.modelCombo->count() - 1;
        }
        if (!keepFilename.isEmpty() && model.filename == keepFilename) {
            defaultRow = panel.modelCombo->count() - 1;
        }
    }
    panel.modelCombo->addItem(tr("Custom path..."), QString());
    if (defaultRow < 0) defaultRow = q8FallbackRow;
    if (defaultRow >= 0) {
        panel.modelCombo->setCurrentIndex(defaultRow);
    }
    panel.modelCombo->blockSignals(false);
    applyModelRowVisibility(panel);
}

void MultiViewReconDialog::applyModelRowVisibility(MultiViewReconPanel& panel) {
    const bool custom = panel.modelCombo != nullptr &&
                        panel.modelCombo->currentData().toString().isEmpty();
    panel.customModelRow->setVisible(custom);
}

void MultiViewReconDialog::syncArchitectureControls() {
    auto* panel = currentPanel();
    if (panel == nullptr) return;
    const bool monocular =
            MultiViewReconHelpers::isMonocularVariant(panel->variant);
    const bool loopmap = panel->variant == QStringLiteral("loopmap");
    const bool posed =
            MultiViewReconHelpers::publishesCameraPoses(panel->variant);
    auto syncControl = [](QWidget* widget, bool enabled,
                          const QString& disabledTip) {
        if (widget == nullptr) return;
        const char* key = "cvFullToolTip";
        QVariant full = widget->property(key);
        if (!full.isValid()) {
            widget->setProperty(key, widget->toolTip());
            full = widget->toolTip();
        }
        widget->setEnabled(enabled);
        widget->setToolTip(enabled ? full.toString() : disabledTip);
    };
    syncControl(m_referenceFrameCheck, posed,
                tr("%1 publishes no camera poses, so the benchmark "
                   "reference-frame anchor (and reference camera centers) does "
                   "not apply; the result stays in the model's own camera "
                   "frame.")
                        .arg(panel->variant));
    const bool baAvailable = MultiViewReconBundleAdjust::available();
    syncControl(m_bundleAdjustCheck, baAvailable && posed,
                baAvailable ? tr("%1 publishes no camera poses; bundle "
                                 "adjustment needs posed cameras, so it is "
                                 "unavailable for this model.")
                                      .arg(panel->variant)
                            : tr("Unavailable: %1")
                                      .arg(QString::fromLatin1(
                                              MultiViewReconBundleAdjust::
                                                      unavailableReason())));
    syncControl(m_refImagesEdit, posed,
                tr("%1 publishes no camera poses; reference camera centers "
                   "cannot anchor it.")
                        .arg(panel->variant));
    if (m_refCoordsCombo != nullptr) {
        const char* key = "cvFullToolTip";
        if (!m_refCoordsCombo->property(key).isValid()) {
            m_refCoordsCombo->setProperty(key, m_refCoordsCombo->toolTip());
        }
        m_refCoordsCombo->setEnabled(posed);
        m_refCoordsCombo->setToolTip(
                posed ? m_refCoordsCombo->property(key).toString()
                      : tr("%1 publishes no camera poses; reference camera "
                           "centers cannot anchor it.")
                                .arg(panel->variant));
    }
    if (panel->minConfSpin != nullptr) {
        if (loopmap) {
            panel->minConfSpin->setEnabled(false);
            panel->minConfSpin->setToolTip(
                    tr("LoopMap publishes no confidence map; the scene "
                       "filter keeps every valid point, so the confidence "
                       "floor does not apply."));
        } else if (monocular) {
            panel->minConfSpin->setEnabled(false);
            panel->minConfSpin->setToolTip(
                    tr("MoGe-2/MoGe-3 publish no confidence map; validity is "
                       "the binary mask (sigmoid > 0.5, plus the depth > 0 "
                       "gate on MoGe-3), so the confidence floor does not "
                       "apply."));
        } else {
            panel->minConfSpin->setEnabled(true);
            MultiViewReconModelEntry entry;
            if (MultiViewReconHelpers::findModelByFilename(
                        panel->modelCombo != nullptr
                                ? panel->modelCombo->currentData().toString()
                                : QString(),
                        &entry) &&
                entry.confFilter == QStringLiteral("percentile")) {
                panel->minConfSpin->setToolTip(
                        tr("Confidence percentile (official MapAnything "
                           "semantics): drops the lowest N percent of "
                           "confidences before fusion."));
            } else {
                panel->minConfSpin->setToolTip(
                        tr("Normalized confidence floor in [0,1), "
                           "family-unified: sigmoid(logit) for the pi3 "
                           "family, the published probability for pi4, "
                           "(conf-1)/conf for the 1+exp families."));
            }
        }
    }
}

int MultiViewReconDialog::viewCap() const {
    auto* panel = currentPanel();
    if (panel == nullptr) return kMaxViews;
    if (panel->inputTypeCombo != nullptr) return kPi4ViewCap;
    return kMaxViews;
}

bool MultiViewReconDialog::isMonocularPage() const {
    auto* panel = currentPanel();
    return panel != nullptr &&
           MultiViewReconHelpers::isMonocularVariant(panel->variant);
}

MultiViewReconPanel* MultiViewReconDialog::pi4Panel() const {
    for (int i = 0; i < m_panels.size(); ++i) {
        if (m_panels[i].inputTypeCombo != nullptr) {
            return const_cast<MultiViewReconPanel*>(&m_panels[i]);
        }
    }
    return nullptr;
}

void MultiViewReconDialog::showPi4Page() {
    for (int i = 0; i < m_panels.size(); ++i) {
        if (m_panels[i].inputTypeCombo != nullptr) {
            m_modelList->setCurrentRow(i);
            return;
        }
    }
}

void MultiViewReconDialog::onBrowseVideo() {
    auto* panel = currentPanel();
    if (panel == nullptr || panel->videoPath == nullptr) return;
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a video"),
            QFileInfo(panel->videoPath->text()).absolutePath(),
            tr("Videos (*.mp4 *.mov *.avi *.mkv *.webm *.m4v);;All files (*)"));
    if (!path.isEmpty()) panel->videoPath->setText(path);
}

void MultiViewReconDialog::onBrowseLoopVideo() {
    auto* panel = currentPanel();
    if (panel == nullptr || panel->loopVideoPathEdit == nullptr) return;
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a video"),
            QFileInfo(panel->loopVideoPathEdit->text()).absolutePath(),
            tr("Videos (*.mp4 *.mov *.avi *.mkv *.webm *.m4v);;All files (*)"));
    if (!path.isEmpty()) panel->loopVideoPathEdit->setText(path);
}

void MultiViewReconDialog::onBrowseLoopAutoSaveDir() {
    MultiViewReconPanel* panel = panelForVariant(QStringLiteral("loopmap"));
    if (panel == nullptr || panel->loopAutoSaveDirEdit == nullptr) return;
    const QString current = panel->loopAutoSaveDirEdit->text().trimmed();
    const QString start = current.isEmpty() ? QDir::homePath() : current;
    const QString dir = QFileDialog::getExistingDirectory(
            this, tr("Select LoopMap auto-save folder"), start);
    if (dir.isEmpty()) return;
    panel->loopAutoSaveDirEdit->setText(dir.trimmed());
    if (panel->loopAutoSaveRow != nullptr) {
        panel->loopAutoSaveRow->setVisible(true);
    }
    bool enabled = true;
    if (panel->loopAutoSaveCheck != nullptr) {
        panel->loopAutoSaveCheck->blockSignals(true);
        panel->loopAutoSaveCheck->setChecked(true);
        panel->loopAutoSaveCheck->blockSignals(false);
        enabled = panel->loopAutoSaveCheck->isChecked();
    }
    m_rpcTransientAutoSave = false;
    emit loopAutoSaveChanged(enabled, dir.trimmed());
}

void MultiViewReconDialog::setLoopAutoSaveConfig(bool enabled,
                                                 const QString& dir) {
    MultiViewReconPanel* panel = panelForVariant(QStringLiteral("loopmap"));
    if (panel == nullptr) return;
    if (panel->loopAutoSaveCheck != nullptr) {
        panel->loopAutoSaveCheck->blockSignals(true);
        panel->loopAutoSaveCheck->setChecked(enabled);
        panel->loopAutoSaveCheck->blockSignals(false);
    }
    if (panel->loopAutoSaveDirEdit != nullptr) {
        panel->loopAutoSaveDirEdit->blockSignals(true);
        panel->loopAutoSaveDirEdit->setText(dir.trimmed());
        panel->loopAutoSaveDirEdit->blockSignals(false);
    }
    if (panel->loopAutoSaveRow != nullptr) {
        panel->loopAutoSaveRow->setVisible(enabled);
    }
}

void MultiViewReconDialog::setLoopAutoSaveConfigTransient(bool enabled,
                                                          const QString& dir) {
    setLoopAutoSaveConfig(enabled, dir);
    // Suppress only the injected auto-save keys; a full RPC run sets
    // m_rpcTransientConfig separately and restores the panel on finish.
    m_rpcTransientAutoSave = true;
}

void MultiViewReconDialog::onPi4InputTypeChanged(int index) {
    auto* panel = currentPanel();
    if (panel == nullptr || panel->videoRow == nullptr) return;
    // Video: the shared image list is ignored (the worker samples the
    // video); Images: the shared list is the input (stride / frame limit
    // still apply, like the official load_images directory branch).
    panel->videoRow->setVisible(index == 0);
    syncVideoPreview();
}

void MultiViewReconDialog::onPi4TrackingToggled(bool checked) {
    auto* panel = currentPanel();
    if (panel == nullptr || panel->queryFrameSpin == nullptr) return;
    panel->queryFrameSpin->setEnabled(checked);
}

void MultiViewReconDialog::setPi4ChromeVisible(bool visible) {
    MultiViewReconPanel* panel = pi4Panel();
    if (panel == nullptr || panel->pi4ChromeToggle == nullptr) return;
    panel->pi4ChromeToggle->setEnabled(true);
    panel->pi4ChromeToggle->blockSignals(true);
    panel->pi4ChromeToggle->setChecked(visible);
    panel->pi4ChromeToggle->blockSignals(false);
    panel->pi4ChromeToggle->setText(visible ? tr("Hide Pi4 UI")
                                            : tr("Show Pi4 UI"));
}

bool MultiViewReconDialog::pi4ChromeWanted() const {
    const MultiViewReconPanel* panel = pi4Panel();
    return panel == nullptr || panel->pi4ChromeToggle == nullptr ||
           panel->pi4ChromeToggle->isChecked();
}

bool MultiViewReconDialog::eventFilter(QObject* watched, QEvent* event) {
    // QFormLayout derives row height from the unwrapped sizeHint, so a
    // word-wrapped hint needs its minimum height pinned to the wrapped
    // height whenever its width changes (narrow dialog -> more lines).
    if (event->type() == QEvent::Resize) {
        auto* label = qobject_cast<QLabel*>(watched);
        if (label != nullptr && label->wordWrap() && label->width() > 0) {
            const int h = label->heightForWidth(label->width());
            if (h > 0 && label->minimumHeight() != h)
                label->setMinimumHeight(h);
        }
    }
    return QDialog::eventFilter(watched, event);
}

void MultiViewReconDialog::onLoadPi4Example() {
    auto* panel = currentPanel();
    if (panel == nullptr || panel->exampleCombo == nullptr) return;
    applyPi4Example(panel->exampleCombo->currentIndex());
}

bool MultiViewReconDialog::applyPi4Example(int index) {
    const auto& examples = multiViewReconPi4Examples();
    if (index < 0 || index >= examples.size()) return false;
    auto* panel = pi4Panel();
    if (panel == nullptr) return false;
    const MultiViewReconPi4Example& example = examples[index];
    // Official load_example: Video input, tracking on, query frame 0, the
    // catalog stride and the 150-frame limit.
    panel->inputTypeCombo->setCurrentIndex(0);
    panel->trackingCheck->setChecked(true);
    panel->queryFrameSpin->setValue(0);
    panel->strideSpin->setValue(example.stride);
    panel->maxFramesSpin->setValue(150);
    panel->exampleCombo->setCurrentIndex(index);
    const QString video = ecvTestDataRepository::instance().findDatasetFile(
            Dataset::Pi4Examples, QString::fromLatin1(example.file));
    if (video.isEmpty()) {
        // Shared preparation chain (download -> extract); datasetReady
        // settles it and the fill resumes there. A cache miss is not an
        // error, and filling never runs the model (Run is explicit).
        if (m_testDataBusy || m_downloadInProgress) {
            appendLog(tr("[Warning] A download is already in progress."));
            return false;
        }
        m_pendingPi4Example = index;
        beginTestDataPreparation(
                Dataset::Pi4Examples,
                tr("[MultiViewRecon] Preparing the official Pi4 example "
                   "videos (download/extract as needed)..."));
        ecvTestDataRepository::instance().ensureDatasetReady(
                Dataset::Pi4Examples);
        return false;
    }
    panel->videoPath->setText(video);
    appendLog(tr("[MultiViewRecon] Loaded the official example '%1' (%2): "
                 "stride %3, tracking on, query frame 0. Press Run to "
                 "reconstruct.")
                      .arg(QString::fromUtf8(example.title), video)
                      .arg(example.stride));
    return true;
}

MultiViewReconPanel* MultiViewReconDialog::currentPanel() const {
    const int row = m_modelList != nullptr ? m_modelList->currentRow() : -1;
    if (row < 0 || row >= m_panels.size()) return nullptr;
    return const_cast<MultiViewReconPanel*>(&m_panels[row]);
}

MultiViewReconPanel* MultiViewReconDialog::panelForVariant(
        const QString& variant) const {
    for (int i = 0; i < m_panels.size(); ++i) {
        if (m_panels[i].variant == variant) {
            return const_cast<MultiViewReconPanel*>(&m_panels[i]);
        }
    }
    return nullptr;
}

MultiViewReconPanel* MultiViewReconDialog::panelForFilename(
        const QString& filename) const {
    for (int i = 0; i < m_panels.size(); ++i) {
        auto* panel = const_cast<MultiViewReconPanel*>(&m_panels[i]);
        if (panel->modelCombo == nullptr) continue;
        const int idx = panel->modelCombo->findData(filename);
        if (idx >= 0) return panel;
    }
    return nullptr;
}

void MultiViewReconDialog::applyModelDefaults(MultiViewReconPanel& panel) {
    applyModelRowVisibility(panel);
    if (panel.modelCombo == nullptr) return;
    MultiViewReconModelEntry entry;
    if (!MultiViewReconHelpers::findModelByFilename(
                panel.modelCombo->currentData().toString(), &entry)) {
        return;
    }
    // Official-parity inference defaults for the selected checkpoint
    // (sources documented on aicore_multi_view_recon_model_entry): the resize
    // mode and the confidence-filter semantics follow the upstream repo's
    // own reconstruction recipe.
    if (panel.resizeModeCombo != nullptr &&
        !entry.defaultResizeMode.isEmpty()) {
        const int modeIdx =
                panel.resizeModeCombo->findText(entry.defaultResizeMode);
        if (modeIdx >= 0) panel.resizeModeCombo->setCurrentIndex(modeIdx);
    }
    if (panel.minConfSpin == nullptr) return;
    if (entry.confFilter == QStringLiteral("percentile")) {
        // Official MapAnything gradio semantics: drop the lowest N
        // percent of confidences.
        panel.minConfSpin->setRange(1.0, 99.0);
        panel.minConfSpin->setSingleStep(1.0);
        panel.minConfSpin->setDecimals(0);
        panel.minConfSpin->setValue(entry.defaultMinConf);
        panel.minConfSpin->setSuffix(QStringLiteral("%"));
        panel.minConfSpin->setToolTip(
                tr("Confidence percentile (official MapAnything "
                   "semantics): drops the lowest N percent of "
                   "confidences before fusion."));
    } else {
        panel.minConfSpin->setRange(0.0, 0.99);
        panel.minConfSpin->setSingleStep(0.05);
        panel.minConfSpin->setDecimals(2);
        panel.minConfSpin->setValue(entry.defaultMinConf);
        panel.minConfSpin->setSuffix(QString());
        panel.minConfSpin->setToolTip(
                tr("Normalized confidence floor in [0,1), "
                   "family-unified: sigmoid(logit) for the pi3 family, "
                   "the published probability for pi4, "
                   "(conf-1)/conf for the 1+exp families."));
    }
}

void MultiViewReconDialog::onModelComboChanged(int index) {
    Q_UNUSED(index);
    auto* panel = currentPanel();
    if (panel == nullptr) return;
    panel->explicitModelChoice = true;
    applyModelDefaults(*panel);
    syncArchitectureControls();
}

void MultiViewReconDialog::onBrowseCustomModel() {
    auto* panel = currentPanel();
    if (panel == nullptr) return;
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a MultiViewRecon GGUF"), modelCacheDir(),
            tr("GGUF models (*.gguf)"));
    if (path.isEmpty()) return;
    panel->customModelPath->setText(path);
    panel->modelCombo->setCurrentIndex(panel->modelCombo->count() - 1);
    panel->explicitModelChoice = true;
}

void MultiViewReconDialog::onBrowseReferenceCameras() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select reference camera positions"),
            QFileInfo(m_refImagesEdit->text()).absolutePath(),
            tr("Text files (*.txt *.csv);;All files (*)"));
    if (!path.isEmpty()) m_refImagesEdit->setText(path);
}

void MultiViewReconDialog::refreshModelList() {
    for (auto& panel : m_panels) {
        populateModelCombo(panel, panel.modelCombo->currentData().toString());
    }
    if (MultiViewReconPanel* panel = currentPanel()) {
        if (panel->modelCombo != nullptr && panel->modelCombo->count() > 0) {
            applyModelDefaults(*panel);
        }
    }
}

QStringList MultiViewReconDialog::resolveInputPaths() const {
    QStringList paths;
    for (int i = 0; i < m_imageList->count(); ++i) {
        const QString text = m_imageList->item(i)->text();
        if (!text.startsWith(QStringLiteral("db://"))) {
            paths.append(text);
        }
    }
    return paths;
}

void MultiViewReconDialog::onRun() {
    if (m_taskRunning || m_testDataBusy || m_downloadInProgress) return;
    m_lastTaskError.clear();
    if (!ensureModelAvailable()) return;
    auto* panel = currentPanel();
    const bool pi4 = panel != nullptr && panel->inputTypeCombo != nullptr;
    const bool pi4Video = pi4 && panel->inputTypeCombo->currentIndex() == 0;
    const bool monocular = isMonocularPage();
    if (pi4Video && panel->videoPath->text().trimmed().isEmpty()) {
        appendLog(tr("[Error] Upload a video or select an example first."));
        return;
    }
    const bool loopmapPage =
            panel != nullptr && panel->loopVideoPathEdit != nullptr;
    const bool loopVideo =
            loopmapPage &&
            !panel->loopVideoPathEdit->text().trimmed().isEmpty();
    if (loopVideo &&
        !QFileInfo::exists(panel->loopVideoPathEdit->text().trimmed())) {
        appendLog(tr("[Error] Video not found: %1")
                          .arg(panel->loopVideoPathEdit->text().trimmed()));
        return;
    }
    // MoGe-2/MoGe-3 are single-image models: the list keeps the whole scene
    // so any frame can be selected, and Run feeds exactly the selected one.
    auto collectInputPaths = [this, monocular]() -> QStringList {
        if (!monocular) return resolveInputPaths();
        QListWidgetItem* item = m_imageList->currentItem();
        if (item == nullptr && m_imageList->count() > 0) {
            item = m_imageList->item(0);
        }
        return item != nullptr ? QStringList{item->text()} : QStringList();
    };
    QStringList paths = collectInputPaths();
    if (paths.isEmpty() && !pi4Video && !loopVideo) {
        // Chain completion: a selected test scene that is already on disk
        // (downloaded + extracted) fills the view list automatically
        // instead of demanding another manual click.
        const int sceneIndex = m_testSceneCombo->currentIndex();
        if (sceneIndex >= 0 &&
            sceneIndex < (int)(sizeof(kSceneKinds) / sizeof(kSceneKinds[0])) &&
            ecvTestDataRepository::instance().isDatasetAvailable(
                    kSceneKinds[sceneIndex]) &&
            loadTestDataScene(kSceneKinds[sceneIndex])) {
            paths = collectInputPaths();
        }
    }
    if (!pi4Video && !loopVideo && paths.isEmpty()) {
        appendLog(
                tr("[Error] No input images — add files, import from the "
                   "DB, or click Use test data."));
        return;
    }
    if (!loopVideo && paths.size() > viewCap()) {
        appendLog(tr("[Error] Too many views (%1 > %2) — the inter-frame "
                     "attention cost grows quadratically with the view "
                     "count.")
                          .arg(paths.size())
                          .arg(viewCap()));
        return;
    }
    Settings s;
    s.modelVariant = panel->variant;
    s.modelPath = panel->modelCombo->currentData().toString().isEmpty()
                          ? panel->customModelPath->text()
                          : modelCacheDir() + QStringLiteral("/") +
                                    panel->modelCombo->currentData().toString();
    if (panel->modelCombo->currentData().toString().isEmpty() &&
        !QFileInfo::exists(s.modelPath)) {
        appendLog(tr("[Error] Custom model not found: %1").arg(s.modelPath));
        return;
    }
    s.imagePaths = paths;
    s.device = ecvAICoreUi::currentDeviceId(m_deviceCombo);
    s.threads = m_threads->value();
    s.imageSize = panel->imageSizeSpin != nullptr
                          ? panel->imageSizeSpin->value()
                          : MultiViewReconWorker::kPi4ImageSize;
    s.resizeMode =
            panel->resizeModeCombo != nullptr
                    ? panel->resizeModeCombo->currentText()
                    : QString::fromLatin1(MultiViewReconWorker::kPi4ResizeMode);
    s.outSizeOriginal = panel->outSizeOriginalCheck != nullptr &&
                        panel->outSizeOriginalCheck->isChecked();
    s.addPointCloud = panel->addPointCloudCheck->isChecked();
    s.addDepthRasters = panel->addDepthCheck->isChecked();
    s.addPerViewClouds = panel->addPerViewCheck->isChecked();
    s.responsiveStreaming = panel->responsiveCheck->isChecked();
    s.minConf = (float)panel->minConfSpin->value();
    if (panel->loopMaxStepsSpin != nullptr) {
        s.loopMaxSteps = panel->loopMaxStepsSpin->value();
    }
    if (panel->loopCutoffSpin != nullptr) {
        s.loopCutoff = panel->loopCutoffSpin->value();
    }
    if (panel->loopPatienceSpin != nullptr) {
        s.loopPatience = panel->loopPatienceSpin->value();
    }
    if (panel->loopDecodeAllCheck != nullptr) {
        s.loopDecodeAll = panel->loopDecodeAllCheck->isChecked();
    }
    if (panel->loopDecodeStepsEdit != nullptr && !s.loopDecodeAll) {
        s.loopDecodeSteps.clear();
        const QStringList parts =
                panel->loopDecodeStepsEdit->text().split(QLatin1Char(','));
        for (const QString& part : parts) {
            if (part.trimmed().isEmpty()) continue;
            bool ok = false;
            const int step = part.trimmed().toInt(&ok);
            if (!ok || step < 1 || step > s.loopMaxSteps) {
                appendLog(tr("[Error] Extra decoded passes must be "
                             "comma-separated integers in [1, %1].")
                                  .arg(s.loopMaxSteps));
                return;
            }
            s.loopDecodeSteps.push_back(step);
        }
    }
    if (panel->loopF32AccuracyCheck != nullptr) {
        s.loopF32Accuracy = panel->loopF32AccuracyCheck->isChecked();
    }
    if (panel->loopAccelerateCombo != nullptr) {
        s.loopAccelerate = panel->loopAccelerateCombo->currentData().toString();
    }
    if (panel->loopAccelerateBackendCombo != nullptr) {
        s.loopAccelerateBackend =
                panel->loopAccelerateBackendCombo->currentData().toString();
    }
    if (panel->loopMemoryModeCombo != nullptr) {
        s.loopMemoryPreset =
                panel->loopMemoryModeCombo->currentData().toString();
    }
    if (panel->loopQuantizeCombo != nullptr) {
        s.loopQuantizeWeights = panel->loopQuantizeCombo->currentData().toInt();
    }
    if (panel->loopChunkTokensSpin != nullptr) {
        s.loopChunkTokens = panel->loopChunkTokensSpin->value();
    }
    if (panel->loopRetainedOutputsCombo != nullptr) {
        s.loopRetainedOutputs =
                panel->loopRetainedOutputsCombo->currentData().toInt();
    }
    if (panel->loopNumGpusSpin != nullptr) {
        s.loopNumGpus = panel->loopNumGpusSpin->value();
    }
    if (panel->loopAutoSaveCheck != nullptr) {
        s.loopAutoSave = panel->loopAutoSaveCheck->isChecked();
    }
    if (panel->loopAutoSaveDirEdit != nullptr) {
        s.loopAutoSaveDir = panel->loopAutoSaveDirEdit->text().trimmed();
    }
    if (panel->loopModeCombo != nullptr) {
        s.loopSlam = panel->loopModeCombo->currentIndex() == 1;
    }
    if (panel->loopVideoPathEdit != nullptr) {
        s.loopVideoPath = panel->loopVideoPathEdit->text().trimmed();
    }
    if (panel->loopVideoFpsSpin != nullptr) {
        s.loopVideoFps = panel->loopVideoFpsSpin->value();
    }
    if (panel->loopSlamFpsSpin != nullptr) {
        s.loopSlamFps = panel->loopSlamFpsSpin->value();
    }
    if (panel->loopSlamMaxKeyframesSpin != nullptr) {
        s.loopSlamMaxKeyframes = panel->loopSlamMaxKeyframesSpin->value();
    }
    if (panel->loopSlamTokenBudgetSpin != nullptr) {
        s.loopSlamTokenBudget = panel->loopSlamTokenBudgetSpin->value();
    }
    if (panel->loopSlamKeyframeHzSpin != nullptr) {
        s.loopSlamKeyframeHz = panel->loopSlamKeyframeHzSpin->value();
    }
    if (panel->loopSlamMinKeyframeHzSpin != nullptr) {
        s.loopSlamMinKeyframeHz = panel->loopSlamMinKeyframeHzSpin->value();
    }
    s.anchorToReferenceFrame = m_referenceFrameCheck != nullptr &&
                               m_referenceFrameCheck->isEnabled() &&
                               m_referenceFrameCheck->isChecked();
    s.bundleAdjust = m_bundleAdjustCheck != nullptr &&
                     m_bundleAdjustCheck->isEnabled() &&
                     m_bundleAdjustCheck->isChecked();
    const bool refEnabled =
            m_refImagesEdit != nullptr && m_refImagesEdit->isEnabled();
    s.refImagesPath =
            refEnabled ? m_refImagesEdit->text().trimmed() : QString();
    s.refIsGps = refEnabled && m_refCoordsCombo->currentIndex() == 1;
    if (!s.refImagesPath.isEmpty() && !QFileInfo::exists(s.refImagesPath)) {
        appendLog(tr("[Error] Reference cameras file not found: %1")
                          .arg(s.refImagesPath));
        return;
    }
    if (pi4) {
        s.pi4Input = true;
        s.inputType = pi4Video ? 0 : 1;
        s.videoPath = pi4Video ? panel->videoPath->text().trimmed() : QString();
        s.stride = panel->strideSpin->value();
        s.maxFrames = panel->maxFramesSpin->value();
        s.tracking = panel->trackingCheck->isChecked();
        s.queryFrame = panel->queryFrameSpin->value();
        if (pi4Video && !QFileInfo::exists(s.videoPath)) {
            appendLog(tr("[Error] Video not found: %1").arg(s.videoPath));
            return;
        }
        // The query frame indexes the SAMPLED frames; the worker validates
        // it against the sampled count once the video is read.
        if (s.tracking && !pi4Video && s.queryFrame >= paths.size()) {
            appendLog(tr("[Error] Only %1 frames were sampled. Query frame "
                         "must be from 0 to %2, after sampling.")
                              .arg(paths.size())
                              .arg(paths.size() - 1));
            return;
        }
    }
    saveSettings();
    emit runRequested(s);
}

void MultiViewReconDialog::onCancel() {
    if (m_testDataBusy) {
        m_testDataBusy = false;
        m_pendingPi4Example = -1;
        m_testDataBtn->setEnabled(!m_taskRunning);
        m_runBtn->setEnabled(!m_taskRunning);
        m_cancelBtn->setEnabled(m_taskRunning);
        m_progress->setRange(0, 100);
        m_progress->setValue(0);
        m_taskStatusLabel->clear();
        ecvTestDataRepository::instance().cancelDownload();
        appendLog(tr("[MultiViewRecon] Test-data preparation cancelled."));
        return;
    }
    if (m_downloadInProgress) {
        cancelDownload();
        return;
    }
    emit cancelRequested();
}

void MultiViewReconDialog::onAddImages() {
    // Continue in the directory of the already-listed images (sample fill
    // or a previous pick) instead of resetting to an arbitrary location.
    const QString current =
            m_imageList->count() ? m_imageList->item(0)->text() : QString();
    const QStringList files = ecvAICoreUi::browseInputImages(
            this, current, tr("Select the multi-view image set"));
    for (const QString& file : files) {
        if (m_imageList->count() >= viewCap()) {
            appendLog(tr("[Warning] View cap (%1) reached; extra files "
                         "ignored.")
                              .arg(viewCap()));
            break;
        }
        m_imageList->addItem(file);
    }
    updatePreview();
}

void MultiViewReconDialog::onRemoveSelectedImages() {
    for (QListWidgetItem* item : m_imageList->selectedItems()) {
        delete m_imageList->takeItem(m_imageList->row(item));
    }
    updatePreview();
}

void MultiViewReconDialog::onClearImages() {
    m_imageList->clear();
    updatePreview();
}

void MultiViewReconDialog::onInputSelectionChanged() { updatePreview(); }

void MultiViewReconDialog::syncVideoPreview() {
    auto* panel = currentPanel();
    const bool videoMode = panel != nullptr &&
                           panel->inputTypeCombo != nullptr &&
                           panel->inputTypeCombo->currentIndex() == 0;
    const QString path =
            videoMode ? panel->videoPath->text().trimmed() : QString();
    const bool show = videoMode && !path.isEmpty() && QFileInfo::exists(path);
    if (m_videoPreview != nullptr) {
#ifdef HAS_OPENCV_FACE_CAPTURE
        if (show) {
            if (!m_videoPreview->isVisible() ||
                m_videoPreview->videoFilePath() != path) {
                // Preview semantics: a fill (test data or a file pick)
                // parks on the first frame; the shared Play button starts
                // playback only on the user's explicit click.
                m_videoPreview->startVideoFilePaused(path);
            }
        } else if (m_videoPreview->isActive()) {
            m_videoPreview->stopStream();
        }
#endif
        m_videoPreview->setVisible(show);
    }
    m_previewLabel->setVisible(!show);
    if (m_previewTransportBox != nullptr) {
        m_previewTransportBox->setVisible(!show);
    }
}

void MultiViewReconDialog::updatePreview() {
    QListWidgetItem* item = m_imageList->currentItem();
    if (item == nullptr && m_imageList->count() > 0) {
        item = m_imageList->item(0);
    }
    if (item == nullptr) {
        m_previewLabel->clearPreview();
        m_playbackIndex = 0;
        m_frameLabel->setText(QStringLiteral("0 / 0"));
        onPreviewPause();
        return;
    }
    m_playbackIndex = m_imageList->row(item);
    showFrame(m_playbackIndex);
}

// ---- shared multi-view preview transport ---------------------------------
// Single preview funnel: every path (transport buttons, auto-play tick,
// list selection, reconstruction progress sync) lands here, so the frame
// counter and the list selection can never disagree.
void MultiViewReconDialog::showFrame(int index) {
    if (index < 0 || index >= m_imageList->count()) return;
    m_playbackIndex = index;
    QListWidgetItem* item = m_imageList->item(index);
    const QString text = item->text();
    if (text.startsWith(QStringLiteral("db://"))) {
        m_previewLabel->clearPreview();  // DB previews come via the plugin
    } else {
        m_previewLabel->setPreviewImage(QImage(text), m_previewLabel->size());
    }
    m_frameLabel->setText(
            QStringLiteral("%1 / %2").arg(index + 1).arg(m_imageList->count()));
    // Keep the list selection on the shown frame (visual feedback without
    // triggering onInputSelectionChanged re-entry: blockSignals guard).
    m_imageList->blockSignals(true);
    m_imageList->setCurrentRow(index);
    m_imageList->blockSignals(false);
}

void MultiViewReconDialog::onPreviewPlay() {
    if (m_imageList->count() == 0) return;
    m_playbackActive = true;
    m_reconstructionOwnsPreview = false;
    m_playTimer->start();
}

void MultiViewReconDialog::onPreviewPause() {
    m_playbackActive = false;
    m_playTimer->stop();
}

void MultiViewReconDialog::onPreviewPrev() {
    onPreviewPause();
    showFrame((m_playbackIndex - 1 + m_imageList->count()) %
              std::max(1, m_imageList->count()));
}

void MultiViewReconDialog::onPreviewReset() {
    onPreviewPause();
    showFrame(0);
}

void MultiViewReconDialog::onPlayTick() {
    if (m_imageList->count() == 0) {
        onPreviewPause();
        return;
    }
    // Wrap-around flip-through (a view sequence has no inherent end).
    showFrame((m_playbackIndex + 1) % m_imageList->count());
}

bool MultiViewReconDialog::ensureModelAvailable() {
    auto* panel = currentPanel();
    if (panel == nullptr) return false;
    const QString filename = panel->modelCombo->currentData().toString();
    if (filename.isEmpty()) {
        return QFileInfo::exists(panel->customModelPath->text());
    }
    const QString path = modelCacheDir() + QStringLiteral("/") + filename;
    MultiViewReconModelEntry entry;
    MultiViewReconHelpers::findModelByFilename(filename, &entry);
    const auto anchor = ecvAssetIntegrity::Anchor{
            QCryptographicHash::Sha256,
            ecvAssetIntegrity::PinnedDigest(filename)};
    if (ecvAssetIntegrity::isVerified(
                path, anchor, 64 * 1024, /*requireGgufMagic=*/true,
                ecvAssetIntegrity::OnMiss::CheapChecksOnly, entry.sizeBytes)) {
        return true;
    }
    appendLog(tr("[MultiViewRecon] Model not cached: %1 — starting the "
                 "download (%2).")
                      .arg(filename, ecvModelDownloader::formatFileSize(
                                             entry.sizeBytes)));
    if (m_downloadInProgress) {
        appendLog(tr("[Warning] A download is already in progress."));
        return false;
    }
    m_pendingAfterDownload = QStringLiteral("__run__");
    startDownload(entry);
    return false;
}

void MultiViewReconDialog::startDownload(
        const MultiViewReconModelEntry& model) {
    m_downloadInProgress = true;
    m_downloadCancelled = false;
    m_downloadFilename = model.filename;
    m_runBtn->setEnabled(false);
    m_testDataBtn->setEnabled(false);
    m_cancelBtn->setEnabled(true);
    // Show an unmistakable download state immediately: the native transport
    // reports its first usable byte count only after the HTTP headers arrive,
    // so waiting for the first progress callback left the dialog looking
    // idle while the checkpoint transfer was already running (pulsing bar +
    // filename + enabled Cancel).
    ecvAICoreUi::beginDownloadProgress(m_progress, m_downloadLabel,
                                       model.filename);
    m_taskStatusLabel->clear();
    ecvModelDownloader::Request request;
    request.url = model.downloadUrl;
    request.destPath = modelCacheDir() + QStringLiteral("/") + model.filename;
    request.requireGgufMagic = true;
    request.contentAnchor = ecvAssetIntegrity::Anchor{
            QCryptographicHash::Sha256,
            ecvAssetIntegrity::PinnedDigest(model.filename)};
    request.ingestExactSize =
            request.contentAnchor.digestHex.isEmpty() ? model.sizeBytes : 0;
    m_downloader->download(request);
}

void MultiViewReconDialog::cancelDownload() {
    if (m_downloadInProgress) m_downloadCancelled = true;
    if (m_downloader != nullptr) m_downloader->cancel();
}

void MultiViewReconDialog::onModelDownloadProgress(qint64 received,
                                                   qint64 total) {
    ecvAICoreUi::setDownloadProgress(m_progress, m_downloadLabel, received,
                                     total, m_downloadFilename);
}

void MultiViewReconDialog::onModelDownloadLog(const QString& msg) {
    appendLog(msg);
}

void MultiViewReconDialog::onModelDownloadFinished(bool ok,
                                                   const QString& destPath) {
    m_downloadInProgress = false;
    const bool cancelled = m_downloadCancelled;
    m_downloadCancelled = false;
    m_downloadFilename.clear();
    m_runBtn->setEnabled(!m_taskRunning && !m_testDataBusy);
    m_testDataBtn->setEnabled(!m_taskRunning && !m_testDataBusy);
    m_cancelBtn->setEnabled(m_taskRunning || m_testDataBusy);
    m_downloadLabel->clear();
    ecvAICoreUi::finishDownloadProgress(m_progress, ok);
    m_taskStatusLabel->clear();
    if (!ok) {
        if (cancelled) {
            appendLog(tr("[MultiViewRecon] Model download cancelled."));
        } else {
            appendLog(tr("[Error] Model download failed: %1").arg(destPath));
        }
        m_pendingAfterDownload.clear();
        return;
    }
    appendLog(tr("[MultiViewRecon] Model cached: %1").arg(destPath));
    if (m_pendingAfterDownload == QStringLiteral("__run__")) {
        m_pendingAfterDownload.clear();
        onRun();
    }
}

void MultiViewReconDialog::onModelPageChanged(int row) {
    const int pi4SceneRow =
            (int)(sizeof(kSceneKinds) / sizeof(kSceneKinds[0])) - 1;
    const bool pi4 = row >= 0 && row < m_panels.size() &&
                     m_panels[row].inputTypeCombo != nullptr;
    if (m_inputLabel != nullptr) {
        const bool monocular = row >= 0 && row < m_panels.size() &&
                               MultiViewReconHelpers::isMonocularVariant(
                                       m_panels[row].variant);
        m_inputLabel->setText(
                monocular ? tr("Input image (select one image from the list; "
                               "this monocular model runs the selected image):")
                          : tr("Multi-view input (%1 views max):")
                                    .arg(viewCap()));
    }
    if (pi4) {
        if (m_testSceneCombo->currentIndex() != pi4SceneRow) {
            m_lastImageSceneIndex = m_testSceneCombo->currentIndex();
            m_testSceneCombo->setCurrentIndex(pi4SceneRow);
        }
    } else if (m_testSceneCombo->currentIndex() == pi4SceneRow) {
        m_testSceneCombo->setCurrentIndex(m_lastImageSceneIndex);
    }
    if (row >= 0 && row < m_panels.size() &&
        m_panels[row].modelCombo != nullptr &&
        m_panels[row].modelCombo->count() > 0) {
        applyModelDefaults(m_panels[row]);
    }
    syncArchitectureControls();
    syncVideoPreview();
}

void MultiViewReconDialog::onUseTestData() {
    if (m_testDataBusy || m_downloadInProgress) {
        appendLog(tr("[Warning] A download is already in progress."));
        return;
    }
    const int index = m_testSceneCombo->currentIndex();
    if (index < 0 ||
        index >= (int)(sizeof(kSceneKinds) / sizeof(kSceneKinds[0]))) {
        return;
    }
    const Dataset kind = kSceneKinds[index];
    if (kind == Dataset::Pi4Examples) {
        // Official Pi4 Space example cards: the preset selected on the pi4
        // page is filled into the fields + preview; inference stays an
        // explicit Run.
        showPi4Page();
        auto* panel = pi4Panel();
        applyPi4Example(panel != nullptr && panel->exampleCombo != nullptr
                                ? panel->exampleCombo->currentIndex()
                                : 0);
        return;
    }
    auto& repo = ecvTestDataRepository::instance();
    // Single-call chain: the shared repository owns the download→extract
    // state machine and settles through datasetReady (onTestDataReady then
    // fills the view list). No per-plugin ordering to get wrong.
    m_pendingPi4Example = -1;
    const auto info = ecvTestDataRepository::getDatasetInfo(kind);
    beginTestDataPreparation(
            kind, tr("[MultiViewRecon] Preparing the official test scene "
                     "'%1' (download/extract as needed)...")
                          .arg(info.displayName));
    repo.ensureDatasetReady(kind);
}

void MultiViewReconDialog::beginTestDataPreparation(Dataset kind,
                                                    const QString& logLine) {
    m_testDataBusy = true;
    m_pendingScene = kind;
    m_testDataBtn->setEnabled(false);
    m_runBtn->setEnabled(false);
    m_cancelBtn->setEnabled(true);
    m_progress->setFormat(QString());
    m_progress->setRange(0, 0);  // busy indicator until byte progress arrives
    m_progress->setTextVisible(true);
    m_taskStatusLabel->setText(
            tr("Preparing %1 ...")
                    .arg(ecvTestDataRepository::getDatasetInfo(kind)
                                 .displayName));
    appendLog(logLine);
}

bool MultiViewReconDialog::loadTestDataScene(Dataset kind) {
    const QString root = ecvTestDataRepository::extractPath(kind);
    const QStringList images =
            ecvTestDataRepository::getMultiViewReconSceneImages(root);
    if (images.isEmpty()) {
        appendLog(tr("[Error] No images found under the extracted scene: %1")
                          .arg(root));
        return false;
    }
    m_imageList->clear();
    int added = 0;
    for (const QString& image : images) {
        if (added >= viewCap()) {
            appendLog(tr("[MultiViewRecon] Test scene has %1 views; keeping "
                         "the first %2 (view cap).")
                              .arg(images.size())
                              .arg(viewCap()));
            break;
        }
        m_imageList->addItem(image);
        ++added;
    }
    appendLog(tr("[MultiViewRecon] Loaded %1 views from the test scene (%2).")
                      .arg(added)
                      .arg(ecvTestDataRepository::getDatasetInfo(kind)
                                   .displayName));
    const QDir sceneRoot(root);
    const int gtDepthCount =
            QDir(sceneRoot.filePath(QStringLiteral("depth")))
                    .entryList(QStringList() << QStringLiteral("*.exr"),
                               QDir::Files)
                    .size();
    if (QFileInfo(sceneRoot.filePath(QStringLiteral("scene_meta.json")))
                .isFile() &&
        gtDepthCount > 0) {
        appendLog(tr("[MultiViewRecon] Test scene GT: scene_meta.json + %1 "
                     "depth map(s)%2 (benchmark GT frame available).")
                          .arg(gtDepthCount)
                          .arg(QDir(sceneRoot.filePath(
                                            QStringLiteral("covisibility/v0")))
                                               .exists()
                                       ? tr(" + covisibility")
                                       : QString()));
    } else {
        appendLog(
                tr("[MultiViewRecon] Test scene has no benchmark GT files; "
                   "results stay in the model's camera frame."));
    }
    // The filled views ARE the input: on the pi4 page switch Input type to
    // Images so Run consumes the shared list instead of demanding a video
    // file (Video mode ignores the list entirely).
    auto* panel = currentPanel();
    if (panel != nullptr && panel->inputTypeCombo != nullptr) {
        panel->inputTypeCombo->setCurrentIndex(1);
    }
    updatePreview();
    if (panel != nullptr &&
        MultiViewReconHelpers::isMonocularVariant(panel->variant)) {
        appendLog(tr("[MultiViewRecon] %1 is monocular: select an image in "
                     "the list; Run reconstructs the selected image.")
                          .arg(panel->variant));
    }
    return true;
}

void MultiViewReconDialog::onTestDataProgress(int percent,
                                              const QString& statusText) {
    if (!m_testDataBusy) return;
    if (m_progress->minimum() == m_progress->maximum()) {
        m_progress->setRange(0, 100);
    }
    // The shared repository's status text is already "received / total
    // (pct%)": show it inside the progress bar so size and progress stay
    // merged like every other AICore download.
    m_progress->setTextVisible(true);
    m_progress->setFormat(statusText);
    setProgress(percent, 100);
    const auto info = ecvTestDataRepository::getDatasetInfo(m_pendingScene);
    m_taskStatusLabel->setText(tr("Downloading %1").arg(info.displayName));
}

void MultiViewReconDialog::onTestDataLog(const QString& message) {
    if (!m_testDataBusy) return;
    appendLog(message);
}

void MultiViewReconDialog::onTestDataReady(
        bool success, ecvTestDataRepository::Dataset kind) {
    if (!m_testDataBusy || kind != m_pendingScene) return;
    m_testDataBusy = false;
    m_testDataBtn->setEnabled(!m_taskRunning);
    m_runBtn->setEnabled(!m_taskRunning);
    m_cancelBtn->setEnabled(m_taskRunning);
    m_progress->setRange(0, 100);
    m_progress->setValue(0);
    m_taskStatusLabel->clear();
    if (!success) {
        appendLog(
                tr("[Error] Test-data preparation failed (see the console "
                   "log)."));
        m_pendingPi4Example = -1;
        return;
    }
    if (kind == Dataset::Pi4Examples) {
        // Cold chain settled: the requested example video is now cached.
        const int example = m_pendingPi4Example;
        m_pendingPi4Example = -1;
        if (example >= 0) applyPi4Example(example);
        return;
    }
    loadTestDataScene(kind);
}

void MultiViewReconDialog::appendLog(const QString& msg) {
    // Shared AICore log route (CVLog → the MAIN-WINDOW console + the
    // session log file): plugins must not host their own log widgets —
    // the same routing qDA3 / qLingbotMap use.
    aicore_inference_log::log(msg);
    if (msg.startsWith(QStringLiteral("[Error]"))) {
        m_lastTaskError = msg;
        m_taskStatusLabel->setText(msg);
    }
}

void MultiViewReconDialog::setProgress(int current, int total) {
    const int percent = total > 0 ? current * 100 / total : 0;
    if (total > 0 && m_progress->minimum() == 0 && m_progress->maximum() == 0) {
        // Leave the start-up busy indicator once the worker reports real
        // stage progress, so the bar tracks the run instead of pulsing.
        m_progress->setRange(0, 100);
    }
    m_progress->setValue(std::min(100, std::max(0, percent)));
    // Reconstruction-driven preview sync (qLingbotMap replay semantics:
    // the run owns the transport while it processes the view set — frame
    // i of the run shows shared-input view i, pausing manual playback).
    // The worker emits (0..N+2) where 1..N are the per-view decode steps;
    // clamp the shown frame to the actual list range. Weighted progress
    // (LoopMap passes / post-processing) is not a view index: skip the
    // preview sync once the step count moves past the view-list layout.
    if (m_reconstructionOwnsPreview && total > 0 && current > 0 &&
        current <= m_imageList->count() + 2) {
        onPreviewPause();
        showFrame(std::min(current - 1, m_imageList->count() - 1));
    }
}

void MultiViewReconDialog::setTaskStage(const QString& stage, int percent) {
    m_taskStatusLabel->setText(stage);
    if (percent >= 0) m_progress->setValue(percent);
}

void MultiViewReconDialog::setRunning(bool running) {
    m_taskRunning = running;
    m_runBtn->setEnabled(!running);
    m_cancelBtn->setEnabled(running);
    m_testDataBtn->setEnabled(!running && !m_testDataBusy);
    // Run takes over the IMAGE-LIST preview only (the transport buttons
    // follow the run state). The pi4 video preview is an independent input
    // monitor with its own decode clock — the worker decodes its own frames,
    // so the preview keeps playing/seeking through a run; pausing it here
    // froze the first frame black with no resume path. The monocular MoGe
    // pages run the list's selected image: never let the run takeover move
    // that selection.
    const bool monocular = isMonocularPage();
    m_reconstructionOwnsPreview = running && !monocular;
    m_previewPlayBtn->setEnabled(!running);
    m_previewPauseBtn->setEnabled(true);
    m_previewPrevBtn->setEnabled(!running);
    m_previewResetBtn->setEnabled(true);
    if (running) {
        onPreviewPause();
        if (!monocular) {
            showFrame(0);  // deterministic start: the run walks views in order
        }
        // Busy indicator until the worker reports its first stage step: the
        // single forward is one blocking GPU call with no per-frame progress,
        // so a pulsing bar reads as "working" instead of a frozen percentage
        // that invites killing the app. The first progress event switches the
        // bar to determinate (setProgress) and completion settles at 100%
        // (setTaskFinished) instead of resetting to 0%.
        m_progress->setFormat(QStringLiteral("%p%"));
        m_progress->setRange(0, 0);
        m_taskStatusLabel->setText(tr("Loading GGUF model..."));
    }
    // Leaving the running state keeps the settled progress state so a
    // completed run stays visible at 100% (setTaskFinished sets the value).
}

void MultiViewReconDialog::setTaskFinished(bool success) {
    m_progress->setFormat(QStringLiteral("%p%"));
    m_progress->setRange(0, 100);
    m_progress->setValue(success ? 100 : 0);
    if (success) m_taskStatusLabel->setText(tr("Done"));
    if (m_rpcTransientConfig) {
        // The RPC run kept the user's QSettings untouched; restore the
        // persisted controls so the next manual Run uses them.
        m_rpcTransientConfig = false;
        restorePersistedUiAfterRpc();
    }
}

void MultiViewReconDialog::applyDbTreeSelection(const QStringList& imageNames) {
    for (const QString& name : imageNames) {
        const QString entry = QStringLiteral("db://") + name;
        if (m_imageList->count() >= viewCap()) break;
        if (!m_imageList->findItems(entry, Qt::MatchExactly).isEmpty()) {
            continue;
        }
        m_imageList->addItem(entry);
    }
    updatePreview();
}

void MultiViewReconDialog::rpcRunLoopMap(const QVariant& config) {
    QVariantMap map;
    if (qtCompatVariantIsMap(config)) {
        map = config.toMap();
    } else if (qtCompatVariantIsString(config)) {
        const QJsonDocument doc =
                QJsonDocument::fromJson(config.toString().toUtf8());
        if (!doc.isObject()) {
            CVLog::Warning(QStringLiteral(
                    "[MultiViewRecon][RPC] rpcRunLoopMap: config string is not "
                    "a JSON object"));
            return;
        }
        map = doc.object().toVariantMap();
    }
    if (m_taskRunning || m_downloadInProgress || m_testDataBusy) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][RPC] rpcRunLoopMap: dialog is busy"));
        return;
    }
    const QString variant =
            map.value(QStringLiteral("variant"), QStringLiteral("loopmap"))
                    .toString();
    MultiViewReconPanel* panel = panelForVariant(variant);
    if (panel == nullptr) {
        CVLog::Warning(
                QStringLiteral("[MultiViewRecon][RPC] rpcRunLoopMap: no page "
                               "for variant '%1'")
                        .arg(variant));
        return;
    }
    int row = -1;
    for (int i = 0; i < m_modelList->count(); ++i) {
        if (m_modelList->item(i)->text() == panel->variant) {
            row = i;
            break;
        }
    }
    if (row < 0) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][RPC] rpcRunLoopMap: variant page not "
                "listed"));
        return;
    }
    m_modelList->setCurrentRow(row);

    const QString model =
            map.value(QStringLiteral("model")).toString().trimmed();
    if (!model.isEmpty()) {
        const int catalogIndex = panel->modelCombo->findData(model);
        if (catalogIndex >= 0) {
            panel->modelCombo->setCurrentIndex(catalogIndex);
        } else {
            panel->customModelPath->setText(model);
            panel->modelCombo->setCurrentIndex(panel->modelCombo->count() - 1);
        }
    }
    if (map.contains(QStringLiteral("device"))) {
        ecvAICoreUi::restoreDeviceCombo(
                m_deviceCombo, map.value(QStringLiteral("device")).toString());
    }
    if (map.contains(QStringLiteral("threads"))) {
        m_threads->setValue(map.value(QStringLiteral("threads")).toInt());
    }
    if (map.contains(QStringLiteral("anchorToReferenceFrame"))) {
        m_referenceFrameCheck->setChecked(
                map.value(QStringLiteral("anchorToReferenceFrame")).toBool());
    }
    if (map.contains(QStringLiteral("images"))) {
        m_imageList->clear();
        const QVariant imagesValue = map.value(QStringLiteral("images"));
        if (qtCompatVariantIsList(imagesValue)) {
            for (const QVariant& item : imagesValue.toList()) {
                const QString image = item.toString().trimmed();
                if (!image.isEmpty()) m_imageList->addItem(image);
            }
        } else {
            const QString image = imagesValue.toString().trimmed();
            if (!image.isEmpty()) m_imageList->addItem(image);
        }
        updatePreview();
    }
    if (map.contains(QStringLiteral("addPointCloud"))) {
        panel->addPointCloudCheck->setChecked(
                map.value(QStringLiteral("addPointCloud")).toBool());
    }
    if (map.contains(QStringLiteral("addDepth"))) {
        panel->addDepthCheck->setChecked(
                map.value(QStringLiteral("addDepth")).toBool());
    }
    if (map.contains(QStringLiteral("addPerView"))) {
        panel->addPerViewCheck->setChecked(
                map.value(QStringLiteral("addPerView")).toBool());
    }
    if (map.contains(QStringLiteral("responsive"))) {
        panel->responsiveCheck->setChecked(
                map.value(QStringLiteral("responsive")).toBool());
    }
    if (panel->loopModeCombo != nullptr) {
        const QString mode = map.value(QStringLiteral("mode"))
                                     .toString()
                                     .trimmed()
                                     .toLower();
        const bool slam = map.contains(QStringLiteral("slam"))
                                  ? map.value(QStringLiteral("slam")).toBool()
                                  : (mode == QStringLiteral("slam") ||
                                     mode.contains(QStringLiteral("keyframe")));
        panel->loopModeCombo->setCurrentIndex(slam ? 1 : 0);
    }
    auto setSpin = [&map](QSpinBox* spin, const char* key) {
        if (spin != nullptr && map.contains(QLatin1String(key))) {
            spin->setValue(map.value(QLatin1String(key)).toInt());
        }
    };
    auto setDouble = [&map](QDoubleSpinBox* spin, const char* key) {
        if (spin != nullptr && map.contains(QLatin1String(key))) {
            spin->setValue(map.value(QLatin1String(key)).toDouble());
        }
    };
    auto setCombo = [&map](QComboBox* combo, const char* key) {
        if (combo != nullptr && map.contains(QLatin1String(key))) {
            const int index =
                    combo->findData(map.value(QLatin1String(key)).toString());
            if (index >= 0) combo->setCurrentIndex(index);
        }
    };
    setSpin(panel->loopMaxStepsSpin, "maxSteps");
    setDouble(panel->loopCutoffSpin, "cutoff");
    setSpin(panel->loopPatienceSpin, "patience");
    if (panel->loopDecodeAllCheck != nullptr) {
        const bool decodeAll =
                map.value(QStringLiteral("decodeAll"),
                          MultiViewReconLoopState::kDefaultLoopDecodeAll)
                        .toBool();
        panel->loopDecodeAllCheck->setChecked(decodeAll);
        if (panel->loopDecodeStepsEdit != nullptr && !decodeAll &&
            map.contains(QStringLiteral("decodeSteps"))) {
            const QVariant steps = map.value(QStringLiteral("decodeSteps"));
            QString text;
            if (qtCompatVariantIsList(steps)) {
                QStringList parts;
                for (const QVariant& value : steps.toList()) {
                    parts << QString::number(value.toInt());
                }
                text = parts.join(QLatin1Char(','));
            } else {
                text = steps.toString();
            }
            panel->loopDecodeStepsEdit->setText(text);
        }
    }
    if (panel->loopF32AccuracyCheck != nullptr &&
        map.contains(QStringLiteral("f32Accuracy"))) {
        panel->loopF32AccuracyCheck->setChecked(
                map.value(QStringLiteral("f32Accuracy")).toBool());
    }
    setCombo(panel->loopAccelerateCombo, "accelerate");
    setCombo(panel->loopAccelerateBackendCombo, "accelerateBackend");
    setCombo(panel->loopMemoryModeCombo, "memoryPreset");
    if (panel->loopQuantizeCombo != nullptr &&
        map.contains(QStringLiteral("quantizeWeights"))) {
        const int index = panel->loopQuantizeCombo->findData(
                map.value(QStringLiteral("quantizeWeights")).toInt());
        if (index >= 0) panel->loopQuantizeCombo->setCurrentIndex(index);
    }
    setSpin(panel->loopChunkTokensSpin, "chunkTokens");
    setSpin(panel->loopNumGpusSpin, "numGpus");
    if (panel->loopAutoSaveCheck != nullptr &&
        (map.contains(QStringLiteral("autoSave")) ||
         map.contains(QStringLiteral("autoSaveDir")))) {
        const bool enabled =
                map.contains(QStringLiteral("autoSave"))
                        ? map.value(QStringLiteral("autoSave")).toBool()
                        : panel->loopAutoSaveCheck->isChecked();
        const QString dir =
                map.contains(QStringLiteral("autoSaveDir"))
                        ? map.value(QStringLiteral("autoSaveDir"))
                                  .toString()
                                  .trimmed()
                        : (panel->loopAutoSaveDirEdit != nullptr
                                   ? panel->loopAutoSaveDirEdit->text()
                                             .trimmed()
                                   : QString());
        setLoopAutoSaveConfig(enabled, dir);
    }
    if (panel->loopRetainedOutputsCombo != nullptr &&
        map.contains(QStringLiteral("retainedOutputs"))) {
        const int index = panel->loopRetainedOutputsCombo->findData(
                map.value(QStringLiteral("retainedOutputs")).toInt());
        if (index >= 0) panel->loopRetainedOutputsCombo->setCurrentIndex(index);
    }
    if (panel->loopVideoPathEdit != nullptr &&
        (map.contains(QStringLiteral("video")) ||
         map.contains(QStringLiteral("images")))) {
        panel->loopVideoPathEdit->setText(
                map.value(QStringLiteral("video")).toString().trimmed());
    }
    setDouble(panel->loopVideoFpsSpin, "videoFps");
    setDouble(panel->loopSlamFpsSpin, "slamFps");
    setSpin(panel->loopSlamMaxKeyframesSpin, "maxKeyframes");
    setSpin(panel->loopSlamTokenBudgetSpin, "tokenBudget");
    setDouble(panel->loopSlamKeyframeHzSpin, "keyframeHz");
    setDouble(panel->loopSlamMinKeyframeHzSpin, "minKeyframeHz");

    CVLog::Print(
            QStringLiteral("[MultiViewRecon][RPC] rpcRunLoopMap: variant=%1 "
                           "images=%2 video=%3 mode=%4 decodeAll=%5 "
                           "maxSteps=%6")
                    .arg(panel->variant)
                    .arg(m_imageList->count())
                    .arg(panel->loopVideoPathEdit
                                 ? panel->loopVideoPathEdit->text()
                                 : QString())
                    .arg(panel->loopModeCombo
                                 ? panel->loopModeCombo->currentText()
                                 : QString())
                    .arg(panel->loopDecodeAllCheck &&
                         panel->loopDecodeAllCheck->isChecked())
                    .arg(panel->loopMaxStepsSpin
                                 ? panel->loopMaxStepsSpin->value()
                                 : 0));
    if (m_runBtn == nullptr || !m_runBtn->isEnabled()) {
        CVLog::Warning(QStringLiteral(
                "[MultiViewRecon][RPC] rpcRunLoopMap: Run button is "
                "disabled"));
        return;
    }
    // Automation config is transient: saveSettings() must not overwrite the
    // user's persisted preferences with these widget values.
    m_rpcTransientConfig = true;
    m_runBtn->click();
    if (!m_taskRunning) {
        // Run was rejected before the worker started; drop the transient
        // config and restore the persisted values right away.
        m_rpcTransientConfig = false;
        restorePersistedUiAfterRpc();
    }
}

void MultiViewReconDialog::rpcReportState() {
    QJsonObject state;
    state.insert(QStringLiteral("running"), m_taskRunning);
    state.insert(QStringLiteral("downloadInProgress"), m_downloadInProgress);
    state.insert(QStringLiteral("testDataBusy"), m_testDataBusy);
    state.insert(QStringLiteral("lastError"), m_lastTaskError);
    state.insert(QStringLiteral("progress"), m_progress->value());
    state.insert(QStringLiteral("progressMin"), m_progress->minimum());
    state.insert(QStringLiteral("progressMax"), m_progress->maximum());
    state.insert(QStringLiteral("imageCount"), m_imageList->count());
    state.insert(QStringLiteral("status"), m_taskStatusLabel->text());
    MultiViewReconPanel* panel = currentPanel();
    if (panel != nullptr) {
        state.insert(QStringLiteral("variant"), panel->variant);
        if (panel->modelCombo != nullptr) {
            state.insert(QStringLiteral("model"),
                         panel->modelCombo->currentData().toString());
            state.insert(QStringLiteral("customModel"),
                         panel->customModelPath->text());
        }
        if (panel->loopModeCombo != nullptr) {
            state.insert(QStringLiteral("mode"),
                         panel->loopModeCombo->currentText());
        }
        if (panel->loopDecodeAllCheck != nullptr) {
            state.insert(QStringLiteral("decodeAll"),
                         panel->loopDecodeAllCheck->isChecked());
        }
        if (panel->loopVideoPathEdit != nullptr) {
            state.insert(QStringLiteral("video"),
                         panel->loopVideoPathEdit->text());
        }
        if (panel->loopMaxStepsSpin != nullptr) {
            state.insert(QStringLiteral("maxSteps"),
                         panel->loopMaxStepsSpin->value());
        }
        if (panel->loopCutoffSpin != nullptr) {
            state.insert(QStringLiteral("cutoff"),
                         panel->loopCutoffSpin->value());
        }
        if (panel->loopSlamFpsSpin != nullptr) {
            state.insert(QStringLiteral("slamFps"),
                         panel->loopSlamFpsSpin->value());
        }
        if (panel->loopNumGpusSpin != nullptr) {
            state.insert(QStringLiteral("numGpus"),
                         panel->loopNumGpusSpin->value());
        }
        if (panel->loopAutoSaveCheck != nullptr) {
            state.insert(QStringLiteral("autoSave"),
                         panel->loopAutoSaveCheck->isChecked());
        }
        if (panel->loopAutoSaveDirEdit != nullptr) {
            state.insert(QStringLiteral("autoSaveDir"),
                         panel->loopAutoSaveDirEdit->text().trimmed());
        }
    }
    CVLog::Print(QStringLiteral("[MultiViewRecon][RPC] state: %1")
                         .arg(QString::fromUtf8(QJsonDocument(state).toJson(
                                 QJsonDocument::Compact))));
}

void MultiViewReconDialog::loadSettings() {
    QSettings settings;
    settings.beginGroup(QStringLiteral("qMultiViewRecon"));
    ecvAICoreUi::restoreDeviceCombo(
            m_deviceCombo,
            settings.value(QStringLiteral("device"), QStringLiteral("auto"))
                    .toString());
    m_threads->setValue(settings.value(QStringLiteral("threads"), 0).toInt());
    m_referenceFrameCheck->setChecked(
            settings.value(QStringLiteral("anchorToReferenceFrame"), true)
                    .toBool());
    if (m_bundleAdjustCheck != nullptr && m_bundleAdjustCheck->isEnabled()) {
        m_bundleAdjustCheck->setChecked(
                settings.value(QStringLiteral("bundleAdjust"), false).toBool());
    }
    // The coordinate type is a habit; the file itself belongs to one image
    // set and is deliberately not restored.
    m_refCoordsCombo->setCurrentIndex(
            settings.value(QStringLiteral("refIsGps"), false).toBool() ? 1 : 0);
    const QByteArray splitterState =
            settings.value(QStringLiteral("splitterState")).toByteArray();
    if (!splitterState.isEmpty()) {
        m_bodySplitter->restoreState(splitterState);
        m_splitterRestored = true;
    }
    const QStringList variants = MultiViewReconHelpers::catalogVariants();
    const QString variant =
            settings.value(QStringLiteral("variant"), variants.value(0))
                    .toString();
    for (int i = 0; i < m_modelList->count(); ++i) {
        if (m_modelList->item(i)->text() == variant) {
            m_modelList->setCurrentRow(i);
            break;
        }
    }
    // pi4 page habits (the pi4 video itself belongs to one input, like the
    // reference-camera file, and is deliberately not restored; the LoopMap
    // video path is persisted with the other LoopMap settings).
    applyLoopMapSettings(settings);
    if (auto* pi4 = pi4Panel()) {
        pi4->inputTypeCombo->setCurrentIndex(
                settings.value(QStringLiteral("pi4/inputType"), 0).toInt());
        pi4->strideSpin->setValue(
                settings.value(QStringLiteral("pi4/stride"), 1).toInt());
        pi4->maxFramesSpin->setValue(
                settings.value(QStringLiteral("pi4/maxFrames"), 150).toInt());
        pi4->trackingCheck->setChecked(
                settings.value(QStringLiteral("pi4/tracking"), true).toBool());
        pi4->queryFrameSpin->setValue(
                settings.value(QStringLiteral("pi4/queryFrame"), 0).toInt());
    }
    settings.endGroup();
}

void MultiViewReconDialog::applyLoopMapSettings(QSettings& settings) {
    if (auto* loop = panelForVariant(QStringLiteral("loopmap"))) {
        // Version 3 restored the official AdaptiveStopping max_steps default
        // (32) after version 2 had down-migrated stored 32 values to 8.
        // Version 4 turns the official demo 'Decode all passes' default on
        // after earlier versions saved it off by default. Values saved by
        // version >= 4 are preserved.
        const int loopSettingsVersion =
                settings.value(QStringLiteral("loopmap/settingsVersion"), 1)
                        .toInt();
        constexpr int kDefaultMaxSteps =
                MultiViewReconLoopState::kDefaultLoopMaxSteps;
        int maxSteps = settings
                               .value(QStringLiteral("loopmap/maxSteps"),
                                      kDefaultMaxSteps)
                               .toInt();
        if (loopSettingsVersion < 3 && maxSteps == 8)
            maxSteps = kDefaultMaxSteps;
        loop->loopMaxStepsSpin->setValue(maxSteps);
        loop->loopCutoffSpin->setValue(
                settings
                        .value(QStringLiteral("loopmap/cutoff"),
                               MultiViewReconLoopState::kDefaultLoopCutoff)
                        .toDouble());
        loop->loopPatienceSpin->setValue(
                settings
                        .value(QStringLiteral("loopmap/patience"),
                               MultiViewReconLoopState::kDefaultLoopPatience)
                        .toInt());
        loop->loopDecodeStepsEdit->setText(
                settings.value(QStringLiteral("loopmap/decodeSteps"), QString())
                        .toString());
        loop->loopF32AccuracyCheck->setChecked(
                settings.value(QStringLiteral("loopmap/f32Accuracy"), true)
                        .toBool());
        const QString accel =
                settings.value(QStringLiteral("loopmap/accelerate"),
                               QStringLiteral("auto"))
                        .toString();
        const int accelIdx = loop->loopAccelerateCombo->findData(accel);
        loop->loopAccelerateCombo->setCurrentIndex(accelIdx >= 0 ? accelIdx
                                                                 : 0);
        const QString accelBackend =
                settings.value(QStringLiteral("loopmap/accelerateBackend"),
                               QStringLiteral("auto"))
                        .toString();
        const int accelBackendIdx =
                loop->loopAccelerateBackendCombo->findData(accelBackend);
        loop->loopAccelerateBackendCombo->setCurrentIndex(
                accelBackendIdx >= 0 ? accelBackendIdx : 0);
        QString memoryPreset;
        if (settings.contains(QStringLiteral("loopmap/memoryPreset"))) {
            memoryPreset =
                    settings.value(QStringLiteral("loopmap/memoryPreset"))
                            .toString();
        } else if (settings.contains(QStringLiteral("loopmap/memoryMode"))) {
            // Migrate the pre-unified-schedule int key (0/1/2).
            const int legacy =
                    settings.value(QStringLiteral("loopmap/memoryMode"))
                            .toInt();
            memoryPreset = legacy == 2   ? QStringLiteral("offload")
                           : legacy == 1 ? QStringLiteral("on")
                                         : QStringLiteral("off");
        } else {
            memoryPreset = QStringLiteral("auto");
        }
        const int modeIdx = loop->loopMemoryModeCombo->findData(memoryPreset);
        loop->loopMemoryModeCombo->setCurrentIndex(modeIdx >= 0 ? modeIdx : 0);
        const int quantIdx = loop->loopQuantizeCombo->findData(
                settings.value(QStringLiteral("loopmap/quantizeWeights"), -1)
                        .toInt());
        loop->loopQuantizeCombo->setCurrentIndex(quantIdx >= 0 ? quantIdx : 0);
        loop->loopChunkTokensSpin->setValue(
                settings.value(QStringLiteral("loopmap/chunkTokens"), 0)
                        .toInt());
        loop->loopNumGpusSpin->setValue(
                settings.value(QStringLiteral("loopmap/numGpus"), 1).toInt());
        setLoopAutoSaveConfig(
                settings.value(QStringLiteral("loopmap/autoSave"), false)
                        .toBool(),
                settings.value(QStringLiteral("loopmap/autoSaveDir"), QString())
                        .toString());
        m_rpcTransientAutoSave = false;
        const int retained = loop->loopRetainedOutputsCombo->findData(
                settings.value(QStringLiteral("loopmap/retainedOutputs"), -1)
                        .toInt());
        loop->loopRetainedOutputsCombo->setCurrentIndex(retained >= 0 ? retained
                                                                      : 0);
        const bool chunked =
                loop->loopMemoryModeCombo->currentData().toString() !=
                QStringLiteral("off");
        loop->loopChunkTokensSpin->setEnabled(chunked);
        loop->loopRetainedOutputsCombo->setEnabled(chunked);
        bool decodeAll =
                settings
                        .value(QStringLiteral("loopmap/decodeAll"),
                               MultiViewReconLoopState::kDefaultLoopDecodeAll)
                        .toBool();
        if (loopSettingsVersion < 4)
            decodeAll = MultiViewReconLoopState::kDefaultLoopDecodeAll;
        loop->loopDecodeAllCheck->setChecked(decodeAll);
        loop->loopDecodeStepsEdit->setEnabled(!decodeAll);
        loop->loopModeCombo->setCurrentIndex(
                settings.value(QStringLiteral("loopmap/mode"), 0).toInt() == 1
                        ? 1
                        : 0);
        loop->loopVideoPathEdit->setText(
                settings.value(QStringLiteral("loopmap/video"), QString())
                        .toString());
        loop->loopVideoFpsSpin->setValue(
                settings.value(QStringLiteral("loopmap/videoFps"), 1.0)
                        .toDouble());
        loop->loopSlamFpsSpin->setValue(
                settings.value(QStringLiteral("loopmap/slamFps"), 20.0)
                        .toDouble());
        loop->loopSlamMaxKeyframesSpin->setValue(
                settings.value(QStringLiteral("loopmap/slamMaxKeyframes"), 200)
                        .toInt());
        loop->loopSlamTokenBudgetSpin->setValue(
                settings.value(QStringLiteral("loopmap/slamTokenBudget"),
                               1147968)
                        .toInt());
        loop->loopSlamKeyframeHzSpin->setValue(
                settings.value(QStringLiteral("loopmap/slamKeyframeHz"), 0.0)
                        .toDouble());
        loop->loopSlamMinKeyframeHzSpin->setValue(
                settings.value(QStringLiteral("loopmap/slamMinKeyframeHz"), 0.0)
                        .toDouble());
        if (loop->loopSlamGroup != nullptr) {
            loop->loopSlamGroup->setVisible(
                    loop->loopModeCombo->currentIndex() == 1);
        }
        if (loop->loopVideoFpsSpin != nullptr) {
            loop->loopVideoFpsSpin->setEnabled(
                    loop->loopModeCombo->currentIndex() == 0);
        }
    }
}

void MultiViewReconDialog::restorePersistedUiAfterRpc() {
    const MultiViewReconPanel* active = currentPanel();
    const QString activeVariant = active ? active->variant : QString();
    loadSettings();
    if (activeVariant.isEmpty()) return;
    for (int i = 0; i < m_modelList->count(); ++i) {
        if (m_modelList->item(i)->text() == activeVariant) {
            m_modelList->setCurrentRow(i);
            break;
        }
    }
}

void MultiViewReconDialog::saveSettings() const {
    // RPC automation applies transient panel values for one run; do not
    // persist them over the user's saved preferences.
    if (m_rpcTransientConfig) return;
    QSettings settings;
    settings.beginGroup(QStringLiteral("qMultiViewRecon"));
    settings.setValue(QStringLiteral("device"),
                      ecvAICoreUi::currentDeviceId(m_deviceCombo));
    settings.setValue(QStringLiteral("threads"), m_threads->value());
    settings.setValue(QStringLiteral("anchorToReferenceFrame"),
                      m_referenceFrameCheck->isChecked());
    if (m_bundleAdjustCheck != nullptr) {
        settings.setValue(QStringLiteral("bundleAdjust"),
                          m_bundleAdjustCheck->isChecked());
    }
    settings.setValue(QStringLiteral("refIsGps"),
                      m_refCoordsCombo->currentIndex() == 1);
    settings.setValue(QStringLiteral("splitterState"),
                      m_bodySplitter->saveState());
    if (m_modelList->currentItem() != nullptr) {
        settings.setValue(QStringLiteral("variant"),
                          m_modelList->currentItem()->text());
    }
    if (auto* loop = panelForVariant(QStringLiteral("loopmap"))) {
        settings.setValue(QStringLiteral("loopmap/settingsVersion"), 4);
        settings.setValue(QStringLiteral("loopmap/maxSteps"),
                          loop->loopMaxStepsSpin->value());
        settings.setValue(QStringLiteral("loopmap/cutoff"),
                          loop->loopCutoffSpin->value());
        settings.setValue(QStringLiteral("loopmap/patience"),
                          loop->loopPatienceSpin->value());
        settings.setValue(QStringLiteral("loopmap/decodeSteps"),
                          loop->loopDecodeStepsEdit->text());
        settings.setValue(QStringLiteral("loopmap/f32Accuracy"),
                          loop->loopF32AccuracyCheck->isChecked());
        settings.setValue(QStringLiteral("loopmap/accelerate"),
                          loop->loopAccelerateCombo->currentData().toString());
        settings.setValue(
                QStringLiteral("loopmap/accelerateBackend"),
                loop->loopAccelerateBackendCombo->currentData().toString());
        settings.setValue(QStringLiteral("loopmap/memoryPreset"),
                          loop->loopMemoryModeCombo->currentData().toString());
        settings.setValue(QStringLiteral("loopmap/quantizeWeights"),
                          loop->loopQuantizeCombo->currentData().toInt());
        settings.setValue(QStringLiteral("loopmap/chunkTokens"),
                          loop->loopChunkTokensSpin->value());
        settings.setValue(QStringLiteral("loopmap/numGpus"),
                          loop->loopNumGpusSpin->value());
        if (!m_rpcTransientAutoSave) {
            if (loop->loopAutoSaveCheck != nullptr) {
                settings.setValue(QStringLiteral("loopmap/autoSave"),
                                  loop->loopAutoSaveCheck->isChecked());
            }
            if (loop->loopAutoSaveDirEdit != nullptr) {
                settings.setValue(QStringLiteral("loopmap/autoSaveDir"),
                                  loop->loopAutoSaveDirEdit->text().trimmed());
            }
        }
        settings.setValue(
                QStringLiteral("loopmap/retainedOutputs"),
                loop->loopRetainedOutputsCombo->currentData().toInt());
        settings.setValue(QStringLiteral("loopmap/decodeAll"),
                          loop->loopDecodeAllCheck->isChecked());
        settings.setValue(QStringLiteral("loopmap/mode"),
                          loop->loopModeCombo->currentIndex());
        settings.setValue(QStringLiteral("loopmap/video"),
                          loop->loopVideoPathEdit->text().trimmed());
        settings.setValue(QStringLiteral("loopmap/videoFps"),
                          loop->loopVideoFpsSpin->value());
        settings.setValue(QStringLiteral("loopmap/slamFps"),
                          loop->loopSlamFpsSpin->value());
        settings.setValue(QStringLiteral("loopmap/slamMaxKeyframes"),
                          loop->loopSlamMaxKeyframesSpin->value());
        settings.setValue(QStringLiteral("loopmap/slamTokenBudget"),
                          loop->loopSlamTokenBudgetSpin->value());
        settings.setValue(QStringLiteral("loopmap/slamKeyframeHz"),
                          loop->loopSlamKeyframeHzSpin->value());
        settings.setValue(QStringLiteral("loopmap/slamMinKeyframeHz"),
                          loop->loopSlamMinKeyframeHzSpin->value());
    }
    if (auto* pi4 = pi4Panel()) {
        settings.setValue(QStringLiteral("pi4/inputType"),
                          pi4->inputTypeCombo->currentIndex());
        settings.setValue(QStringLiteral("pi4/stride"),
                          pi4->strideSpin->value());
        settings.setValue(QStringLiteral("pi4/maxFrames"),
                          pi4->maxFramesSpin->value());
        settings.setValue(QStringLiteral("pi4/tracking"),
                          pi4->trackingCheck->isChecked());
        settings.setValue(QStringLiteral("pi4/queryFrame"),
                          pi4->queryFrameSpin->value());
    }
    settings.endGroup();
}

void MultiViewReconDialog::showEvent(QShowEvent* event) {
    QDialog::showEvent(event);
    if (!m_splitterSized) {
        m_splitterSized = true;
        if (!m_splitterRestored && m_modelList != nullptr) {
            // Content-driven default: the widest variant label + padding.
            int width = m_modelList->sizeHintForColumn(0) + 48;
            width = std::min(width, this->width() / 3);
            m_bodySplitter->setSizes({width, this->width() - width});
        }
    }
}

void MultiViewReconDialog::closeEvent(QCloseEvent* event) {
    if (m_taskRunning) {
        const auto answer = QMessageBox::question(
                this, tr("Task running"),
                tr("A reconstruction task is running. Close anyway?"),
                QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (answer != QMessageBox::Yes) {
            event->ignore();
            return;
        }
        emit cancelRequested();
    }
    saveSettings();
    QDialog::closeEvent(event);
}

void MultiViewReconDialog::keyPressEvent(QKeyEvent* event) {
    if (event->key() == Qt::Key_Escape && m_taskRunning) {
        // Esc intercept: confirm before closing when a task is running
        // (same contract as the qYOLO dialog).
        event->accept();
        return;
    }
    QDialog::keyPressEvent(event);
}
