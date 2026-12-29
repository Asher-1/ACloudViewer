// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// qMultiViewRecon dialog — the qYOLO layout contract applied to the
// multi-view reconstruction model families:
//   - global Device / Threads row rendered once above the model list;
//   - left-hand model list driving a QStackedWidget (ONE page per published
//     model VARIANT, first page = vggt-omega-512, the accuracy pick);
//   - all pages share the common components: the multi-view image input
//     block, the Run/Cancel row, the Use-test-data controls, the progress
//     bar and the log.

#pragma once

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QProgressBar>
#include <QPushButton>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTimer>
#include <QToolButton>
#include <QVariant>
#include <QVector>
#include <vector>

#include "MultiViewReconModelCatalog.h"
#include "MultiViewReconWorker.h"
#include "ecvClickableImageLabel.h"
#include "ecvModelDownloader.h"
#include "ecvTestDataRepository.h"

class ecvMainAppInterface;
class QSettings;
class QShowEvent;
class QSplitter;
class VideoPlaybackWidget;

/** One model-variant panel: its own model combo (the variant's four
 *  quantizations), custom-path row, preprocessing params and output
 *  toggles. Everything input-related lives in the shared block below the
 *  stack. */
struct MultiViewReconPanel {
    QString variant;  // catalog variant key ("" prefix of the GGUF names)

    QWidget* page = nullptr;
    QComboBox* modelCombo = nullptr;
    bool explicitModelChoice = false;
    QLineEdit* customModelPath = nullptr;
    QWidget* customModelRow = nullptr;
    QSpinBox* imageSizeSpin = nullptr;  // 0 = checkpoint default
    QComboBox* resizeModeCombo = nullptr;
    // MoGe-2/MoGe-3 page only (nullptr otherwise): head-output resize to the
    // original input image dimensions (upstream --out-size H W).
    QCheckBox* outSizeOriginalCheck = nullptr;
    QCheckBox* addPointCloudCheck = nullptr;
    QCheckBox* addDepthCheck = nullptr;
    QCheckBox* addPerViewCheck = nullptr;
    QCheckBox* responsiveCheck = nullptr;
    QDoubleSpinBox* minConfSpin = nullptr;
    // LoopMap page only (nullptr otherwise): adaptive refinement-loop
    // controls (upstream loopmap.models.adaptive_stopping).
    QSpinBox* loopMaxStepsSpin = nullptr;
    QDoubleSpinBox* loopCutoffSpin = nullptr;
    QSpinBox* loopPatienceSpin = nullptr;
    QLineEdit* loopDecodeStepsEdit = nullptr;
    QCheckBox* loopF32AccuracyCheck = nullptr;
    QComboBox* loopAccelerateCombo = nullptr;
    QComboBox* loopAccelerateBackendCombo = nullptr;
    QComboBox* loopMemoryModeCombo = nullptr;
    QComboBox* loopQuantizeCombo = nullptr;
    QSpinBox* loopChunkTokensSpin = nullptr;
    QComboBox* loopRetainedOutputsCombo = nullptr;
    QSpinBox* loopNumGpusSpin = nullptr;
    QCheckBox* loopAutoSaveCheck = nullptr;
    QWidget* loopAutoSaveRow = nullptr;
    QLineEdit* loopAutoSaveDirEdit = nullptr;
    QPushButton* loopAutoSaveBrowseButton = nullptr;
    // LoopMap demo-aligned controls: Decode all passes, optional video input
    // with its sampling rate, and the keyframe-SLAM settings group.
    QCheckBox* loopDecodeAllCheck = nullptr;
    QComboBox* loopModeCombo = nullptr;  // 0 = Reconstruction, 1 = SLAM
    QLineEdit* loopVideoPathEdit = nullptr;
    QDoubleSpinBox* loopVideoFpsSpin = nullptr;
    QWidget* loopSlamGroup = nullptr;  // visible in SLAM mode
    QDoubleSpinBox* loopSlamFpsSpin = nullptr;
    QSpinBox* loopSlamMaxKeyframesSpin = nullptr;
    QSpinBox* loopSlamTokenBudgetSpin = nullptr;
    QDoubleSpinBox* loopSlamKeyframeHzSpin = nullptr;
    QDoubleSpinBox* loopSlamMinKeyframeHzSpin = nullptr;

    // pi4 page only (official Pi4 Space contract); nullptr otherwise.
    QComboBox* inputTypeCombo = nullptr;  // 0 = Video, 1 = Images
    QLineEdit* videoPath = nullptr;
    QWidget* videoRow = nullptr;
    QCheckBox* trackingCheck = nullptr;  // "Enable dense motion tracking"
    QSpinBox* strideSpin = nullptr;      // "Take every Nth source frame"
    QSpinBox* maxFramesSpin = nullptr;   // "Maximum sampled frames"
    QSpinBox* queryFrameSpin = nullptr;  // query frame (after sampling)
    QComboBox* exampleCombo = nullptr;   // official example catalog (7)
    // One-click Pi4 chrome switch (dock + render-window panels); enabled
    // once a scene studio exists. The render window keeps no persistent UI.
    QPushButton* pi4ChromeToggle = nullptr;
};

/** The official Pi4 Space example catalog (examples/catalog.json of
 *  yyfz233/Pi4 @ 37c42173): one row per RGB video with its published
 *  sampling stride preset. */
struct MultiViewReconPi4Example {
    const char* file;   // mp4 name inside the Pi4Examples dataset
    const char* title;  // official card title
    const char* meta;   // official card meta (frames / duration)
    int stride;         // official preset stride
    int coverFrame;     // official cover frame index
};
/// The 7 official examples in catalog order.
const QVector<MultiViewReconPi4Example>& multiViewReconPi4Examples();

class MultiViewReconDialog : public QDialog {
    Q_OBJECT

public:
    struct Settings {
        QString modelPath;
        // Catalog variant of the active page (e.g. "loopmap"); lets the
        // plugin tell a same-model re-run from a model switch.
        QString modelVariant;
        QStringList imagePaths;
        int threads = 0;
        QString device = QStringLiteral("auto");
        int imageSize = 0;
        QString resizeMode = QStringLiteral("balanced");
        bool outSizeOriginal =
                false;  // MoGe head output -> original image size
        bool addPointCloud = true;
        bool addDepthRasters = true;
        bool addPerViewClouds = false;
        bool responsiveStreaming = false;
        float minConf = 0.5f;
        // Use <scene>/scene_meta.json when the inputs sit in <scene>/images
        // (MultiViewReconSceneMeta::discover, resolved after DB staging).
        bool anchorToReferenceFrame = true;
        // Optional user reference cameras (COLMAP model_aligner text,
        // "<image_name> X Y Z" per line); wins over scene_meta.json.
        QString refImagesPath;
        bool refIsGps = false;  // X Y Z are WGS84 lat lon alt
        // pi4 page (official Pi4 Space contract).
        bool pi4Input = false;  // the pi4 page produced these settings
        int inputType = 0;      // 0 = Video, 1 = Images (shared list)
        QString videoPath;
        int stride = 1;         // take every Nth source frame (1..60)
        int maxFrames = 0;      // sampled-frame limit (0 = all)
        bool tracking = false;  // dense motion tracking head
        int queryFrame = 0;     // tracked query frame (after sampling)
        // LoopMap refinement loop (ignored by the other architectures).
        // Official AdaptiveStopping defaults: max_steps 32, cutoff 0.2,
        // patience 1 (loopmap/models/adaptive_stopping.py).
        int loopMaxSteps = MultiViewReconLoopState::kDefaultLoopMaxSteps;
        double loopCutoff = MultiViewReconLoopState::kDefaultLoopCutoff;
        int loopPatience = MultiViewReconLoopState::kDefaultLoopPatience;
        std::vector<int> loopDecodeSteps;
        bool loopF32Accuracy = true;
        QString loopAccelerate = QStringLiteral("auto");
        QString loopAccelerateBackend = QStringLiteral("auto");
        QString loopMemoryPreset = QStringLiteral("auto");
        int loopQuantizeWeights = -1;
        int loopChunkTokens = 0;       // 0 follows the resolved memory preset
        int loopRetainedOutputs = -1;  // -1 auto, 0 dense, 1 camera, 2 none
        int loopNumGpus = 1;           // sequence-parallel rank/device count
        bool loopAutoSave = false;     // auto-save the LoopMap run folder
        QString loopAutoSaveDir;
        // Official demo default: decode/retain every executed pass 1..K_stop
        // on every surface (GUI, worker, headless command and JSON-RPC);
        // adaptive stopping still bounds the loop by max_steps.
        bool loopDecodeAll = MultiViewReconLoopState::kDefaultLoopDecodeAll;
        bool loopSlam = false;
        QString loopVideoPath;
        double loopVideoFps = 1.0;       // Reconstruction video sampling (fps)
        double loopSlamFps = 20.0;       // image sequence rate (Hz)
        int loopSlamMaxKeyframes = 200;  // 0 = no limit
        long long loopSlamTokenBudget = 1147968;  // 0 = no limit
        double loopSlamKeyframeHz = 0.0;          // 0 = off
        double loopSlamMinKeyframeHz = 0.0;       // 0 = off
        // Optional bundle-adjustment post-processing of the finished scene
        // (shared toggle; default off, greyed out without the 3D
        // Reconstruction library).
        bool bundleAdjust = false;
    };

    explicit MultiViewReconDialog(QWidget* parent = nullptr);
    ~MultiViewReconDialog() override;

    void setAppInterface(ecvMainAppInterface* app);
    void appendLog(const QString& msg);
    void setProgress(int current, int total);
    void setTaskStage(const QString& stage, int percent = -1);
    void setRunning(bool running);
    /** Settles the task progress bar after a run: 100% and "Done" on
     *  success, 0% on failure (the error text set by appendLog stays). */
    void setTaskFinished(bool success);
    void refreshModelList();
    /** Appends DB image entity names to the shared input list. */
    void applyDbTreeSelection(const QStringList& imageNames);
    /** Syncs the pi4 page's chrome toggle with the scene studio state
     *  (never re-emits the request). */
    void setPi4ChromeVisible(bool visible);
    /** Wanted chrome state held by the toggle before the studio exists. */
    bool pi4ChromeWanted() const;
    /** RPC/test driving (agent integration): configures the LoopMap page
     *  through its real controls (model, image list or video, Decode all,
     *  SLAM keyframe settings) and clicks the REAL Run button. \p config is
     *  a QVariantMap or a JSON object string; pure driver, no behavior change
     *  for normal UI use. */
    Q_INVOKABLE void rpcRunLoopMap(const QVariant& config);
    /** RPC/test driving: writes a "[MultiViewRecon][RPC] state: {...}" line
     *  to the console log (CVLog) for automation polling. */
    Q_INVOKABLE void rpcReportState();
    /** Mirrors the LoopMap auto-save controls without emitting the user
     *  signal (used by the plugin when LoopStudio toggles the config). */
    void setLoopAutoSaveConfig(bool enabled, const QString& dir);
    /** RPC/automation auto-save change: reflect it in the UI for this
     *  session but never persist it over the user's QSettings. */
    void setLoopAutoSaveConfigTransient(bool enabled, const QString& dir);

    static QString modelCacheDir();

signals:
    void runRequested(const MultiViewReconDialog::Settings& settings);
    void cancelRequested();
    void refreshDbImagesRequested();
    void importDbImagesRequested();
    /** The LoopMap auto-save checkbox/folder changed interactively. */
    void loopAutoSaveChanged(bool enabled, const QString& dir);
    /** The pi4 page's chrome toggle was clicked (the plugin forwards it to
     *  the scene studio, the chrome-state owner). */
    void pi4ChromeVisibilityRequested(bool visible);
    void pi4SceneImportRequested();

private slots:
    void onModelComboChanged(int index);
    void onRun();
    void onCancel();
    void onAddImages();
    void onRemoveSelectedImages();
    void onClearImages();
    void onInputSelectionChanged();
    void onBrowseCustomModel();
    void onBrowseReferenceCameras();
    void onUseTestData();
    /** The shared test-data scene combo follows the active page: pi4
     *  samples the official example videos, every other family an ETH3D
     *  image scene (the last image scene is restored on leaving pi4). */
    void onModelPageChanged(int row);
    // pi4 page: video picker, input-type switch, tracking toggle and the
    // official example loader (catalog preset + cached video).
    void onBrowseVideo();
    void onBrowseLoopVideo();
    void onBrowseLoopAutoSaveDir();
    void onPi4InputTypeChanged(int index);
    void onPi4TrackingToggled(bool checked);
    void onLoadPi4Example();

    void onModelDownloadProgress(qint64 received, qint64 total);
    void onModelDownloadLog(const QString& msg);
    void onModelDownloadFinished(bool ok, const QString& destPath);
    void cancelDownload();

    // Shared multi-view preview transport (Play / Pause / Prev / Reset;
    // the reconstruction takes the preview over while it runs).
    void onPreviewPlay();
    void onPreviewPause();
    void onPreviewPrev();
    void onPreviewReset();
    void onPlayTick();

    void onTestDataLog(const QString& message);
    void onTestDataProgress(int percent, const QString& statusText);
    /** Settles the shared ensureDatasetReady chain (download→extract). */
    void onTestDataReady(bool success, ecvTestDataRepository::Dataset kind);

protected:
    void closeEvent(QCloseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void showEvent(QShowEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void setupUi();
    void loadSettings();
    /** Applies the persisted LoopMap controls (shared by loadSettings and
     *  the post-RPC restore). */
    void applyLoopMapSettings(QSettings& settings);
    /** Restore the persisted dialog settings after an RPC-driven run while
     *  keeping the RPC-selected model variant active for the session. */
    void restorePersistedUiAfterRpc();
    void saveSettings() const;
    void populatePanels();
    void populateModelCombo(MultiViewReconPanel& panel,
                            const QString& keepFilename = QString());
    /** Show/hide the custom-GGUF row of one panel (custom combo entry). */
    void applyModelRowVisibility(MultiViewReconPanel& panel);
    /** Enable/disable camera-pose-dependent controls (anchor, bundle
     *  adjustment, reference cameras) and confidence for the active
     *  page. */
    void syncArchitectureControls();
    /** Applies the selected checkpoint's official-parity defaults (resize
     *  mode and confidence filter semantics) to \p panel. */
    void applyModelDefaults(MultiViewReconPanel& panel);
    void updatePreview();
    /** Show the shared video playback widget (scrubbable seek slider +
     *  playback) when the active page is pi4 in Video mode with an existing
     *  file; otherwise show the image-list preview + transport. The widget
     *  is the single owner of video decode/seek (video_base). */
    void syncVideoPreview();
    /** Shows shared-input frame \p index (no-op when out of range); the
     *  single preview funnel used by the transport, the list selection and
     *  the reconstruction progress sync. */
    void showFrame(int index);
    /** True when the shared input list has at least one frame. */
    bool ensureModelAvailable();
    void startDownload(const MultiViewReconModelEntry& model);
    /** Resolve the shared input list into absolute file paths (entries may
     *  be db:// image names — resolved by the plugin through
     *  importDbImagesRequested handling). */
    QStringList resolveInputPaths() const;
    /** Fill the shared input list from a multi-view-recon test-data scene. */
    bool loadTestDataScene(ecvTestDataRepository::Dataset kind);
    /** Enters the shared test-data download/extract state and shows the
     *  busy progress UI immediately (pulsing bar, status text, Cancel). */
    void beginTestDataPreparation(ecvTestDataRepository::Dataset kind,
                                  const QString& logLine);
    /** pi4 example: apply the catalog preset (input Video, tracking on,
     *  query 0, stride, 150 frames) to the pi4 page and, when the official
     *  video is cached, fill its path + preview. Filling never runs the
     *  model: a cache miss chains the shared ensureDatasetReady(Pi4Examples)
     *  -> fill flow and the user starts inference explicitly with Run. */
    bool applyPi4Example(int index);
    /** Shows the pi4 page (model list row) so its fields are the ones the
     *  user sees being filled. */
    void showPi4Page();
    /** Candidate-list cap of the current page: 64 for the stacked-attention
     *  and monocular MoGe-2/MoGe-3 pages (the monocular pages keep the whole
     *  scene so any frame can be selected; Run infers the selected image),
     *  300 for pi4 (official Space image limit). */
    int viewCap() const;
    /** True when the active page is a single-image (monocular) MoGe model:
     *  Run feeds the list's selected image instead of the whole list. */
    bool isMonocularPage() const;

    MultiViewReconPanel* currentPanel() const;
    /** The pi4 page (the only panel carrying the Pi4 Space controls). */
    MultiViewReconPanel* pi4Panel() const;
    MultiViewReconPanel* panelForVariant(const QString& variant) const;
    MultiViewReconPanel* panelForFilename(const QString& filename) const;

    // Global runtime parameters rendered once above the model list.
    QComboBox* m_deviceCombo = nullptr;
    QSpinBox* m_threads = nullptr;

    // Left-hand model navigation (qYOLO layout): grouped list + stack.
    QListWidget* m_modelList = nullptr;
    QStackedWidget* m_modelStack = nullptr;
    QSplitter* m_bodySplitter = nullptr;
    bool m_splitterRestored = false;
    bool m_splitterSized = false;

    QVector<MultiViewReconPanel> m_panels;

    // Shared input block.
    QLabel* m_inputLabel = nullptr;
    QListWidget* m_imageList = nullptr;
    QCheckBox* m_referenceFrameCheck = nullptr;
    QCheckBox* m_bundleAdjustCheck = nullptr;
    QLineEdit* m_refImagesEdit = nullptr;
    QComboBox* m_refCoordsCombo = nullptr;  // 0 = X Y Z, 1 = GPS lat lon alt
    QPushButton* m_addImagesBtn = nullptr;
    QPushButton* m_removeImageBtn = nullptr;
    QPushButton* m_clearImagesBtn = nullptr;
    QPushButton* m_importDbBtn = nullptr;
    ecvClickableImageLabel* m_previewLabel = nullptr;
    // pi4 Video-mode preview: the shared video playback widget (background
    // decode + draggable seek slider + speed). Hidden outside pi4 Video.
    VideoPlaybackWidget* m_videoPreview = nullptr;
    QWidget* m_previewTransportBox = nullptr;
    // Preview transport row (qLingbotMap replay semantics: Play / Pause /
    // Prev / Reset plus a frame counter; the worker's progress events take
    // the preview over during a reconstruction run).
    QPushButton* m_previewPlayBtn = nullptr;
    QPushButton* m_previewPauseBtn = nullptr;
    QPushButton* m_previewPrevBtn = nullptr;
    QPushButton* m_previewResetBtn = nullptr;
    QLabel* m_frameLabel = nullptr;
    QTimer* m_playTimer = nullptr;
    int m_playbackIndex = 0;
    bool m_playbackActive = false;
    bool m_reconstructionOwnsPreview = false;

    // Shared run row + test data controls.
    QPushButton* m_runBtn = nullptr;
    QPushButton* m_cancelBtn = nullptr;
    QComboBox* m_testSceneCombo = nullptr;
    QPushButton* m_testDataBtn = nullptr;

    QLabel* m_downloadLabel = nullptr;
    QProgressBar* m_progress = nullptr;
    QLabel* m_taskStatusLabel = nullptr;
    ecvModelDownloader* m_downloader = nullptr;
    ecvMainAppInterface* m_app = nullptr;

    bool m_downloadInProgress = false;
    bool m_downloadCancelled = false;
    QString m_downloadFilename;
    bool m_taskRunning = false;
    // RPC automation (rpcRunLoopMap) applies transient panel values for one
    // run; they must never be persisted over the user's saved settings.
    bool m_rpcTransientConfig = false;
    // RPC auto-save injection (LoopStudio rpcSetAutoSave) is transient too,
    // but it only suppresses the two loopmap auto-save keys so unrelated
    // user edits still save normally.
    bool m_rpcTransientAutoSave = false;
    QString m_pendingAfterDownload;  // model path to run once downloaded
    QString m_lastTaskError;

    // Test-data request state (the repository is a process-wide singleton;
    // one download chain at a time, requests while busy are rejected with a
    // log line — same bounded behavior as the qYOLO sample flow).
    bool m_testDataBusy = false;
    ecvTestDataRepository::Dataset m_pendingScene =
            ecvTestDataRepository::Dataset::MultiViewReconCourtyard;
    // Pi4 example requested through the shared test-data row while the
    // dataset was not cached yet: fill once datasetReady settles (Run stays
    // a separate, explicit user action).
    int m_pendingPi4Example = -1;
    // The user's last image-scene row, restored when leaving the pi4 page
    // (whose page entry selects the official example-video row).
    int m_lastImageSceneIndex = 0;
};
