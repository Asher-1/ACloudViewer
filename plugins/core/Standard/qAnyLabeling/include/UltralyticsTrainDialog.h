// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QDialog>
#include <QHash>
#include <QJsonObject>
#include <QPointer>
#include <QStringList>
#include <QTimer>
#include <QVector>

class QCheckBox;
class QComboBox;
class QHBoxLayout;
class QLabel;
class QLineEdit;
class QProgressBar;
class QPushButton;
class QScrollArea;
class QSlider;
class QTabWidget;
class QTableWidget;
class QTemporaryDir;
class QTextEdit;
class QVBoxLayout;
class AnnotationWindow;
class TrainingWorker;

/** Upstream ExportFormatDialog (views/training/widgets/ultralytics_widgets/
 *  custom_dialogs.py): format picker with the export/stop action states.
 *  The C++ host has no ONNX auto-labeling consumer, so the upstream
 *  "apply" state is not offered; ONNX completion reports like any other
 *  format. */
class ExportFormatDialog : public QDialog {
    Q_OBJECT
public:
    ExportFormatDialog(QWidget* parent, bool supportsEnd2end);
    QString selectedFormat() const;
    /** Null when the model family does not support end2end. */
    QJsonValue selectedEnd2end() const;
    void setExporting(bool canStop);
    void resetExport();
    /** "export", "stop" or "exporting": the primary action state. */
    QString actionState() const { return m_actionState; }

signals:
    void exportRequested(const QString& format);
    void stopRequested();

protected:
    void reject() override;

private:
    void onPrimaryAction();

    QComboBox* m_format = nullptr;
    QCheckBox* m_end2end = nullptr;
    QPushButton* m_ok = nullptr;
    QPushButton* m_cancel = nullptr;
    bool m_supportsEnd2end = false;
    QString m_actionState = QStringLiteral("export");
};

/** Three-tab Ultralytics training platform ported from X-AnyLabeling-GGML
 *  anylabeling/views/training/ultralytics_dialog.py (GPL-3, see
 *  UPSTREAM-LICENSE). Data -> Config -> Train navigation through buttons
 *  (the tab bar is disabled upstream); training and export run in the
 *  vendored worker.py child processes owned by three TrainingWorker
 *  instances mirroring the upstream Environment/Training/Export managers.
 *  The dialog reads the annotation window's image list and output dir
 *  through friendship and never mutates the window. */
class UltralyticsTrainDialog : public QDialog {
    Q_OBJECT
public:
    explicit UltralyticsTrainDialog(AnnotationWindow* parent);
    ~UltralyticsTrainDialog() override;

    /** Application shutdown hook: asks to stop a running background task.
     *  False keeps the application open. */
    bool prepareForApplicationClose();

    /** One-click test fill: consumes the prepared official test-data
     *  session, selects Detect, builds a ready-to-train dataset and fills
     *  the Config options so Next -> Start Training works without manual
     *  input. Called by the window after TestDataTarget::Training. */
    void fillFromTestData();

protected:
    void closeEvent(QCloseEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    // Navigation and lifecycle
    void goToTab(int index);
    bool prepareToClose(QCloseEvent* event);
    void saveTrainingLogsToFile();
    bool loadLatestTrainingLog();

    // Data tab
    void initDataTab();
    void onTaskTypeSelected(const QString& task);
    void updateLabeledImagesHint();
    void refreshDatasetSummary();
    void clearCache();
    void loadImages();
    void proceedToConfig();
    void setPoseConfigVisible(bool visible);

    // Config tab
    void ensureConfigTabInitialized();
    void initConfigTab();
    void initBasicSettings(QVBoxLayout* layout);
    void initTrainSettings(QVBoxLayout* layout);
    void browseModelFile();
    void browseDataFile();
    void browsePoseConfigFile();
    void browseTrainingEnvironment();
    bool configureTrainingEnvironment(const QString& value);
    void setupCudaCheckboxes(const QJsonArray& gpus,
                             const QVector<int>& selectedIndices,
                             bool hasSelection);
    void onDeviceChanged(const QString& text);
    void applyEnvironmentResult();
    void detectEnvironment();
    QJsonObject getCurrentConfig() const;
    void loadConfigToUi(const QJsonObject& config);
    void loadDefaultConfig();
    void saveCurrentConfig();
    void importConfig();
    void startTraining();
    /** Sets *error when a custom dataset YAML names a dataset (path/train/
     *  val/test) that does not resolve: upstream 74f6da12 rejects it instead
     *  of building a dataset from the workspace snapshot. */
    bool usesExistingDataset(const QString& dataPath,
                             QString* error = nullptr) const;

    // Train tab
    void initTrainTab();
    void updateTrainingStatusDisplay();
    void updateTrainingProgress();
    void updateTrainingImages();
    void setImageSlotCount(int count);
    void updateImageLayout();
    void appendTrainingLog(const QString& text);
    void clearTrainingLogs();
    void copyTrainingLogs();
    void openTrainingDirectory();
    void stopTraining();
    QJsonObject getTrainingArgs(const QJsonObject& config, QString* error);
    void startTrainingFromTrainTab();
    void resetTrainTab();
    void onTrainingEvent(const QString& type, const QJsonObject& data);

    // Export
    void onExportButtonClicked();
    void startExport();
    void startSelectedExport(const QString& format);
    void stopExport();
    void resetExportButton();
    void onExportEvent(const QString& type, const QJsonObject& data);

    AnnotationWindow* m_window = nullptr;
    QStringList m_images;
    QString m_outputDir;
    QString m_workDirectory;
    QString m_dataDirectory;  // trainer root (datasets/weights/runs)
    // Session staging for the test-data train copy; keeps the shared
    // test-data cache byte-identical to the pinned archive.
    QTemporaryDir* m_testDataStaging = nullptr;

    QString m_selectedTask;
    QHash<QString, QPushButton*> m_taskButtons;
    QHash<QString, QWidget*> m_configWidgets;
    QStringList m_names;

    // Summary caches (upstream _classification_cache etc.)
    QVector<QStringList> m_classificationCache;
    QVector<QStringList> m_detectionCache;
    bool m_classificationCached = false;
    bool m_detectionCached = false;
    QHash<QString, int> m_validImageCountCache;
    QString m_summaryViewMode;
    bool m_configTabInitialized = false;

    // Environment probe state
    TrainingWorker* m_envWorker = nullptr;
    TrainingWorker* m_trainWorker = nullptr;
    TrainingWorker* m_exportWorker = nullptr;
    QJsonObject m_environmentResult;
    QString m_environmentError;
    bool m_environmentReady = false;
    QString m_trainingPythonSetting;
    bool m_externalEnvironment = false;
    QString m_pendingDevice;
    QVector<int> m_pendingGpuIndices;
    bool m_hasPendingDevice = false;

    // Training state
    QString m_trainingStatus = QStringLiteral("idle");
    QString m_currentProjectPath;
    bool m_loadedExistingModel = false;
    bool m_applicationClosing = false;
    int m_totalEpochs = 0;
    int m_currentEpochs = 0;
    QTimer m_progressTimer;
    QTimer m_imageTimer;

    // Data tab widgets
    QTabWidget* m_tabs = nullptr;
    QWidget* m_configTab = nullptr;
    QLabel* m_labeledImagesHint = nullptr;
    QLabel* m_emptyDatasetHint = nullptr;
    QTableWidget* m_summaryTable = nullptr;

    // Config tab widgets
    QLabel* m_poseConfigLabel = nullptr;
    QWidget* m_poseConfigRow = nullptr;
    QWidget* m_deviceCheckboxes = nullptr;
    QHBoxLayout* m_cudaLayout = nullptr;
    QLabel* m_datasetRatioLabel = nullptr;
    QWidget* m_advancedContent = nullptr;
    QPushButton* m_advancedToggle = nullptr;

    // Train tab widgets
    QLabel* m_statusLabel = nullptr;
    QProgressBar* m_progressBar = nullptr;
    QTextEdit* m_logDisplay = nullptr;
    QWidget* m_logContainer = nullptr;
    QWidget* m_logActions = nullptr;
    QPushButton* m_copyLogsButton = nullptr;
    QScrollArea* m_imagesScrollArea = nullptr;
    QWidget* m_imagesWidget = nullptr;
    QHBoxLayout* m_imagesRowLayout = nullptr;
    QVector<QLabel*> m_imageLabels;
    QVector<QString> m_imagePaths;
    QPushButton* m_openDirButton = nullptr;
    QPushButton* m_stopTrainingButton = nullptr;
    QPushButton* m_previousButton = nullptr;
    QPushButton* m_startTrainingButton = nullptr;
    QPushButton* m_exportButton = nullptr;

    QPointer<ExportFormatDialog> m_exportDialog;
};