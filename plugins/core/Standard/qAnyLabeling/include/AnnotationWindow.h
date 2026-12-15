// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QFont>
#include <QHash>
#include <QJsonArray>
#include <QJsonObject>
#include <QKeySequence>
#include <QMainWindow>
#include <QPair>
#include <QPalette>
#include <QPixmap>
#include <QPointer>
#include <QStringList>
#include <QThread>
#include <QVector>
#include <functional>

#include "AnnotationCanvas.h"
#include "AnnotationExporter.h"
#include "AnnotationImporter.h"
#include "AnnotationLabelDialog.h"
#include "AnnotationMask.h"
#include "AnnotationMot.h"
#include "AnnotationOdvg.h"
#include "AnnotationPpocr.h"
#include "AnnotationVlm.h"
#include "AnnotationWorker.h"
#include "RelateOptions.h"
#include "RelationFilterWidget.h"

class QActionGroup;
class AnnotationImageTags;
class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QDragEnterEvent;
class QDragMoveEvent;
class QDropEvent;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QListWidget;
class QFileInfo;
class QDockWidget;
class QFrame;
class QHBoxLayout;
class QSlider;
class QScrollArea;
class QSplitter;
class QToolButton;
class QTimer;
class QTableWidget;
class QToolBar;
class QProgressDialog;
class QProgressBar;
class QPushButton;
class QRadioButton;
class QSpinBox;
class QDialog;
class QWidget;
class QVBoxLayout;
class ecvMainAppInterface;
class ecvModelDownloader;
class AnnotationNavigator;
class AnnotationPopup;
class QFontComboBox;
class PointCloudWindow;
class QMenu;

class UltralyticsTrainDialog;

class AnnotationWindow final : public QMainWindow {
    Q_OBJECT
    // The training dialog reads the image list / output dir snapshot and
    // reuses newIcon(); it never mutates the window.
    friend class UltralyticsTrainDialog;

public:
    explicit AnnotationWindow(QWidget* parent = nullptr);
    ~AnnotationWindow() override;
    Q_INVOKABLE void openImage(const QString& file);
    Q_INVOKABLE bool exportOverviewCsv(const QString& path, QString* errorOut);
    Q_INVOKABLE bool importCustomModelRecipe(const QString& yamlPath,
                                             QString* errorOut);
    /** Pass the host interface to embedded AICore views (for DB export). */
    void setAppInterface(ecvMainAppInterface* app);

signals:
    void annotationSourceChanged();

protected:
    void closeEvent(QCloseEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dragMoveEvent(QDragMoveEvent* event) override;
    void dropEvent(QDropEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:
    struct Model {
        QString filename;
        QString url;
        QString family;
        QString quant;
        QString task;
        QByteArray digestHex;
        bool supportsText = false;
        // Interaction defaults from the owning public task catalog.
        float confDefault = 0.25f;
        float iouDefault = -1.0f;
        QString segmenterFilename;
        QString classifierFilename;
        QString groundingOutputDefault;
        // User-owned file; filename/family template metadata stays
        // catalog-owned.
        QString localPath;
        QString templateFamily;
        QString recipeDisplayName;
        QStringList recipeClasses;
        QString clipImageModelPath;
        QString clipTextModelPath;
    };

    void createUi();
    void createActions();
    void showOverview();
    void populateModels();
    QString addCustomModel(const QString& path,
                           const QString& family,
                           const QString& filename,
                           const QString& displayName = {});
    void saveCustomModels() const;
    void refreshQuantizations();
    QString modelCacheDirectory(const QString& task) const;
    // Prompt field state of the selected WeVisOne-VL task.
    void updateWeVisOnePrompt();
    // Upstream toggle_preserve_existing_annotations: checked = preserve.
    void updateReplaceToggle(bool preserve);
    // Upstream on_mask_fineness_changed: slider 1..100 -> epsilon 0.0001..0.01.
    double maskEpsilon() const;
    void openFile(const QString& file);
    void openVideoTracking();
    void openImageClassifier();
    void openChatbot();
    void openVqa();
    void openPointCloudAnnotation();
    void runVlmDescribe();
    void runVlmDescribeNext();
    void saveCroppedImage();
    void saveVisualizationImage();
    void saveVisualizationVideo();
    void openShapeConverter();
    void openDirectory();
    bool openDirectoryPath(const QString& path,
                           const QString& preferredImage = {});
    /** Which existing workspace consumes a prepared test-data session. */
    enum class TestDataTarget {
        CurrentTask,
        ChooseTask,
        ImageModes,
        PointCloud,
        PointCloudSegmentation,
        VideoTracking,
        VideoClassification,
        CompareView,
        Training
    };
    void useTestData(TestDataTarget target);
    void applyTestData(TestDataTarget target);
    /** Capture the current public model task or canvas tool before preparing.
     */
    QString currentTestDataTask() const;
    void applyTestDataDirectory(const QString& task = {});
    void applyTestPointCloud(bool segmentation = false);
    void applyTestVideoTracking();
    void applyTestVideoClassification();
    void applyTestCompareView();
    /** Build the compare file map for a folder and enable the view
     *  (shared by the File > Compare View dialog and the test-data fill).
     *  False when the folder holds no matching images. */
    bool openCompareDirectory(const QString& directory);
    /** Recursively copy a directory tree (demo session preparation). */
    static bool copyDirectoryTree(const QString& from, const QString& to);
    void editLabels();
    void editGroupIds();
    void editShapes();
    void updateRecentMenu();
    void rememberRecentFile(const QString& file);
    void refreshFileList();
    void setAnnotationChecked(const QJsonValue& checked);
    void syncAnnotationChecked();
    bool saveDocument();
    bool saveDocumentTo(const QString& sidecar);
    void saveDocumentAs();
    /** Source-compatible per-image sidecar resolution honoring the
     *  Change Output Dir contract: when an alternate output directory is
     *  active only that directory is consulted for load/save. */
    QString sidecarPathFor(const QString& imagePath) const;
    /** Load/save/delete candidates: the active output directory first, then
     *  the image directory (the delete path falls back like the source). */
    QStringList sidecarCandidates(const QString& imagePath) const;
    void changeOutputDir();
    void closeImage();
    void deleteLabelFile();
    void deleteImageFile();
    void importYoloLabels(YoloFormat format);
    void importVocDota(bool voc, bool polygons = false);
    void importCocoLabels(CocoFormat format);
    void importMasks();
    void importMotLabels();
    void importSam3Archive();
    void openSam3ArchiveWorkspace();
    void importOdvgLabels();
    void importMmgdLabels();
    void importVlmLabels();
    void importPpocrLabels(PpocrMode mode);
    void importImageFlags();
    void importLabelFolder(
            const QString& title,
            const QStringList& extensions,
            const std::function<AnnotationImport(const QByteArray&,
                                                 const QFileInfo&)>& convert,
            const QString& protectedInput = QString());
    int writeImportedDocuments(const QString& title,
                               const QHash<QString, QJsonObject>& documents,
                               const QString& protectedInput = QString());
    int importNamedDocuments(const QString& title,
                             const QHash<QString, QJsonObject>& documents,
                             const QString& protectedInput);
    void exportYolo(YoloFormat format);
    void exportVocDota(bool voc, bool polygons = false);
    void exportCoco(bool polygons, bool pose = false);
    void exportMasks();
    void exportMot(bool segmentation = false);
    void exportOdvg();
    void exportVlm();
    void exportPpocr(PpocrMode mode);
    bool confirmSave();
    void setDirty(bool dirty);
    void updateWindowTitle();
    void updateObjects();
    void updateDescriptionEditor();
    void updateFileStatus();
    void snapshot();
    // Upstream 289befba/8f092a58: bulk visibility and lock toggles on the
    // shapes panel header; both target "not any(...)", and the lock button
    // reads checked when any shape is locked.
    void toggleAllShapesVisibility();
    void toggleAllShapesLock();
    // Upstream label_widget.py: bulk visibility/lock scoped to the labels
    // listed in the Labels panel, mirroring the shapes toggles.
    void toggleAllLabelsVisibility();
    void toggleAllLabelsLock();
    void refreshShapeBulkButtons();
    void undo();
    void redo();
    void groupSelectedShapes();
    void ungroupSelectedShapes();
    void unionSelectedShapes();
    void copyShapes();
    void pasteShapes();
    void editSelectedLabel();
    void clearAutoLabelingMarks();
    void finishAutoLabelingObject();
    void runDetection();
    void runBatch();
    void startBatchNext();
    void cancelBatch();
    void finishBatch(const QString& message);
    void startInference(const QString& modelPath);
    void runPromptPreview();
    void onInference(const AnnotationInference& result);
    void openRemoteServerSettings();
    void ensureRemoteClient();
    void fetchRemoteModels(bool predict);
    void updateRemoteControls();
    void startRemoteInference();
    // Upstream grounding_dino_api: the vendor cloud task through
    // GroundingDinoApiClient (no local weights).
    void startGroundingDinoInference();
    // Remote video-session flow (upstream batch_processing_mode == "video"):
    // a /v1/models probe decides the mode; video models upload the file-list
    // frames once, prompt the current frame, propagate over SSE and save
    // per-frame shapes into each image's sidecar.
    void onRemoteModelsFetched(const QJsonObject& data, const QString& error);
    void runRemotePredict();
    void startRemoteVideoFlow();
    void connectRemoteVideoSignals();
    void saveRemoteShapesToSidecar(const QString& imagePath,
                                   const QVector<AnnotationShape>& shapes);
    QVector<AnnotationShape> remoteShapes(const QJsonArray& shapes,
                                          const QSize& imageSize) const;
    bool validateLabel(const QString& label) const;
    void updateFlags();
    void updateTags();
    void finishTagEditing();
    void updateThumbnailDisplay();
    void updateThumbnailPixmap();
    void openThumbnailPreview();
    void syncTagsToDocument();
    void updateNavigator();
    void toggleCompareView();
    void closeCompareView();
    void closeCompareView(bool confirm);
    void loadCompareImage();
    void openSettings(int page = 0);
    /** Upstream _relation_dialog: create a directed edge between two shapes,
     *  or edit/delete the saved relation at a sidecar index (index >= 0). */
    void relationDialog(int index);
    /** Upstream manage_relations: list, preview and edit saved relations. */
    void manageRelations();
    /** Upstream delete_selected_relation: remove the saved relation at a
     *  sidecar index and uncheck the annotation. */
    void deleteRelation(int index);
    /** Sidecar index of the relation drawn at a canvas overlay row (-1 when
     *  the row is filtered out). */
    int relationIndexAt(int row) const;
    /** Republish m_document["relations"] through the filter and canvas. */
    void syncRelations();
    /** Resolve the persisted subject_id/object_id pairs to canvas overlay
     *  rows; unresolvable edges are skipped like upstream _relation_segments.
     */
    QJsonArray relationOverlay() const;
    void updateInstruction();
    void updateModelControlsHeight();
    void updatePromptButtonStyles();
    void applyTheme(const QString& mode);
    // Upstream label_widget.py _update_ui_density: derive the UI scale from
    // the window size, rescale the workspace font, the tool strip and the
    // right sidebar.
    void updateUiDensity();
    // Upstream widgets/toolbar.py ToolBar.setUiScale for every tool cell.
    void applyToolbarScale();
    QIcon newIcon(const QString& name) const;
    void restoreShortcuts();
    void configureDigitShortcuts();
    void activateDigitShortcut(int digit);
    void updateActionState();
    void updateDownloadProgress(qint64 received, qint64 total);
    void copyShapeCoordinates();
    void populateLabelFilterMenu(QMenu* menu);
    void populateGidFilterMenu(QMenu* menu);
    void applyObjectFilter();
    void applyFileListCheckboxPolicy();
    /** Source-compatible label editing dialog honoring sort_labels,
     *  show_label_text_field, label_completion and fit_to_content. When
     *  flagsOut is given the dialog renders the Label Flags template fields
     *  for the chosen label and returns the checked states. The label
     *  context carries group_id/description/difficult/kie_linking both ways
     *  like the upstream pop_up result tuple. */
    QString openLabelDialog(const QString& initial,
                            bool* accepted,
                            QJsonObject* flagsOut = nullptr,
                            const QJsonObject& currentFlags = {},
                            const QString& reviewStatus = {},
                            QString* reviewOut = nullptr,
                            const AnnotationLabelContext& context = {},
                            AnnotationLabelContext* contextOut = nullptr,
                            bool centered = false);
    /** Upload template editors (source Upload menu). */
    void uploadLabelFlags();
    void uploadShapeAttributes();
    void uploadLabelClasses();
    QString resetShapeAttributes(QString label, QJsonObject& extra);
    /** Edit the uploaded shape-attribute template on the selected shape. */
    void editShapeAttributes();
    /** Highlight a relation edge and select its subject box. */
    void onRelationSelected(const QJsonObject& relation);
    /** Drop the transient RelateAnything overlay and its triplet table. */
    void clearRelationOverlay();
    /** Popup with the RelateAnything thresholds, caps and predicates. */
    void openRelateOptions();
    /** Detector GGUF for the automatic object stage ("" = none cached). */
    QString relateDetectorFilename() const;
    QString relateDetectorPath() const;
    /** Rectangles RelateAnything would relate (selected, visible, usable). */
    int selectedRelateRectangles() const;

    AnnotationCanvas* m_canvas = nullptr;
    QPalette m_workspacePalette;
    QWidget* m_workspace = nullptr;
    QWidget* m_toolbarHost = nullptr;
    QHBoxLayout* m_toolbarHostLayout = nullptr;
    QScrollArea* m_toolbarScrollArea = nullptr;
    int m_toolbarHeight = 26;
    qreal m_uiScale = 1.0;
    QFont m_baseFont;
    QTimer* m_uiResizeTimer = nullptr;
    QSplitter* m_workspaceSplitter = nullptr;
    QScrollArea* m_canvasScrollArea = nullptr;
    QFrame* m_canvasPanel = nullptr;
    QWidget* m_rightSidebar = nullptr;
    QVBoxLayout* m_rightSidebarLayout = nullptr;
    QToolButton* m_sidebarToggle = nullptr;
    QToolButton* m_settingsButton = nullptr;
    QAction* m_createRelationAction = nullptr;
    int m_rightSidebarWidth = 0;
    int m_sidebarBaseWidth = 0;
    qreal m_sidebarWidthRatio = -1.0;
    AnnotationNavigator* m_navigator = nullptr;
    QDockWidget* m_navigatorDock = nullptr;
    // The auto-labeling controls are a plain central-widget section between
    // the instruction row and the canvas, matching the upstream workbench.
    // The object name stays "AIModel" as the visible/test handle.
    QWidget* m_modelPanel = nullptr;
    QScrollArea* m_modelControlsScroll = nullptr;
    QListWidget* m_files = nullptr;
    QListWidget* m_objects = nullptr;
    QListWidget* m_labels = nullptr;
    QString m_createdReviewStatus;
    QToolButton* m_objectsVisibilityButton = nullptr;
    QToolButton* m_objectsLockButton = nullptr;
    QToolButton* m_labelsVisibilityButton = nullptr;
    QToolButton* m_labelsLockButton = nullptr;
    QListWidget* m_flags = nullptr;
    QDockWidget* m_flagsDock = nullptr;
    RelateOptions m_relateOptions;
    QPushButton* m_relateOptionsButton = nullptr;
    RelationFilterWidget* m_relationFilter = nullptr;
    QDockWidget* m_relationFilterDock = nullptr;
    QStringList m_imageFlagNames;
    QPlainTextEdit* m_description = nullptr;
    QLabel* m_descriptionTitle = nullptr;
    AnnotationImageTags* m_tagsPanel = nullptr;
    QAction* m_tagsAction = nullptr;
    // Upstream thumbnail_container: hidden preview strip atop the sidebar.
    QWidget* m_thumbnailContainer = nullptr;
    QLabel* m_thumbnailLabel = nullptr;
    QPixmap m_thumbnailPixmap;
    QLineEdit* m_fileFilter = nullptr;
    QComboBox* m_model = nullptr;
    QComboBox* m_quant = nullptr;
    QComboBox* m_backend = nullptr;
    QComboBox* m_textModel = nullptr;
    QComboBox* m_faceLandmark = nullptr;
    QComboBox* m_objectTagger = nullptr;
    QComboBox* m_ocrLayout = nullptr;
    QCheckBox* m_ocrAngleClassifier = nullptr;
    QPushButton* m_ocrSkipButton = nullptr;
    QPushButton* m_ramOptionsButton = nullptr;
    QString m_ramTagMode = QStringLiteral("en");
    QStringList m_ramDeleteTags;
    QStringList m_ramFilterTags;
    QComboBox* m_brushMode = nullptr;
    QComboBox* m_brushTarget = nullptr;
    QSpinBox* m_brushRadius = nullptr;
    QSpinBox* m_zoomWidget = nullptr;
    QLineEdit* m_samText = nullptr;
    QComboBox* m_wevisoneTask = nullptr;
    QComboBox* m_florenceTask = nullptr;
    QComboBox* m_groundingOutput = nullptr;
    QLineEdit* m_groundingKeywords = nullptr;
    QPushButton* m_groundingCrop = nullptr;
    QSlider* m_maskFineness = nullptr;
    QLabel* m_maskFinenessLabel = nullptr;
    QPushButton* m_automaticMasks = nullptr;
    bool m_automaticMasksRequested = false;
    bool m_automaticMasksConfirmed = false;
    QPushButton* m_replaceToggle = nullptr;
    QPushButton* m_classesFilterButton = nullptr;
    QPushButton* m_resetTracker = nullptr;
    QStringList m_filterClasses;
    QPushButton* m_gkdSupportButton = nullptr;
    // Upstream gd_select_combobox and button_set_api_token.
    QComboBox* m_gdMode = nullptr;
    QComboBox* m_upnMode = nullptr;
    QPushButton* m_gdTokenButton = nullptr;
    QDoubleSpinBox* m_confidence = nullptr;
    QDoubleSpinBox* m_iou = nullptr;
    QCheckBox* m_slicedDetection = nullptr;
    QSpinBox* m_sliceWidth = nullptr;
    QSpinBox* m_sliceHeight = nullptr;
    QDoubleSpinBox* m_sliceOverlap = nullptr;
    QDoubleSpinBox* m_sliceMergeThreshold = nullptr;
    QLabel* m_instruction = nullptr;
    QLabel* m_status = nullptr;
    ecvModelDownloader* m_downloader = nullptr;
    QWidget* m_downloadRow = nullptr;
    QLabel* m_downloadLabel = nullptr;
    QProgressBar* m_downloadProgress = nullptr;
    QThread* m_thread = nullptr;
    AnnotationWorker* m_worker = nullptr;
    class RemoteServerClient* m_remoteClient = nullptr;
    class RemoteServerDialog* m_remoteDialog = nullptr;
    QComboBox* m_remoteModel = nullptr;
    QComboBox* m_remoteTask = nullptr;
    class GroundingDinoApiClient* m_groundingDinoClient = nullptr;
    class ChatServiceClient* m_vlmDescribeClient = nullptr;
    QAction* m_vlmDescribeAction = nullptr;
    class QTemporaryDir* m_vlmDescribeCrops = nullptr;
    QVector<QPair<int, QString>> m_vlmDescribeQueue;
    QVector<int> m_vlmDescribeTargets;
    int m_vlmDescribeDone = 0;
    int m_vlmDescribeTotal = 0;
    QString m_remoteModelId;
    QString m_remoteTaskId;
    QAction* m_testDataAction = nullptr;
    QPushButton* m_testDataButton = nullptr;
    // True only between a Use Test Data cache miss and its datasetReady
    // settlement; gates the shared repository's console routing here.
    bool m_testDataPreparation = false;
    // The click-time intent; a later tool/model change must not retarget it.
    TestDataTarget m_testDataTarget = TestDataTarget::ImageModes;
    QString m_testDataTask;
    QString m_validateLabel;
    QString m_loggerLevel;
    bool m_remoteInferenceRunning = false;
    bool m_skipRemotePrediction = false;
    enum class RemoteModelRequest { None, Controls, Inference };
    RemoteModelRequest m_remoteModelRequest = RemoteModelRequest::None;
    quint64 m_remoteGeneration = 0;
    quint64 m_remotePromptRevision = 0;
    QString m_remoteBatchMode;
    bool m_remoteVideoRunning = false;
    int m_remotePromptFrame = -1;
    QStringList m_remoteFramePaths;
    QActionGroup* m_tools = nullptr;
    QAction* m_undoAction = nullptr;
    QAction* m_undoLastPointAction = nullptr;
    QAction* m_redoAction = nullptr;
    QAction* m_saveAction = nullptr;
    QAction* m_saveAsAction = nullptr;
    QAction* m_closeAction = nullptr;
    QAction* m_deleteLabelFileAction = nullptr;
    QAction* m_autoRunAction = nullptr;
    QAction* m_toggleCheckedAction = nullptr;
    QAction* m_clearCheckedAction = nullptr;
    QAction* m_failCheckedAction = nullptr;
    QAction* m_nextAction = nullptr;
    QAction* m_previousAction = nullptr;
    QAction* m_nextUncheckedAction = nullptr;
    QAction* m_previousUncheckedAction = nullptr;
    QAction* m_zoomInAction = nullptr;
    QAction* m_zoomOutAction = nullptr;
    QAction* m_zoomOriginalAction = nullptr;
    QAction* m_fitWindowAction = nullptr;
    QAction* m_fitWidthAction = nullptr;
    QAction* m_loopThroughLabelsAction = nullptr;
    QAction* m_loopSelectLabelsAction = nullptr;
    QAction* m_pasteAction = nullptr;
    QAction* m_deletePolygonAction = nullptr;
    QAction* m_copyCoordinatesAction = nullptr;
    QAction* m_useSystemClipboardAction = nullptr;
    QAction* m_compareAction = nullptr;
    AnnotationPopup* m_labelLoopPopup = nullptr;
    QAction* m_keepBrightnessAction = nullptr;
    QAction* m_keepContrastAction = nullptr;
    QAction* m_autoUseLastLabelAction = nullptr;
    QAction* m_showShapesAction = nullptr;
    QAction* m_selectToggleShapesAction = nullptr;
    QAction* m_showMasksAction = nullptr;
    QAction* m_showLabelsAction = nullptr;
    QAction* m_showScoresAction = nullptr;
    QAction* m_showGroupsAction = nullptr;
    QAction* m_showTextsAction = nullptr;
    QAction* m_showAttributesAction = nullptr;
    QAction* m_showDegreesAction = nullptr;
    QAction* m_showLinkingAction = nullptr;
    QAction* m_settingsAction = nullptr;
    QMenu* m_recentMenu = nullptr;
    // Upstream CompareViewSlider: an inline central-layout strip between the
    // canvas panel and the image tags, not a dockable toolbar.
    QWidget* m_compareBar = nullptr;
    QSlider* m_compareSlider = nullptr;
    QLabel* m_compareValue = nullptr;
    QFrame* m_adjustmentPanel = nullptr;
    QToolButton* m_adjustmentToggle = nullptr;
    QToolButton* m_opacityPin = nullptr;
    QToolButton* m_brightnessPin = nullptr;
    QToolButton* m_contrastPin = nullptr;
    QSlider* m_opacitySlider = nullptr;
    QSlider* m_brightnessSlider = nullptr;
    QSlider* m_contrastSlider = nullptr;
    QLabel* m_opacityValue = nullptr;
    QLabel* m_brightnessValue = nullptr;
    QLabel* m_contrastValue = nullptr;
    // Canvas-panel annotation check status (upstream status controls).
    QRadioButton* m_checkStatePass = nullptr;
    QRadioButton* m_checkStateFail = nullptr;
    QRadioButton* m_checkStatePending = nullptr;
    // Image grid options live in the canvas adjustment popup.
    QSpinBox* m_gridSizeSpin = nullptr;
    QComboBox* m_gridColorCombo = nullptr;
    QCheckBox* m_gridLabelsCheck = nullptr;
    QSlider* m_gridOpacitySlider = nullptr;
    QTimer* m_adjustmentTimer = nullptr;
    QVector<Model> m_models;
    QVector<Model> m_textModels;
    QVector<QVector<AnnotationShape>> m_undo;
    QVector<QVector<AnnotationShape>> m_redo;
    QJsonObject m_document;
    QImage m_image;
    QImage m_gkdSupportImage;
    QVector<QPointF> m_gkdSupportPoints;
    QString m_imagePath;
    QString m_directory;
    // Session-scoped alternate annotation directory (Change Output Dir);
    // the source keeps it as runtime workbench state, not a saved setting.
    QString m_outputDir;
    QString m_openedLabelPath;
    QStringList m_recentFiles;
    // Source Label Flags / Attributes templates uploaded through the
    // Upload menu: per-label flag names and attribute definitions with
    // their widget types (combobox/radiobutton/group_id/lineedit).
    QHash<QString, QStringList> m_labelFlags;
    // Accepted label-dialog history survives the transient dialog widget.
    QString m_lastLabel;
    QVariant m_lastGroupId;
    bool m_batchEditWarningShown = false;
    QHash<QString, QJsonObject> m_attributes;
    QStringList m_attributeLabels;
    QHash<QString, QJsonObject> m_attributeWidgetTypes;
    bool m_dirty = false;
    // Match xanylabeling_config.yaml: edits are saved automatically unless
    // the user explicitly disables the option in File > Save Automatically.
    bool m_autoSave = true;
    bool m_saveWithImageData = false;
    bool m_autoSaveInProgress = false;
    bool m_updating = false;
    bool m_inferenceRunning = false;
    bool m_batchRunning = false;
    bool m_batchCancelRequested = false;
    bool m_runAfterDownload = false;
    bool m_ignoreNextChange = false;
    bool m_sidecarBlocked = false;
    int m_pasteCount = 0;
    QJsonArray m_internalShapeClipboard;
    quint64 m_generation = 0;
    // Service dialogs follow the annotation source, independently of local
    // model/threshold/prompt revisions used by the inference worker.
    quint64 m_sourceGeneration = 0;
    quint64 m_promptRevision = 0;
    // One latest prompt intent; the canvas owns its image and marks.
    quint64 m_pendingPromptGeneration = 0;
    quint64 m_downloadGeneration = 0;
    QString m_downloadImagePath;
    QString m_downloadFilename;
    QStringList m_batchFiles;
    int m_batchIndex = -1;
    QProgressDialog* m_batchProgress = nullptr;
    QString m_compareDirectory;
    QHash<QString, QString> m_compareFiles;
    QHash<int, QPair<QString, QString>> m_digitShortcuts;
    QHash<QString, QPair<int, int>> m_displayAdjustments;
    bool m_keepPreviousBrightness = false;
    bool m_keepPreviousContrast = false;
    bool m_keepPreviousScale = false;
    bool m_autoUseLastLabel = false;
    bool m_autoHighlightShape = true;
    bool m_autoSwitchToEditMode = true;
    bool m_exifScanEnabled = true;
    bool m_systemClipboard = false;
    bool m_switchToChecked = false;
    int m_defaultBrushRadius = 12;
    int m_defaultShapeOpacity = 100;
    int m_defaultMaskOpacity = 80;
    int m_magicDefaultThreshold = 15;
    double m_magicDragSensitivity = 3.0;
    double m_magicLuminanceWeight = 0.5;
    int m_shapePointSize = 10;
    double m_shapeLineWidth = 4.0;
    double m_canvasEpsilon = 10.0;
    bool m_doubleClickClose = true;
    bool m_doubleClickEditLabel = true;
    int m_numBackups = 10;
    bool m_wheelRectangleEditing = true;
    double m_wheelAdjustStep = 2.0;
    double m_wheelScaleStep = 0.05;
    QString m_wheelNavigationMode = QStringLiteral("direct");
    bool m_crosshairVisible = true;
    double m_crosshairWidth = 2.0;
    QColor m_crosshairColor = QColor(QStringLiteral("#00FF00"));
    double m_crosshairOpacity = 0.5;
    double m_rotationLargeIncrement = 1.0;
    double m_rotationSmallIncrement = 0.1;
    bool m_resetOutOfBoundsRotation = false;
    double m_brushPointDistance = 25.0;
    double m_brushSimplifyEpsilon = 2.0;
    int m_brushMaxUndoSteps = 30;
    int m_brushMaxUndoMemoryMb = 128;
    double m_magicSimplifyEpsilon = 0.5;
    double m_magicOpacity = 0.6;
    double m_cuboidMinDepth = 5.0;
    bool m_tagsVisibilityExplicit = false;
    // Source label-review loop state (reset on image change/close).
    bool m_labelLoopActive = false;
    int m_labelLoopCount = -1;
    int m_labelLoopTotal = 0;
    int m_selectLoopCount = -1;
    // Canvas context-menu filter state ("Filter by Label/Group ID").
    QString m_labelFilter;
    int m_gidFilter = -1;
    bool m_displayLabelPopup = true;
    bool m_fileListCheckboxEditable = false;
    // Source label-dialog and canvas move-mode settings.
    bool m_sortLabels = true;
    bool m_showLabelTextField = true;
    QString m_labelCompletion = QStringLiteral("startswith");
    bool m_fitToContentColumn = true;
    bool m_fitToContentRow = false;
    QString m_moveMode = QStringLiteral("auto");
    QString m_fontFamily;
    QPointer<QDialog> m_videoDialog;
    QPointer<PointCloudWindow> m_pointCloudWindow;
    ecvMainAppInterface* m_app = nullptr;

signals:
    void inferenceRequested(const QString& modelPath,
                            const QString& metricModelPath,
                            const QString& device,
                            const QString& task,
                            const QString& imagePath,
                            const QImage& image,
                            quint64 generation,
                            double confidence,
                            quint64 promptRevision,
                            const AnnotationPrompt& prompt);
};
