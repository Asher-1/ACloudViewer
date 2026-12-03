// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QFuture>
#include <QMainWindow>
#include <QMap>
#include <QPointer>
#include <QSet>
#include <QTimer>
#include <atomic>
#include <initializer_list>

#include "PointCloudCamera.h"
#include "PointCloudDatasetImporter.h"
#include "PointCloudDocument.h"

class QAction;
class QListWidget;
class QListWidgetItem;
class QBoxLayout;
class QComboBox;
class QLabel;
class QListWidgetItem;
class QSplitter;
class QTabWidget;
class QToolButton;
class QVBoxLayout;
class PointCloudView;
class PointCloudCuboidView;
class PointCloudCameraPanel;
class PointCloudPointSizePopup;
class PointCloudToolScrollArea;
class PointCloudListWidget;
class QProgressDialog;

class PointCloudWindow final : public QMainWindow {
    Q_OBJECT

public:
    explicit PointCloudWindow(QWidget* parent = nullptr);
    ~PointCloudWindow() override;
    // Upstream show: polish and activate the layout so the window maps with
    // its theme background and final geometry.
    void show();
    bool openFile(const QString& path);
    void setDetectionTask(bool detection);
    bool loadClassDefinitions(const QString& path, QString* error = nullptr);
    bool saveClassDefinitions(const QString& path, QString* error = nullptr);
    void editClass(bool editing);
    void removeClass();
    bool configDirty() const { return classDefinitions() != m_savedClasses; }
    bool exportDataset(const QString& path,
                       const QString& format,
                       bool includePointCloud = true,
                       const std::function<bool(int, int)>& progress = {},
                       QString* error = nullptr) const;
    bool prepareDatasetImport(
            const QString& path,
            const QString& format,
            const QString& configPath,
            PointCloudDatasetImportPlan* plan,
            const std::function<bool(int, int)>& progress = {},
            QString* error = nullptr) const;
    bool applyDatasetImport(const PointCloudDatasetImportPlan& plan,
                            const std::function<bool(int, int)>& progress = {},
                            QString* error = nullptr);
    // Upstream save_work: writes the dirty labels and cuboids of the current
    // frame; with onlyChanged a clean frame is left alone.
    bool saveWork(bool onlyChanged = false);
    // Upstream _leave_decision: autosaves first and asks only when that fails.
    bool confirmSaved();
    // Upstream close_after_approval: the workspace already ran confirmSaved,
    // so mark the close approved and close without asking a second time.
    void closeAfterApproval();
    bool autosave();
    // Upstream _toggle_reviewed: flips the stored review signature of one
    // frame and refreshes its row icon.
    void toggleReviewed(int row);
    // Upstream _set_loading: disables the file and edit actions, the
    // central widget and the toolbars while a frame loads.
    void setLoading(bool loading);
    // Upstream _apply_selection: paints the selected points with the checked
    // operation; the viewport selection_completed signal drives it.
    void applySelection(const QVector<int>& indices);
    // Upstream _refresh: rebuilds the lists, the row decorations and the
    // action states from the document.
    void refresh();
    // Upstream _restore_all: clear point filters without editing labels.
    void restoreAll();
    // Upstream _change_output_directory: saves the frame into the chosen
    // directory and only then makes it the sequence's output directory.
    void changeOutputDirectory();
    // Upstream CuboidWorkspace.selected: the selected box of the frame.
    const PointCloudCuboid* selectedCuboid() const;
    // The session state the upstream autosave tests read back.
    const PointCloudFrame& frame() const { return m_document.frame(); }
    bool dirty() const { return m_document.dirty() || configDirty(); }
    const QString& outputDirectory() const { return m_outputDirectory; }
    const QMap<QString, QString>& labelOverrides() const {
        return m_labelOverrides;
    }

protected:
    void closeEvent(QCloseEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:
    void buildFileToolbar();
    QWidget* buildFramesPanel();
    QWidget* buildCenter(QWidget* parent);
    void buildViewToolbar(QWidget* parent);
    QWidget* buildTaskPanel();
    // Upstream _list_panel: the panel body with the header row at index 0;
    // the caller inserts its list widget at index 1.
    QVBoxLayout* buildListPanel(QWidget* page,
                                const QString& headingName,
                                QLabel** heading,
                                std::initializer_list<QAction*> headerActions);
    void createTask();
    void showShortcuts();
    void showHelp();
    void togglePanel(int index);
    void toggleCameraControls(bool visible);
    void toggleThreeViews(bool visible);
    void moveCamera(const QString& command);
    void layoutCameraControls();
    void setColorMode(int index);
    void updateFrameItems();
    void taskChanged();
    void syncRenderActions();
    void syncListActions();
    void toggleListVisibility(QListWidget* list);
    void startCreation(bool checked);
    void cancelCreation();
    void lockAllCuboids();
    // Upstream detection._set_locked: toggles the given objects between fully
    // locked and fully unlocked.
    void setCuboidsLocked(const QVector<int>& ids);
    // Upstream _delete_ids for one object; a locked object is left alone.
    void deleteCuboid(int id);
    // Upstream _toggle_seg_lock: a class lock (instance 0) or an instance lock.
    void toggleSegLock(quint16 semantic, quint16 instance);
    // Upstream _toggle_all_class_locks.
    void toggleAllClassLocks();
    // Upstream _delete_instance: the instance ID is dropped, the semantic
    // class of its points is retained.
    void deleteInstance(quint16 semantic, quint16 instance);
    void focusInstance();
    void mergeInstances();
    void updateWindowTitle();
    quint16 currentSemantic() const;
    // Upstream _current_instance: the (class, ID) of the selected current
    // instance, (0, 0) without one.
    QPair<quint16, quint16> currentInstanceKey() const;
    quint16 currentInstance() const;
    void selectFrame(int index);
    void schedulePrefetch(int index);
    bool loadFrame(const QStringList& files, int index);
    void saveAs();
    // Upstream _frame_label_path: the label file a frame of the sequence
    // reads from and saves to.
    QString frameLabelPath(const QString& path) const;
    void scheduleAutosave();
    // Upstream detection.active: a cuboid being drawn or an active selection
    // defers the autosave.
    bool editActive() const;
    // Upstream _update_selection_actions: the finish/cancel state of the
    // active polygon or brush stroke.
    void updateSelectionActions();
    // Upstream _update_instance_actions: the operation, locate and merge
    // enablement driven by the selected class and instance.
    void updateInstanceActions();
    void updateVisibility();
    void updateSummary();
    bool writeClassDefinitions(const QString& path, QString* error) const;
    QJsonObject classDefinitions() const;
    void setupCuboids(QSplitter* workspace);
    void updateCamera();
    void refreshCuboids(bool animate = false);
    // Upstream CuboidWorkspace.select: a changed selection animates the side
    // views from the camera they have.
    void selectCuboid(int id);
    void setCuboidDepthCropEnabled(bool enabled);
    void setPointCloudPointSize(int size);
    void toggleExpandedCuboidView(PointCloudCuboidView* view);
    void commitCuboid(const PointCloudCuboid& box);
    void previewCuboid(const PointCloudCuboid* box,
                       PointCloudCuboidView* source = nullptr);
    void editCuboidProperties();
    // Upstream detection.from_instance: an axis-aligned box of the class of
    // the current instance around its points.
    void createCuboidFromInstance();
    // Upstream _save_labels / _save_cuboids; onlyChanged writes the labels only
    // when they are dirty (save_work). overwriteConfirmed skips the upstream
    // overwrite question of an existing foreign label file.
    bool saveAnnotations(const QString& labelPath,
                         bool onlyChanged = false,
                         bool overwriteConfirmed = false);
    void datasetDialog(bool importing);
    void switchTaskClasses(bool detection);
    void navigateFrame(int delta);
    bool datasetFrames(QVector<PointCloudFrame>* frames,
                       QString* error,
                       const std::function<bool(int, int)>& progress) const;
    QByteArray datasetSnapshot() const;

    QHash<QString, PointCloudFrame> m_prefetch;
    QSet<QString> m_prefetching;
    QVector<QFuture<QPair<PointCloudFrame, QString>>> m_prefetchJobs;
    std::atomic<bool> m_prefetchCancelled{false};
    PointCloudDocument m_document;
    quint64 m_displayRevision = 0;
    QStringList m_files;
    QListWidget* m_fileList = nullptr;
    PointCloudListWidget* m_classList = nullptr;
    PointCloudListWidget* m_instanceList = nullptr;
    PointCloudView* m_view = nullptr;
    QSplitter* m_splitter = nullptr;
    // Vertical splitter: 3D viewport over the three orthographic views.
    QSplitter* m_workspace = nullptr;
    QTabWidget* m_tabs = nullptr;
    QLabel* m_status = nullptr;
    QLabel* m_summary = nullptr;
    QLabel* m_frameProgress = nullptr;
    QLabel* m_classHeading = nullptr;
    QLabel* m_labelHeading = nullptr;
    QLabel* m_objectsHeading = nullptr;
    QLabel* m_instanceHeading = nullptr;
    QVBoxLayout* m_classHost = nullptr;
    QVBoxLayout* m_labelHost = nullptr;
    QWidget* m_framesPanel = nullptr;
    QWidget* m_leftEntry = nullptr;
    QWidget* m_rightEntry = nullptr;
    PointCloudToolScrollArea* m_viewToolbar = nullptr;
    QBoxLayout* m_toolLayout = nullptr;
    PointCloudPointSizePopup* m_pointSizePopup = nullptr;
    QToolButton* m_drawButton = nullptr;
    QToolButton* m_viewsButton = nullptr;
    QWidget* m_cameraPanels[2] = {nullptr, nullptr};
    QList<int> m_panelWidths{280, 720, 280};
    QString m_outputDirectory;
    // Upstream label_overrides: a Save As target bound to its point cloud.
    QMap<QString, QString> m_labelOverrides;
    bool m_changingFile = false;
    bool m_loading = false;
    int m_loadingFrame = -1;
    int m_queuedFrame = -1;
    // Upstream _close_approved: set by closeAfterApproval so closeEvent skips
    // the leave decision the workspace close chain already ran.
    bool m_closeApproved = false;
    QProgressDialog* m_loadProgress = nullptr;
    QSet<quint16> m_hiddenSemantics;
    QSet<quint32> m_hiddenInstances;
    QSet<quint32> m_focusedInstances;
    // The task classes: m_classNames/m_classColors belong to the active task
    // and m_other* to the other one (upstream class_definitions).
    QMap<quint16, QString> m_classNames{{0, QStringLiteral("Unlabeled")}};
    QMap<quint16, QColor> m_classColors{{0, QColor(QStringLiteral("#808080"))}};
    QString m_classConfigPath;
    QJsonObject m_savedClasses;
    bool m_detectionClassesActive = false;
    QMap<quint16, QString> m_otherClassNames;
    QMap<quint16, QColor> m_otherClassColors;
    QSet<quint16> m_otherHiddenSemantics;
    // Upstream _autosave_timer: a single 350 ms shot after each edit.
    QTimer m_autosave;
    QComboBox* m_colorMode = nullptr;
    // Indexed by tab: 0 = Det (Original), 1 = Seg (Semantic).
    int m_taskColorModes[2] = {2, 0};
    bool m_taskLocked = false;
    int m_lockedTab = 0;
    int m_pointSize = 2;
    QVector<QAction*> m_toolActions;
    QVector<QAction*> m_operationActions;
    QVector<QAction*> m_renderActions;
    QAction* m_through = nullptr;
    QAction* m_drawAction = nullptr;
    QAction* m_segmentationTool = nullptr;
    QAction* m_finishAction = nullptr;
    QAction* m_cancelAction = nullptr;
    // Upstream locate_action/merge_action of the instance panel.
    QAction* m_locateAction = nullptr;
    QAction* m_mergeAction = nullptr;
    // Upstream _set_loading: the widget whose focus is restored when the
    // loading ends.
    QPointer<QWidget> m_navigationFocus;
    QAction* m_cameraControls = nullptr;
    QToolButton* m_cameraControlsButton = nullptr;
    QAction* m_classVisibility = nullptr;
    QAction* m_instanceVisibility = nullptr;
    QAction* m_lockObjects = nullptr;
    QAction* m_lockClasses = nullptr;
    QAction* m_objectVisibility = nullptr;
    QAction* m_fitAction = nullptr;
    // Upstream _bind_shortcuts: the frame keys the shortcut dialog lists.
    QAction* m_previousFrame = nullptr;
    QAction* m_nextFrame = nullptr;
    QAction* m_undoAction = nullptr;
    QAction* m_redoAction = nullptr;
    QAction* m_saveAsAction = nullptr;
    QAction* m_uploadAction = nullptr;
    QAction* m_exportAction = nullptr;
    QAction* m_createTaskAction = nullptr;
    QVector<QAction*> m_viewActions;
    QVector<QAction*> m_cameraMoveActions;
    PointCloudListWidget* m_cuboidList = nullptr;
    QWidget* m_cuboidViews = nullptr;
    QVector<PointCloudCuboidView*> m_orthographic;
    QList<int> m_savedCuboidViewSizes;
    QList<int> m_threeViewSizes;
    PointCloudCuboidView* m_expandedCuboidView = nullptr;
    QAction* m_cropDepthAction = nullptr;
    QVector<QAction*> m_cuboidActions;
    bool m_threeViewsVisible = true;
    int m_selectedCuboid = 0;
    PointCloudCuboid m_cuboidClipboard;
    bool m_hasCuboidClipboard = false;
    PointCloudCameraPanel* m_cameraPanel = nullptr;
    QAction* m_cameraToggle = nullptr;
};
