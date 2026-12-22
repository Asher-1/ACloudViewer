// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <ecvHObject.h>
#include <ecvStdPluginInterface.h>

#include <QAction>

#include "MultiViewReconDialog.h"
#include "MultiViewReconLoopExport.h"
#include "MultiViewReconWorker.h"

class ccImage;
class ccCommandLineInterface;
class MultiViewReconSceneStudio;
class MultiViewReconLoopStudio;

class qMultiViewRecon : public QObject, public ccStdPluginInterface {
    Q_OBJECT
    Q_INTERFACES(ccPluginInterface ccStdPluginInterface)
    Q_PLUGIN_METADATA(IID "cvcorp.cloudviewer.plugin.qMultiViewRecon" FILE
                          "../info.json")

public:
    explicit qMultiViewRecon(QObject* parent = nullptr);
    ~qMultiViewRecon() override;

    void onNewSelection(const ccHObject::Container& selectedEntities) override;
    QList<QAction*> getActions() override;
    /** Release retained AICore GPU contexts and workers before the
     *  application tears down shared Metal/ggml backend state. */
    void stop() override;
    /** Headless CLI: registers -MULTI_VIEW_RECONSTRUCT (multi-view
     *  reconstruction, merged world-frame PLY + RESULT_JSON). */
    void registerCommands(ccCommandLineInterface* cmd) override;

private slots:
    void showDialog();
    void cancelTask();
    void continueLoop(int morePasses);
    void importSceneZip();
    void onRunRequested(const MultiViewReconDialog::Settings& settings);
    void onLoopAutoSaveChanged(bool enabled, const QString& dir);
    void onAutoSaveConfigRequestedFromStudio(bool enabled, const QString& dir);
    void onResultReady(const MultiViewReconResult& result);
    void onTaskFinished(bool success);
    void onWorkerProgress(int current, int total, const QString& stage);

private:
    struct LoopStateCache {
        bool valid = false;
        struct aicore_multi_view_recon_ctx* ctx = nullptr;
        QString statePath;
        QString metaPath;
        MultiViewReconLoopState::StateMetadata expected;
        QString modelDigest;
        QString inputDigest;
        ccHObject* rootGroup = nullptr;
        ccHObject* passFolder = nullptr;
        QString modelTag;
        CCVector3d globalShift;
    };

    void executeTask(const MultiViewReconDialog::Settings& settings);
    MultiViewReconWorker::Settings buildWorkerSettings(
            const MultiViewReconDialog::Settings& settings, bool continuation);
    void startWorker(const MultiViewReconWorker::Settings& ws,
                     bool continuation);
    void addResultToDb(const MultiViewReconResult& result);
    void handleContinueResult(const MultiViewReconResult& result);
    ccHObject* addLoopPassGroup(
            const MultiViewReconResult& result,
            const MultiViewReconLoopPass& pass,
            const QString& modelTag,
            const CCVector3d& globalShift,
            bool isStop,
            const MultiViewReconLoopFilter::Filters& displayFilters);
    void clearLoopCache();
    void releaseRuntimeResources();
    bool loopStateCacheUsable(QString* reason) const;
    void applyAutoSaveConfig(bool enabled, const QString& dir);
    void autoSaveCurrentLoopResult();
    MultiViewReconLoopExport::RunFolderOptions loopRunFolderOptions(
            const MultiViewReconResult& result) const;
    QString makeTempStatePath(const QString& suffix) const;
    void ensureSceneStudio();
    void ensureLoopStudio();
    /** Turns db:// entries of the shared input list into staged PNG files
     *  (one export per DB image) and returns the resolved run paths. */
    bool resolveInputPaths(MultiViewReconDialog::Settings& settings);
    void clearStagedInputFiles();
    ccImage* findDbImage(const QString& name) const;
    QStringList selectedDbImageNames() const;
    void refreshDbImages();

    QAction* m_action = nullptr;
    MultiViewReconDialog* m_dialog = nullptr;
    MultiViewReconWorker* m_worker = nullptr;
    MultiViewReconSceneStudio* m_sceneStudio =
            nullptr;  // Pi4 scene dock (lazy)
    MultiViewReconLoopStudio* m_loopStudio =
            nullptr;  // LoopMap iteration dock (lazy)
    bool m_showSceneStudio =
            false;  // raise the dock once the group is in the DB
    MultiViewReconDialog::Settings m_currentSettings;
    bool m_workerIsContinuation = false;
    bool m_lastTaskLoopMap = false;
    LoopStateCache m_loopCache;
    QString m_pendingStatePath;
    QString m_pendingStateMetaPath;
    QStringList m_stagedInputFiles;
    ccHObject::Container m_selectedEntities;
};
