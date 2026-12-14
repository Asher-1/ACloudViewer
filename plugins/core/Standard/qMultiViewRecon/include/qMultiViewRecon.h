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
#include "MultiViewReconWorker.h"

class ccImage;
class ccCommandLineInterface;
class MultiViewReconSceneStudio;

class qMultiViewRecon : public QObject, public ccStdPluginInterface {
    Q_OBJECT
    Q_INTERFACES(ccPluginInterface ccStdPluginInterface)
    Q_PLUGIN_METADATA(IID "cvcorp.cloudviewer.plugin.qMultiViewRecon" FILE
                          "../info.json")

public:
    explicit qMultiViewRecon(QObject* parent = nullptr);

    void onNewSelection(const ccHObject::Container& selectedEntities) override;
    QList<QAction*> getActions() override;
    /** Headless CLI: registers -MULTI_VIEW_RECONSTRUCT (multi-view
     *  reconstruction, merged world-frame PLY + RESULT_JSON). */
    void registerCommands(ccCommandLineInterface* cmd) override;

private slots:
    void showDialog();
    void executeTask(const MultiViewReconDialog::Settings& settings);
    void cancelTask();
    void importSceneZip();
    void onResultReady(const MultiViewReconResult& result);
    void onTaskFinished(bool success);
    void onWorkerProgress(int current, int total);

private:
    void addResultToDb(const MultiViewReconResult& result);
    void ensureSceneStudio();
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
    bool m_showSceneStudio =
            false;  // raise the dock once the group is in the DB
    MultiViewReconDialog::Settings m_currentSettings;
    QStringList m_stagedInputFiles;
    ccHObject::Container m_selectedEntities;
};
