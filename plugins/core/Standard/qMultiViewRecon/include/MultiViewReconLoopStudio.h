// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <CVGeom.h>

#include <QDockWidget>
#include <QFutureWatcher>
#include <QTimer>
#include <QVariant>
#include <QVector>

#include "MultiViewReconLoopExport.h"
#include "MultiViewReconLoopFilter.h"
#include "MultiViewReconWorker.h"

class ccCameraSensor;
class ccHObject;
class ccPointCloud;
class ccPolyline;
class ecvMainAppInterface;
class ecvModelDownloader;
class QCheckBox;
class QComboBox;
class QLabel;
class QMainWindow;
class QPushButton;
class QSlider;
class QSpinBox;

/** LoopMap iteration studio: the upstream Gradio viewer's pass playback as a
 *  dock. Steps through the decoded refinement passes (K slider + Play, speed,
 *  point size / opacity, camera frustums) and exports the selected pass as
 *  NumPy (.npz), 3D scene (.glb), COLMAP (.zip), TUM trajectory (.txt) or the
 *  SLAM trajectory (.npz), matching loopmap-ggml demo/README.md.
 *
 *  The pass clouds/camera sensors are created by the plugin's DB export under
 *  the run group; playback only toggles their visibility/style (no DB-tree
 *  mutations during a tick). */
class MultiViewReconLoopStudio : public QDockWidget {
    Q_OBJECT

public:
    explicit MultiViewReconLoopStudio(ecvMainAppInterface* app,
                                      QMainWindow* parent = nullptr);
    ~MultiViewReconLoopStudio() override;

    /** Attaches one LoopMap result. \p passFolder is the
     *  MultiViewReconPasses_* group built by the DB export (built for every
     *  LoopMap decoded pass, including a single K_stop pass); \p rootGroup is
     *  its DB owner. */
    bool setPasses(const MultiViewReconResult& result,
                   ccHObject* rootGroup,
                   ccHObject* passFolder,
                   const QString& modelTag,
                   const CCVector3d& globalShift);
    /** Continue-the-loop append: merges the continuation delta's new passes
     *  (old pass records stay untouched), relabels K_stop to the merged
     *  highest step and rescans the existing pass folder. Playback state
     *  (currentIndex, playing, speed, showCameras, frame selection, filters)
     *  is preserved. */
    bool appendResult(const MultiViewReconResult& delta);
    void reset();

    bool hasPasses() const {
        return m_hasResult && !m_result.loopPasses.isEmpty();
    }
    int passCount() const { return m_result.loopPasses.size(); }
    int currentIndex() const { return m_current; }
    int currentStep() const;
    const MultiViewReconLoopPass* currentPass() const;
    bool isPlaying() const { return m_playing; }
    bool showCameras() const;
    int frameIndex() const { return m_frameIndex; }
    QString modelTag() const { return m_modelTag; }
    const MultiViewReconResult* result() const { return &m_result; }
    /** True when the in-memory result has neither been exported nor landed in
     *  a valid auto-save folder. */
    bool needsOverwritePrompt() const;
    bool overwritePromptVisible() const;
    /** The plugin mirrors the Dialog auto-save settings/status here. */
    void setAutoSaveConfig(bool enabled, const QString& dir);
    void notifyAutoSaveResult(bool ok,
                              const QString& dir,
                              const QString& error);
    bool autoSaveEnabled() const { return m_autoSaveEnabled; }
    QString autoSaveDir() const { return m_autoSaveDir; }
    bool autoSaved() const { return m_autoSaved; }
    bool exported() const { return m_exported; }
    /** External (new Run) overwrite prompt request; resolves through
     *  overwriteRunConfirmed when the user picks Export or Continue. */
    void requestOverwritePromptForRun();

public slots:
    void setCurrent(int index);
    void setPlaying(bool playing);
    void setShowCameras(bool on);
    void beginScrub();
    void endScrub();
    /** RPC/test driving (agent integration): drive the same controls a user
     *  clicks (Play button, pass slider, show-cameras toggle, display sliders)
     *  and export the selected pass without a modal file dialog. */
    Q_INVOKABLE void rpcSetPlaying(const QVariant& playing);
    Q_INVOKABLE void rpcSetPass(const QVariant& index);
    Q_INVOKABLE void rpcSetShowCameras(const QVariant& on);
    /** Frames dropdown (Gradio parity): -1 / "All" shows every view, 0..V-1
     *  or "<index>[: name]" restricts the viewer points (and GLB) to one
     *  frame; COLMAP ignores frame selection. */
    Q_INVOKABLE void rpcSetFrame(const QVariant& frame);
    /** Upstream Continue the loop: run further passes from the shown run
     *  (fresh loop to done + more passes, preserving already decoded passes
     *  and the page's Decode all passes setting). */
    Q_INVOKABLE void rpcContinueLoop(const QVariant& morePasses);
    Q_INVOKABLE void rpcSetDisplay(const QVariant& pointSize,
                                   const QVariant& opacity);
    /** Viewer display filters (Gradio parity): JSON object / map with
     *  maskSky, filterBlack, filterWhite, filterEdges booleans. */
    Q_INVOKABLE void rpcSetFilters(const QVariant& config);
    Q_INVOKABLE void rpcExportPass(const QVariant& format,
                                   const QVariant& path);
    /** Exports every available format for the selected pass into \p dir
     *  (equivalent to Export choosing all formats). */
    Q_INVOKABLE void rpcExportCurrentAll(const QVariant& dir);
    /** Enables/disables the LoopMap run-folder auto-save at runtime
     *  (QVariantMap/JSON {enabled, dir}); the plugin updates the Dialog
     *  controls and saves the current result when enabled. */
    Q_INVOKABLE void rpcSetAutoSave(const QVariant& config);
    /** Resolves the non-blocking overwrite banner from automation. */
    Q_INVOKABLE void rpcConfirmOverwrite();
    Q_INVOKABLE void rpcCancelOverwrite();
    /** Writes a "[MultiViewRecon][LoopStudio] state: {...}" line to the
     *  console log (CVLog) for automation polling. */
    Q_INVOKABLE void rpcReportState();

signals:
    void logMessage(const QString& message);
    void passChanged(int index);
    void continueLoopRequested(int morePasses);
    void overwriteRunConfirmed();
    void autoSaveConfigRequested(bool enabled, const QString& dir);

private slots:
    void tick();
    void applyStyle();
    void applyVisibility();
    void applyViewerFilters();
    void onSkyDownloadFinished(bool ok, const QString& destPath);
    void onSkyMasksFinished();
    void updateLabels();
    void exportCurrent();
    void onOverwriteExport();
    void onOverwriteConfirm();
    void onOverwriteCancel();

private:
    struct SkyMaskJob {
        bool ok = false;
        QString error;
        QVector<quint8> masks;
        quint64 generation = 0;
    };

    bool entitiesAlive() const;
    void updateExportAvailability();
    bool restorePassFolder();
    void refreshPassEntitiesFromFolder();
    void updateAutoSaveStatus();
    void showOverwriteBanner(int reason, int morePasses);
    void hideOverwriteBanner();
    bool exportCurrentPassAll(const QString& dir, QString* error);
    MultiViewReconLoopExport::ExportOptions exportOptionsFor(
            MultiViewReconLoopExport::Format format,
            const MultiViewReconLoopPass& pass) const;
    bool exportPassToFile(MultiViewReconLoopExport::Format format,
                          const QString& path,
                          QString* error);
    MultiViewReconLoopFilter::Filters currentFilters() const;
    void ensureSkyDownloader();
    void startSkyMaskPreparation();
    void startSkyMaskCompute(const QString& modelPath);
    void rebuildPassCloud(int index,
                          const MultiViewReconLoopFilter::Filters& filters);

    ecvMainAppInterface* m_app = nullptr;
    QMainWindow* m_mainWindow = nullptr;
    MultiViewReconResult m_result;
    bool m_hasResult = false;
    ccHObject* m_rootGroup = nullptr;
    ccHObject* m_passFolder = nullptr;
    QVector<ccHObject*> m_passGroups;
    QVector<ccPointCloud*> m_passClouds;
    QVector<QVector<ccCameraSensor*>> m_passCameras;
    QVector<ccPolyline*> m_passTrajectories;
    QLabel* m_trajectoryLegend = nullptr;
    QString m_modelTag;
    CCVector3d m_globalShift;

    QTimer m_timer;
    bool m_playing = false;
    bool m_scrubActive = false;
    bool m_scrubResume = false;
    int m_current = 0;
    int m_frameIndex = -1;
    double m_speed = 1.0;
    double m_pointSize = 2.0;
    double m_opacity = 1.0;
    QString m_lastExportDir;

    // Export / auto-save / overwrite-prompt state.
    enum OverwriteReason {
        OverwriteNone = 0,
        OverwriteContinue = 1,
        OverwriteRun = 2
    };
    int m_overwriteReason = OverwriteNone;
    int m_pendingMorePasses = 1;
    bool m_exported = false;
    bool m_autoSaveEnabled = false;
    QString m_autoSaveDir;
    bool m_autoSaved = false;

    // Controls.
    QPushButton* m_playButton = nullptr;
    QSlider* m_passSlider = nullptr;
    QLabel* m_passLabel = nullptr;
    QComboBox* m_speedCombo = nullptr;
    QCheckBox* m_showCamerasCheck = nullptr;
    QLabel* m_statsLabel = nullptr;
    QLabel* m_detailLabel = nullptr;
    QSlider* m_pointSizeSlider = nullptr;
    QLabel* m_pointSizeLabel = nullptr;
    QSlider* m_opacitySlider = nullptr;
    QLabel* m_opacityLabel = nullptr;
    QCheckBox* m_maskSkyCheck = nullptr;
    QCheckBox* m_filterBlackCheck = nullptr;
    QCheckBox* m_filterWhiteCheck = nullptr;
    QCheckBox* m_filterEdgesCheck = nullptr;
    QComboBox* m_frameCombo = nullptr;
    QSpinBox* m_morePassesSpin = nullptr;
    QPushButton* m_continueButton = nullptr;
    QComboBox* m_exportFormatCombo = nullptr;
    QPushButton* m_exportButton = nullptr;
    QLabel* m_statusLabel = nullptr;
    QLabel* m_autoSaveStatusLabel = nullptr;
    QWidget* m_overwriteBanner = nullptr;
    QLabel* m_overwriteLabel = nullptr;
    QPushButton* m_overwriteExportButton = nullptr;
    QPushButton* m_overwriteConfirmButton = nullptr;
    QPushButton* m_overwriteCancelButton = nullptr;

    // Viewer display filter state (upstream loopmap.utils filters).
    QVector<quint8> m_nonSkyMasks;
    bool m_skyMasksReady = false;
    bool m_skyBusy = false;
    bool m_skyDownloading = false;
    bool m_skyUnavailable = false;
    QString m_skyStatus;
    ecvModelDownloader* m_skyDownloader = nullptr;
    QFutureWatcher<SkyMaskJob>* m_skyWatcher = nullptr;
    quint64 m_resultGeneration = 0;
    quint64 m_filterEpoch = 1;
    QVector<quint64> m_passCloudEpoch;
};
