// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <CVGeom.h>
#include <ecvColorTypes.h>

#include <QDockWidget>
#include <QElapsedTimer>
#include <QPointer>
#include <QTimer>
#include <QVector>
#include <cstdint>
#include <memory>

#include "MultiViewReconScene.h"

class ccHObject;
class ccPointCloud;
class ccPolyline;
class ecvMainAppInterface;
class MultiViewReconSceneOverlay;
class QAction;
class QCheckBox;
class QComboBox;
class QLabel;
class QSlider;
class QPushButton;

/** Pi4 scene studio: the official Pi4 Space viewer (viewer/app.js) as a
 *  dock - frame playback with progressive build, current-frame highlight,
 *  motion-visibility scopes, geometry-confidence / point-budget filters and
 *  the point-trajectory layer (track count, trail duration, confidence).
 *
 *  The entities are a FIXED object pool: per-frame static clouds, two
 *  dynamic clouds (current frame / the rest of the scope), one polyline per
 *  trail segment and one head cloud. A
 *  tick only rewrites cloud contents / visibility (no DB-tree insertions),
 *  so playback never triggers tree updates. ccGenericPointCloud cannot mask
 *  single points, which is why filtered points are rebuilt into the pool
 *  instead of toggled. */
class MultiViewReconSceneStudio : public QDockWidget {
    Q_OBJECT

public:
    explicit MultiViewReconSceneStudio(ecvMainAppInterface* app,
                                       QMainWindow* parent);
    ~MultiViewReconSceneStudio() override;

    /** Detaches from every entity (the caller deletes them). */
    void reset();
    /** Creates the studio entities of \p scene under \p rootGroup (not yet
     *  in the DB; the caller adds the group). \p cameraFolder (may be null)
     *  is toggled by the "Camera views" switch. */
    bool setScene(const MultiViewReconScene::Scene& scene,
                  ccHObject* rootGroup,
                  const QString& modelTag,
                  const CCVector3d& globalShift,
                  ccHObject* cameraFolder,
                  QString* error);
    bool hasScene() const { return m_scene != nullptr; }

    /** Playback / camera view API: the render-window overlay is a view +
     *  controller of this state, the studio stays its single owner. */
    int currentFrame() const { return m_current; }
    int frameCount() const { return m_scene ? m_scene->frameCount : 0; }
    bool isPlaying() const { return m_playing; }
    double speed() const { return m_speed; }
    bool hasCameras() const { return m_scene && m_scene->hasCameras; }
    bool followCamera() const;
    /** One-click chrome switch: hides / restores the dock and every overlay
     *  panel. The toggle lives on the plugin dialog's pi4 page and in the
     *  main-window toolbar popup menu (the render window keeps no persistent
     *  control). Playback keeps running while the chrome is hidden. */
    bool chromeVisible() const { return m_chromeVisible; }
    /** The unified pi4 UI switch published to the main-window toolbar popup
     *  menu in place of Qt's auto-generated dock toggle, so both entry points
     *  drive the same state as chromeVisible(). */
    QAction* pi4UiAction() const { return m_pi4UiAction; }
    qint64 visiblePoints() const { return m_visiblePoints; }
    int framesLoaded() const { return m_framesLoaded; }
    const MultiViewReconScene::Scene* scene() const { return m_scene.get(); }
    /** Current follow-camera goal (diagnostics / tests): eye = c2w
     *  translation, forward = +Z column, up = -Y column. False when the
     *  current frame has no valid pose. */
    bool cameraGoal(CCVector3d* eye, CCVector3d* forward, CCVector3d* up) const;
    /** Official CameraLayer frustum world scale: min(.025, max(0, depth) *
     *  .008) - depth-proportional until the cap (constant on-screen size). */
    static double frustumWorldScale(double depth);

public slots:
    void setCurrent(int frame);
    void setPlaying(bool playing);
    void setSpeed(double speed);
    /** Official Follow camera switch (smooth pose chase of the current
     *  frame). No-op without camera poses. */
    void setFollowCamera(bool on);
    /** Official ENTER CAMERA: capture the current camera-to-focal distance
     *  as the follow distance and enable follow. \p immediate snaps onto the
     *  frame pose (official open()); the default glides from the current view
     *  (official button onchange). */
    void enterCamera(bool immediate = false);
    /** Shows / hides the dock and the overlay panels (one-click chrome). */
    void setChromeVisible(bool visible);
    /** Official scrub contract (app.js beginScrub / endScrub): dragging the
     *  timeline pauses playback and enters the camera; releasing resumes
     *  playback when it was running before the drag. */
    void beginScrub();
    void endScrub();

signals:
    void logMessage(const QString& msg);
    void currentChanged(int frame);
    void playingChanged(bool playing);
    void speedChanged(double speed);
    void followChanged(bool on);
    /** Chrome visibility changed (the dialog's pi4 toggle stays in sync). */
    void chromeChanged(bool visible);
    /** VISIBLE POINTS / FRAMES LOADED changed (overlay + dock labels). */
    void countersChanged();
    /** setScene / reset: the overlay (re)builds or hides. */
    void sceneChanged();

private slots:
    void tick();
    void cameraTick();
    void syncActiveView();
    void applyVisibility();
    void rebuildStaticClouds();
    void setPointSize(double size);
    void setOpacity(double opacity);
    void exportPly();
    void exportSceneZip();

private:
    void buildUi();
    /** Schedules the next playback tick; \p workMs is the GUI work the
     *  current tick already spent, subtracted so the frame period stays on
     *  the source timestamps instead of drifting by the paint cost. */
    void scheduleNextFrame(qint64 workMs = 0);
    void updatePreview();
    void applyStyle();
    /** Static-cloud rewrite without any paint (budget + fill + style). */
    void fillStaticClouds();
    /** Visibility / dynamic / track / preview paint WITHOUT the DB-liveness
     *  gate: setScene composes it while the caller still owns the group
     *  (pre-addToDB); every post-staging path goes through applyVisibility. */
    void paintVisibility();
    /** Trail segments (maximal valid runs) of track \p q at the current
     *  frame: official valid && confidence >= threshold inside the window. */
    QVector<QVector<int>> trailSegments(int q) const;
    void rebuildTracks();
    /** Direct slider / toggle entry: rebuild the track layer (optionally
     *  the heads) and own the draw gate + view refresh that the playback
     *  ecvRedrawScope provides on the tick path. */
    void refreshTrackLayer(bool withHeads);
    void rebuildDynamic();
    void rebuildHeads();
    /** Rewrites the static points of frame \p g into \p cloud from the
     *  precomputed kept indices, with the x1.6 highlight when asked. */
    void fillFrameCloud(ccPointCloud* cloud, int g, bool highlight);
    /** One gate walk per budget / confidence change: per-frame kept
     *  static / dynamic / native-dynamic indices + dynamic base RGB. */
    void precomputeKept();
    ecvColor::Rgb frameRgb(int g, int k, bool highlight) const;
    /** Frames the current motion scope draws in the dynamic cloud. */
    QVector<int> dynamicFrames() const;
    ccPointCloud* makeCloud(const QString& name);
    ccPolyline* makePolyline(const QString& name);
    bool entitiesAlive() const;
    /** Official camera goal of the current frame: eye = c2w translation,
     *  forward = +Z column, up = -Y column (VtkColmap convention, same
     *  local space as the rendered scene points). */
    void updateCameraGoal();
    /** Official window shortcuts (Space / Left / Right / Shift+F / R)
     *  registered in the central ecvKeySequences registry (plugin category)
     *  so they join the shortcut settings dialog and its conflict
     *  arbitration. */
    void registerCommands();
    /** Official keydown input guard: focused text / choice / button widgets
     *  keep the key (INPUT / SELECT / TEXTAREA / BUTTON in app.js). */
    bool shortcutInputFocused() const;
    /** Official ArrowLeft / ArrowRight: pause, enter camera, step clamped. */
    void stepFrame(int delta);
    /** Official fitCloud(reset): stop follow, optional re-orient onto the
     *  current frame view direction, then fit the scene bounds. */
    void fitScene(bool resetView);
    /** Official CameraLayer appearance: HSL gradient over the trajectory,
     *  current-frame emphasis (.85/.65) vs dimmed (.4/.65), and the followed
     *  camera hidden while follow is on. */
    void updateCameraLayer();
    /** Point size of static frame \p g with the official x1.6 emphasis on
     *  the highlighted current frame. */
    unsigned framePointSize(int g) const;
    /** Drives the active 3D view from the smoothed pose (one redraw). */
    void applyCameraPose();
    void attachCameraView(QWidget* widget);
    void detachCameraView();
    void attachOverlay();
    /** Recomputes VISIBLE POINTS / FRAMES LOADED and emits on change. */
    void updateCounters(qint64 dynamicVisible);
    bool eventFilter(QObject* watched, QEvent* event) override;

    ecvMainAppInterface* m_app = nullptr;
    QMainWindow* m_mainWindow = nullptr;

    std::shared_ptr<const MultiViewReconScene::Scene> m_scene;
    ccHObject* m_rootGroup = nullptr;    // owned by the DB
    ccHObject* m_frameFolder = nullptr;  // children of m_rootGroup
    ccHObject* m_trackFolder = nullptr;
    ccHObject* m_cameraFolder = nullptr;
    QVector<ccPointCloud*> m_frameClouds;
    ccPointCloud* m_dynamicCloud = nullptr;         // scope minus current
    ccPointCloud* m_dynamicCurrentCloud = nullptr;  // emphasized current
    QVector<ccPolyline*> m_trackPolys;       // grown on demand, never shrunk
    QVector<ccPointCloud*> m_trackVertices;  // vertices cloud of each polyline
    ccPointCloud* m_headCloud = nullptr;
    QString m_modelTag;
    CCVector3d m_globalShift;

    // Viewer state (official defaults).
    int m_current = 0;
    int m_pointBudget = MultiViewReconScene::kDefaultPointBudget;
    float m_confThreshold = MultiViewReconScene::kPointConfidenceThreshold;
    float m_trackConfidence = MultiViewReconScene::kTrackConfidenceThreshold;
    int m_trackCount = MultiViewReconScene::kDefaultTrackCount;
    double m_trailSeconds = MultiViewReconScene::kDefaultTrailSeconds;
    int m_motionScope = 0;  // 0 current, 1 current-only, 2 all, 3 hidden
    QVector<int> m_queryRanks;
    QVector<quint8> m_queryColors;
    // Per-frame local indices kept by the point budget (empty = all).
    QVector<QVector<int>> m_budgetLocal;
    // Precomputed per-frame kept point indices (budget + confidence split
    // by motion): a tick writes buffers directly, no per-point gate.
    QVector<QVector<int>> m_staticKept;         // motion == 0
    QVector<QVector<int>> m_dynamicKept;        // motion != 0
    QVector<QVector<int>> m_dynamicNativeKept;  // motion & 1
    QVector<QVector<quint8>> m_dynamicRgb;      // base RGB, aligned with kept
    QTimer m_timer;
    bool m_playing = false;
    bool m_scrubActive = false;
    bool m_scrubResume = false;
    bool m_chromeVisible = true;
    // Unified pi4 UI switch (dock + overlay chrome); also the popup-menu entry.
    QAction* m_pi4UiAction = nullptr;
    double m_speed = 1.0;
    double m_pointSize = MultiViewReconScene::kDefaultPointSize;
    double m_opacity = 1.0;

    // Follow camera (official camera-follow.js): independent ~60 fps
    // smoothing, decoupled from the playback tick.
    QTimer m_cameraTimer;
    QElapsedTimer m_cameraClock;
    CCVector3d m_goalEye;
    CCVector3d m_goalForward;
    CCVector3d m_goalUp;
    double m_goalQuat[4] = {1, 0, 0, 0};
    bool m_cameraGoalValid = false;
    CCVector3d m_smoothEye;
    double m_smoothQuat[4] = {1, 0, 0, 0};
    bool m_cameraSmoothValid = false;
    double m_followDistance = 10.0;
    // Official SmoothCameraFollower.distance: live camera-to-target distance,
    // recaptured on every setView and lerped toward m_followDistance.
    double m_smoothDistance = 1.0;
    QPointer<QWidget> m_cameraViewWidget;
    // Central-registry shortcut commands (enabled only while a scene lives).
    QVector<QAction*> m_sceneCommands;
    // Active-view watch: re-hosts the overlay / camera filter when the
    // user switches 3D windows.
    QTimer m_viewTimer;
    QPointer<MultiViewReconSceneOverlay> m_overlay;
    qint64 m_visiblePoints = 0;
    int m_framesLoaded = 0;

    // Controls.
    QPushButton* m_playButton = nullptr;
    QSlider* m_frameSlider = nullptr;
    QLabel* m_frameLabel = nullptr;
    QComboBox* m_speedCombo = nullptr;
    QCheckBox* m_cameraViews = nullptr;
    QCheckBox* m_progressive = nullptr;
    QCheckBox* m_highlight = nullptr;
    QCheckBox* m_trajectories = nullptr;
    QCheckBox* m_followCamera = nullptr;
    QLabel* m_visibleLabel = nullptr;
    QLabel* m_framesLoadedLabel = nullptr;
    QSlider* m_pointSizeSlider = nullptr;
    QLabel* m_pointSizeLabel = nullptr;
    QSlider* m_opacitySlider = nullptr;
    QLabel* m_opacityLabel = nullptr;
    QComboBox* m_motionScopeCombo = nullptr;
    QSlider* m_confSlider = nullptr;
    QLabel* m_confLabel = nullptr;
    QSlider* m_budgetSlider = nullptr;
    QLabel* m_budgetLabel = nullptr;
    QSlider* m_trackCountSlider = nullptr;
    QLabel* m_trackCountLabel = nullptr;
    QSlider* m_trailSlider = nullptr;
    QLabel* m_trailLabel = nullptr;
    QSlider* m_trackConfSlider = nullptr;
    QLabel* m_trackConfLabel = nullptr;
    QCheckBox* m_fullTrajectories = nullptr;
    QPushButton* m_exportPlyButton = nullptr;
    QPushButton* m_exportZipButton = nullptr;
    QLabel* m_statusLabel = nullptr;
};
