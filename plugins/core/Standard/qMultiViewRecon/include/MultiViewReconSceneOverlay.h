// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QPixmap>
#include <QPointer>
#include <QWidget>

class MultiViewReconSceneStudio;
class QComboBox;
class QFrame;
class QHBoxLayout;
class QLabel;
class QPushButton;
class QSlider;

/** Official Pi4 Space viewer chrome (viewer/app.js + index.html) layered
 *  OVER the 3D render window: top-right INPUT RGB picture-in-picture with
 *  ENTER CAMERA, bottom thumbnail timeline (play / seek / speed / frame
 *  count) and bottom-left VISIBLE POINTS / FRAMES LOADED counters.
 *
 *  Pure view + controller: every action forwards to the studio (the single
 *  playback-state owner) and every refresh is driven by studio signals.
 *  The host is a native QVTKOpenGLNativeWidget, so the overlay container
 *  is a native child window (WA_NativeWindow + raise) whose geometry is
 *  synced through an event filter on the host. The controller itself is a
 *  child of the studio (its lifetime owner); the destructor detaches the
 *  host filter and deletes the panels so studio teardown leaves no chrome
 *  behind. */
class MultiViewReconSceneOverlay : public QWidget {
    Q_OBJECT

public:
    MultiViewReconSceneOverlay(MultiViewReconSceneStudio* studio,
                               QWidget* host);
    ~MultiViewReconSceneOverlay() override;

    /** Moves the overlay onto another 3D view widget (view switch). */
    void rehost(QWidget* host);
    /** Hides and detaches the host event filter (studio reset). */
    void detach();
    /** One-click chrome: shows / hides the PiP, timeline and counter panels.
     *  Nothing stays on the render window when hidden - the toggle lives on
     *  the plugin dialog's pi4 page (driven by the studio, the chrome-state
     *  owner). */
    void setPanelsVisible(bool visible);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private slots:
    void refreshCurrent(int frame);
    void refreshPlaying(bool playing);
    void refreshSpeed(double speed);
    void refreshCounters();
    void refreshScene();

private:
    void buildUi();
    void syncGeometry();
    void layoutPanels();
    void rebuildThumbnails();
    void refreshPip(int frame);

    MultiViewReconSceneStudio* m_studio = nullptr;
    // The host view widget dies in the MainWindow destructor body, BEFORE
    // this child-of-studio controller is destroyed as a dialog child; the
    // panels are native children of the host and die with it. Weak refs
    // keep detach/refresh safe during app exit (dangling raw pointers
    // here caused SIGBUS/SIGSEGV in removeEventFilter / setChecked).
    QPointer<QWidget> m_host;

    // Top-right INPUT RGB panel.
    QPointer<QFrame> m_pipPanel;
    QLabel* m_pipTitle = nullptr;
    QLabel* m_pipImage = nullptr;
    QPushButton* m_enterCamera = nullptr;

    // Bottom timeline bar.
    QPointer<QFrame> m_timeline;
    QPushButton* m_playButton = nullptr;
    QWidget* m_thumbStrip = nullptr;
    QHBoxLayout* m_thumbLayout = nullptr;
    QVector<QLabel*> m_thumbs;
    QVector<int> m_thumbFrames;
    QSlider* m_seekSlider = nullptr;
    QComboBox* m_speedCombo = nullptr;
    QLabel* m_frameCount = nullptr;

    // Bottom-left counters.
    QPointer<QFrame> m_counterPanel;
    QLabel* m_visibleLabel = nullptr;
    QLabel* m_framesLabel = nullptr;

    bool m_panelsVisible = true;

    // PiP frames pre-scaled once per scene load (playback ticks only swap
    // cached pixmaps); index of the highlighted thumbnail (-1 = none).
    QVector<QPixmap> m_pipCache;
    int m_currentThumb = -1;
};