// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconSceneOverlay.h"

#include <QComboBox>
#include <QEvent>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QPixmap>
#include <QPushButton>
#include <QResizeEvent>
#include <QSlider>
#include <QVBoxLayout>
#include <algorithm>

#include "MultiViewReconSceneStudio.h"

namespace {

// Official viewer chrome: dark translucent-looking panels (opaque native
// child windows - a full-size transparent container cannot composite over
// a QVTKOpenGLNativeWidget without an X compositor).
const char* kPanelStyle =
        "QFrame#multiViewReconPanel {"
        " background: rgba(12, 16, 24, 235);"
        " border: 1px solid rgba(120, 140, 170, 90);"
        " border-radius: 6px; }"
        "QLabel { color: #dfe7f2; background: transparent; }"
        "QPushButton { color: #eaf1fa; background: rgba(46, 58, 78, 220);"
        " border: 1px solid rgba(120, 140, 170, 110); border-radius: 4px;"
        " padding: 3px 10px; }"
        "QPushButton:hover { background: rgba(66, 82, 108, 230); }"
        "QPushButton:disabled { color: #7a8698; }"
        "QComboBox { color: #eaf1fa; background: rgba(46, 58, 78, 220);"
        " border: 1px solid rgba(120, 140, 170, 110); border-radius: 4px;"
        " padding: 2px 6px; }"
        "QSlider::groove:horizontal { height: 4px;"
        " background: rgba(120, 140, 170, 110); border-radius: 2px; }"
        "QSlider::handle:horizontal { width: 12px; margin: -5px 0;"
        " background: #9fc1e8; border-radius: 6px; }";

constexpr int kPipWidth = 320;
constexpr int kPipImageHeight = 171;
constexpr int kTimelineHeight = 100;
constexpr int kMargin = 12;
constexpr int kMaxThumbs = 24;
constexpr int kThumbWidth = 64;
constexpr int kThumbHeight = 36;

QFrame* makePanel(QWidget* host) {
    auto* panel = new QFrame(host);
    panel->setObjectName(QStringLiteral("multiViewReconPanel"));
    panel->setStyleSheet(QLatin1String(kPanelStyle));
    panel->setAttribute(Qt::WA_NativeWindow);
    panel->setAttribute(Qt::WA_TranslucentBackground, false);
    return panel;
}

}  // namespace

MultiViewReconSceneOverlay::MultiViewReconSceneOverlay(
        MultiViewReconSceneStudio* studio, QWidget* host)
    : QWidget(studio), m_studio(studio), m_host(host) {
    // The controller is owned by the studio (its lifetime owner) and never
    // paints: the panels are independent native child windows of the GL
    // host, stacked above its surface.
    hide();
    resize(0, 0);
    buildUi();
    if (m_host) m_host->installEventFilter(this);
    connect(m_studio, &MultiViewReconSceneStudio::currentChanged, this,
            &MultiViewReconSceneOverlay::refreshCurrent);
    connect(m_studio, &MultiViewReconSceneStudio::playingChanged, this,
            &MultiViewReconSceneOverlay::refreshPlaying);
    connect(m_studio, &MultiViewReconSceneStudio::speedChanged, this,
            &MultiViewReconSceneOverlay::refreshSpeed);
    connect(m_studio, &MultiViewReconSceneStudio::countersChanged, this,
            &MultiViewReconSceneOverlay::refreshCounters);
    connect(m_studio, &MultiViewReconSceneStudio::sceneChanged, this,
            &MultiViewReconSceneOverlay::refreshScene);
    connect(m_studio, &MultiViewReconSceneStudio::chromeChanged, this,
            &MultiViewReconSceneOverlay::setPanelsVisible);
    refreshScene();
}

MultiViewReconSceneOverlay::~MultiViewReconSceneOverlay() {
    detach();
    // The panels are native children of the GL host, not of this
    // controller: delete them explicitly so studio teardown leaves no
    // chrome (or dangling studio pointers) on the render window.
    delete m_pipPanel;
    delete m_timeline;
    delete m_counterPanel;
}

void MultiViewReconSceneOverlay::buildUi() {
    // ---- top-right INPUT RGB + ENTER CAMERA -----------------------------
    m_pipPanel = makePanel(m_host);
    auto* pipLayout = new QVBoxLayout(m_pipPanel);
    pipLayout->setContentsMargins(8, 6, 8, 8);
    pipLayout->setSpacing(4);
    m_pipTitle = new QLabel(QStringLiteral("INPUT RGB"), m_pipPanel);
    m_pipTitle->setStyleSheet(
            QStringLiteral("font-weight: bold; color: #9fc1e8;"));
    pipLayout->addWidget(m_pipTitle);
    m_pipImage = new QLabel(m_pipPanel);
    m_pipImage->setFixedSize(kPipWidth - 16, kPipImageHeight);
    m_pipImage->setAlignment(Qt::AlignCenter);
    m_pipImage->setStyleSheet(QStringLiteral("background: #05070b;"));
    pipLayout->addWidget(m_pipImage);
    m_enterCamera = new QPushButton(tr("Enter Camera"), m_pipPanel);
    pipLayout->addWidget(m_enterCamera);
    m_pipPanel->setFixedWidth(kPipWidth);
    m_pipPanel->adjustSize();

    // ---- bottom timeline -------------------------------------------------
    m_timeline = makePanel(m_host);
    auto* timelineLayout = new QVBoxLayout(m_timeline);
    timelineLayout->setContentsMargins(8, 6, 8, 6);
    timelineLayout->setSpacing(4);
    m_thumbStrip = new QWidget(m_timeline);
    m_thumbLayout = new QHBoxLayout(m_thumbStrip);
    m_thumbLayout->setContentsMargins(0, 0, 0, 0);
    m_thumbLayout->setSpacing(3);
    m_thumbLayout->addStretch(1);
    m_thumbStrip->setFixedHeight(kThumbHeight + 4);
    timelineLayout->addWidget(m_thumbStrip);
    auto* controlRow = new QHBoxLayout;
    controlRow->setSpacing(8);
    m_playButton = new QPushButton(tr("Play"), m_timeline);
    m_playButton->setCheckable(true);
    m_playButton->setMinimumWidth(72);
    controlRow->addWidget(m_playButton);
    m_seekSlider = new QSlider(Qt::Horizontal, m_timeline);
    m_seekSlider->setMinimum(0);
    m_seekSlider->setMaximum(0);
    controlRow->addWidget(m_seekSlider, 1);
    m_speedCombo = new QComboBox(m_timeline);
    m_speedCombo->addItem(QStringLiteral("0.5x"), 0.5);
    m_speedCombo->addItem(QStringLiteral("1x"), 1.0);
    m_speedCombo->addItem(QStringLiteral("2x"), 2.0);
    m_speedCombo->setCurrentIndex(1);
    controlRow->addWidget(m_speedCombo);
    m_frameCount = new QLabel(QStringLiteral("-"), m_timeline);
    m_frameCount->setMinimumWidth(90);
    m_frameCount->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    controlRow->addWidget(m_frameCount);
    timelineLayout->addLayout(controlRow);
    m_timeline->setFixedHeight(kTimelineHeight);

    // ---- bottom-left counters --------------------------------------------
    m_counterPanel = makePanel(m_host);
    auto* counterLayout = new QVBoxLayout(m_counterPanel);
    counterLayout->setContentsMargins(10, 6, 10, 6);
    counterLayout->setSpacing(2);
    m_visibleLabel = new QLabel(m_counterPanel);
    m_framesLabel = new QLabel(m_counterPanel);
    counterLayout->addWidget(m_visibleLabel);
    counterLayout->addWidget(m_framesLabel);
    m_counterPanel->adjustSize();

    // ---- wiring: everything forwards to the studio -----------------------
    connect(m_playButton, &QPushButton::toggled, m_studio,
            &MultiViewReconSceneStudio::setPlaying);
    connect(m_seekSlider, &QSlider::valueChanged, m_studio,
            &MultiViewReconSceneStudio::setCurrent);
    // Official beginScrub/endScrub: dragging the timeline pauses playback
    // and re-enters the camera; releasing resumes if it was playing.
    connect(m_seekSlider, &QSlider::sliderPressed, m_studio,
            &MultiViewReconSceneStudio::beginScrub);
    connect(m_seekSlider, &QSlider::sliderReleased, m_studio,
            &MultiViewReconSceneStudio::endScrub);
    connect(m_speedCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) {
                m_studio->setSpeed(m_speedCombo->currentData().toDouble());
            });
    connect(m_enterCamera, &QPushButton::clicked, this,
            [this]() { m_studio->enterCamera(); });
}

void MultiViewReconSceneOverlay::rehost(QWidget* host) {
    // Invariant after this call: m_host is the live host AND all three panels
    // exist on it (every refresh/layout slot relies on it).
    const bool panelsAlive = m_pipPanel && m_timeline && m_counterPanel;
    if (host == m_host && panelsAlive) return;
    if (m_host) m_host->removeEventFilter(this);
    m_host = host;
    if (m_host && !panelsAlive) {
        // The previous host died together with its native panel children and
        // every widget inside them: the cached child pointers are dangling.
        // Rebuild the whole chrome on the new host instead of reparenting.
        m_thumbs.clear();
        m_thumbFrames.clear();
        m_currentThumb = -1;
        buildUi();
        if (m_host) m_host->installEventFilter(this);
        refreshScene();
        return;
    }
    // Only the panels move; the controller stays a child of the studio.
    for (QFrame* panel : {m_pipPanel, m_timeline, m_counterPanel}) {
        if (!panel) continue;
        panel->setParent(host);
        panel->setAttribute(Qt::WA_NativeWindow);
    }
    if (m_host) m_host->installEventFilter(this);
    // setParent() makes the panels invisible: restore the chrome state on the
    // new host (a view switch must not silently drop the PiP / timeline).
    setPanelsVisible(m_panelsVisible);
}

void MultiViewReconSceneOverlay::detach() {
    if (m_host) m_host->removeEventFilter(this);
    for (QFrame* panel : {m_pipPanel, m_timeline, m_counterPanel}) {
        if (panel) panel->hide();
    }
    hide();
}

bool MultiViewReconSceneOverlay::eventFilter(QObject* watched, QEvent* event) {
    if (m_host && watched == m_host.data()) {
        switch (event->type()) {
            case QEvent::Resize:
            case QEvent::Show:
            case QEvent::Move:
                syncGeometry();
                break;
            default:
                break;
        }
        return QWidget::eventFilter(watched, event);
    }
    // Thumbnail click -> seek.
    if (event->type() == QEvent::MouseButtonRelease) {
        const int idx = m_thumbs.indexOf(static_cast<QLabel*>(watched));
        if (idx >= 0 && idx < m_thumbFrames.size()) {
            m_studio->setCurrent(m_thumbFrames[idx]);
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}

void MultiViewReconSceneOverlay::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    layoutPanels();
}

void MultiViewReconSceneOverlay::syncGeometry() {
    if (!m_host) return;
    layoutPanels();
    // Native siblings: keep every panel above the GL surface.
    for (QFrame* panel : {m_counterPanel, m_timeline, m_pipPanel}) {
        if (panel && panel->isVisible()) panel->raise();
    }
}

void MultiViewReconSceneOverlay::layoutPanels() {
    if (!m_host) return;
    const int w = m_host->width();
    const int h = m_host->height();
    if (w <= 0 || h <= 0) return;
    m_pipPanel->move(std::max(0, w - m_pipPanel->width() - kMargin), kMargin);
    m_timeline->setGeometry(kMargin, std::max(0, h - kTimelineHeight - kMargin),
                            std::max(0, w - 2 * kMargin), kTimelineHeight);
    m_counterPanel->adjustSize();
    m_counterPanel->move(kMargin,
                         std::max(0, h - kTimelineHeight - kMargin -
                                             m_counterPanel->height() - 8));
}

void MultiViewReconSceneOverlay::rebuildThumbnails() {
    // Panel children die with the host; nothing to rebuild after it.
    if (!m_host) return;
    for (QLabel* thumb : m_thumbs) {
        m_thumbLayout->removeWidget(thumb);
        thumb->removeEventFilter(this);
        thumb->deleteLater();
    }
    m_thumbs.clear();
    m_thumbFrames.clear();
    m_currentThumb = -1;
    const MultiViewReconScene::Scene* scene = m_studio->scene();
    if (scene == nullptr || scene->frameCount <= 0) return;
    // Evenly sampled thumbnails (official strip samples the frame list).
    const int T = scene->frameCount;
    const int count = std::min(T, kMaxThumbs);
    for (int i = 0; i < count; ++i) {
        const int g = count > 1 ? (i * (T - 1)) / (count - 1) : 0;
        auto* thumb = new QLabel(m_thumbStrip);
        thumb->setFixedSize(kThumbWidth, kThumbHeight);
        thumb->setAlignment(Qt::AlignCenter);
        thumb->setStyleSheet(QStringLiteral(
                "background: #05070b; border: 1px solid #3a4658;"));
        if (g < scene->images.size() && !scene->images[g].isNull()) {
            thumb->setPixmap(QPixmap::fromImage(scene->images[g])
                                     .scaled(kThumbWidth - 2, kThumbHeight - 2,
                                             Qt::KeepAspectRatio,
                                             Qt::SmoothTransformation));
        }
        thumb->setCursor(Qt::PointingHandCursor);
        thumb->installEventFilter(this);
        // Insert before the trailing stretch.
        m_thumbLayout->insertWidget(m_thumbLayout->count() - 1, thumb);
        m_thumbs.append(thumb);
        m_thumbFrames.append(g);
    }
}

void MultiViewReconSceneOverlay::refreshPip(int frame) {
    if (!m_host) return;
    const MultiViewReconScene::Scene* scene = m_studio->scene();
    if (scene == nullptr) return;
    QString timecode;
    if (frame < scene->timestamps.size()) {
        timecode = QStringLiteral(" · %1 s").arg(scene->timestamps[frame], 0,
                                                 'f', 2);
    }
    m_pipTitle->setText(QStringLiteral("INPUT RGB%1").arg(timecode));
    if (frame < m_pipCache.size() && !m_pipCache[frame].isNull()) {
        m_pipImage->setPixmap(m_pipCache[frame]);
    } else {
        m_pipImage->clear();
    }
    m_frameCount->setText(
            QStringLiteral("%1 / %2").arg(frame + 1).arg(scene->frameCount));
    // Restyle only the thumbnails whose highlight state changed: a
    // full-strip setStyleSheet per tick re-polishes every widget.
    int current = -1;
    for (int i = 0; i < m_thumbFrames.size(); ++i) {
        if (m_thumbFrames[i] == frame) {
            current = i;
            break;
        }
    }
    if (current != m_currentThumb) {
        if (m_currentThumb >= 0 && m_currentThumb < m_thumbs.size()) {
            m_thumbs[m_currentThumb]->setStyleSheet(QStringLiteral(
                    "background: #05070b; border: 1px solid #3a4658;"));
        }
        if (current >= 0) {
            m_thumbs[current]->setStyleSheet(QStringLiteral(
                    "background: #05070b; border: 2px solid #9fc1e8;"));
        }
        m_currentThumb = current;
    }
}

void MultiViewReconSceneOverlay::refreshCurrent(int frame) {
    if (!m_host) return;
    if (m_seekSlider->value() != frame) {
        m_seekSlider->blockSignals(true);
        m_seekSlider->setValue(frame);
        m_seekSlider->blockSignals(false);
    }
    refreshPip(frame);
}

void MultiViewReconSceneOverlay::refreshPlaying(bool playing) {
    if (!m_host) return;
    m_playButton->blockSignals(true);
    m_playButton->setChecked(playing);
    m_playButton->blockSignals(false);
    m_playButton->setText(playing ? tr("Pause") : tr("Play"));
}

void MultiViewReconSceneOverlay::refreshSpeed(double speed) {
    if (!m_host) return;
    const int idx = m_speedCombo->findData(speed);
    if (idx >= 0 && m_speedCombo->currentIndex() != idx) {
        m_speedCombo->blockSignals(true);
        m_speedCombo->setCurrentIndex(idx);
        m_speedCombo->blockSignals(false);
    }
}

void MultiViewReconSceneOverlay::refreshCounters() {
    if (!m_host) return;
    m_visibleLabel->setText(
            tr("VISIBLE POINTS  %1").arg(m_studio->visiblePoints()));
    m_framesLabel->setText(tr("FRAMES LOADED  %1 / %2")
                                   .arg(m_studio->framesLoaded())
                                   .arg(m_studio->frameCount()));
    m_counterPanel->adjustSize();
    layoutPanels();
}

void MultiViewReconSceneOverlay::refreshScene() {
    if (!m_studio->hasScene() || m_host == nullptr) {
        detach();
        return;
    }
    const int T = m_studio->frameCount();
    m_seekSlider->blockSignals(true);
    m_seekSlider->setMaximum(std::max(0, T - 1));
    m_seekSlider->setValue(m_studio->currentFrame());
    m_seekSlider->blockSignals(false);
    // Official open(): playback needs at least two frames.
    m_playButton->setEnabled(T > 1);
    m_enterCamera->setEnabled(m_studio->hasCameras());
    m_enterCamera->setToolTip(m_studio->hasCameras()
                                      ? tr("Follow the current frame's camera")
                                      : tr("No camera poses in this scene"));
    rebuildThumbnails();
    // Pre-scale the PiP frames once per scene load (the official viewer
    // decodes on open); playback ticks then only swap cached pixmaps.
    m_pipCache.clear();
    if (const MultiViewReconScene::Scene* scene = m_studio->scene()) {
        m_pipCache.reserve(scene->images.size());
        for (const QImage& image : scene->images) {
            m_pipCache.append(image.isNull()
                                      ? QPixmap()
                                      : QPixmap::fromImage(image).scaled(
                                                kPipWidth - 16, kPipImageHeight,
                                                Qt::KeepAspectRatio,
                                                Qt::SmoothTransformation));
        }
    }
    refreshCurrent(m_studio->currentFrame());
    refreshPlaying(m_studio->isPlaying());
    refreshSpeed(m_studio->speed());
    refreshCounters();
    setPanelsVisible(m_studio->chromeVisible());
}

void MultiViewReconSceneOverlay::setPanelsVisible(bool visible) {
    m_panelsVisible = visible;
    for (QFrame* panel : {m_pipPanel, m_timeline, m_counterPanel}) {
        if (panel) panel->setVisible(visible);
    }
    syncGeometry();
}