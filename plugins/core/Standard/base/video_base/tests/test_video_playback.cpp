// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
// Shared video transport contract (video_base):
//  - startVideoFilePaused parks on frame 0 with the Play button armed;
//  - the shared Play/Pause button toggles playback without plugin code;
//  - seeking while paused paints the target frame (clock stays off);
//  - plain startVideoFile keeps its auto-play semantics;
//  - setSourceSelectorsVisible survives later source switches.
// The clip is a transient fixture generated at runtime (OpenCV VideoWriter,
// MJPG) under a QTemporaryDir — no checked-in media, no network.
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QApplication>
#include <QComboBox>
#include <QElapsedTimer>
#include <QLabel>
#include <QPushButton>
#include <QTemporaryDir>
#include <QThread>
#include <cmath>
#include <functional>

#include "VideoPlaybackWidget.h"

#ifndef HAS_OPENCV_FACE_CAPTURE

TEST(VideoPlaybackWithoutOpenCV, ReportsUnavailableAndRejectsPlayback) {
    VideoPlaybackWidget widget;
    EXPECT_FALSE(VideoPlaybackWidget::isAvailable());
    EXPECT_FALSE(widget.startCamera(0));
    const auto path = QStringLiteral("unavailable.avi");
    EXPECT_FALSE(widget.startVideoFile(path));
    EXPECT_FALSE(widget.startVideoFilePaused(path));
}

#else

#include <QtCompat.h>

#include <opencv2/videoio.hpp>

namespace {

class ProbeWidget : public VideoPlaybackWidget {
public:
    using VideoPlaybackWidget::VideoPlaybackWidget;

    QLabel* preview() { return previewLabel(); }
    QPushButton* transport() { return playPauseButton(); }
    bool loaded() { return videoFileLoaded(); }
    QWidget* camRow() { return cameraRow(); }
    QWidget* vidRow() { return videoRow(); }
    QWidget* srcRow() {
        return sourceCombo() ? sourceCombo()->parentWidget() : nullptr;
    }
};

// 30 uniform-color frames at 30 fps: frame i is BGR(37i, 91i, 53i) mod 256
// (adjacent frames differ far beyond the MJPG tolerance), so the painted
// preview pixel identifies the frame.
QString makeClip(const QString& dir) {
    const QString path = dir + QStringLiteral("/clip.avi");
    cv::VideoWriter writer(path.toStdString(),
                           cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0,
                           cv::Size(320, 240));
    if (!writer.isOpened()) return QString();
    for (int i = 0; i < 30; ++i) {
        cv::Mat frame(
                240, 320, CV_8UC3,
                cv::Scalar((37 * i) % 256, (91 * i) % 256, (53 * i) % 256));
        writer.write(frame);
    }
    writer.release();
    return path;
}

bool pump(const std::function<bool()>& done, int timeoutMs = 8000) {
    QElapsedTimer timer;
    timer.start();
    while (!done() && timer.elapsed() < timeoutMs) {
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
        QThread::msleep(5);
    }
    return done();
}

QColor centerColor(QLabel* label) {
    const QPixmap pix = qtCompatLabelPixmap(label);
    if (pix.isNull()) return QColor();
    const QImage img = pix.toImage();
    return img.pixelColor(img.width() / 2, img.height() / 2);
}

bool nearColor(const QColor& got, int r, int g, int b) {
    return got.isValid() && std::abs(got.red() - r) <= 16 &&
           std::abs(got.green() - g) <= 16 && std::abs(got.blue() - b) <= 16;
}

class VideoPlayback : public ::testing::Test {
protected:
    void SetUp() override {
        clip = makeClip(dir.path());
        if (clip.isEmpty()) {
            GTEST_SKIP() << "OpenCV VideoWriter (MJPG) unavailable";
        }
        w.resize(640, 480);
        w.show();
        QCoreApplication::processEvents();
    }

    // Open paused and wait for the first frame to be painted and held.
    void startPaused() {
        ASSERT_TRUE(w.startVideoFilePaused(clip));
        ASSERT_TRUE(pump([this] { return !w.isActive() && w.loaded(); }))
                << "first frame never arrived / stream never parked";
    }

    QTemporaryDir dir;
    QString clip;
    ProbeWidget w;
};

TEST_F(VideoPlayback, PausedStartParksOnFirstFrame) {
    startPaused();
    EXPECT_TRUE(w.loaded());
    EXPECT_FALSE(w.isActive());
    EXPECT_EQ(w.currentFrameNumber(), 0);
    ASSERT_NE(w.transport(), nullptr);
    EXPECT_TRUE(w.transport()->isEnabled());
    EXPECT_EQ(w.transport()->text(), QStringLiteral("Play"));
    // Frame 0 is BGR(0,0,0) -> RGB(0,0,0); a valid black pixel proves a
    // frame was painted (an empty preview yields an invalid color).
    EXPECT_TRUE(nearColor(centerColor(w.preview()), 0, 0, 0));
    // The decode clock must stay off: no frame advance while parked.
    pump([] { return false; }, 300);
    EXPECT_FALSE(w.isActive());
    EXPECT_EQ(w.currentFrameNumber(), 0);
}

TEST_F(VideoPlayback, PlayButtonStartsAndPausesPlayback) {
    startPaused();
    w.transport()->click();
    EXPECT_TRUE(w.isActive());
    EXPECT_EQ(w.transport()->text(), QStringLiteral("Pause"));
    EXPECT_TRUE(pump([this] { return w.currentFrameNumber() > 0; }))
            << "playback did not advance after Play";
    w.transport()->click();
    EXPECT_FALSE(w.isActive());
    EXPECT_EQ(w.transport()->text(), QStringLiteral("Play"));
    const int parked = w.currentFrameNumber();
    pump([] { return false; }, 300);
    EXPECT_EQ(w.currentFrameNumber(), parked);
}

TEST_F(VideoPlayback, SeekWhilePausedPaintsTargetFrame) {
    startPaused();
    w.seekToFrame(15);
    // Frame 15 is BGR(43,85,27) -> RGB(27,85,43): wait for the PAINTED
    // pixel, not the frame counter (seekToFrame sets it synchronously).
    EXPECT_TRUE(pump([this] {
        return nearColor(centerColor(w.preview()), 27, 85, 43);
    })) << "paused seek never painted the target frame";
    // Backend reporting convention: OpenCV reports POS_FRAMES AFTER the
    // exact-seek read (the next read position, 16); mpv reports the pts
    // index (15). Both mean frame 15 was delivered.
    EXPECT_GE(w.currentFrameNumber(), 15);
    EXPECT_LE(w.currentFrameNumber(), 16);
    EXPECT_FALSE(w.isActive()) << "seek must not restart playback";
    EXPECT_EQ(w.transport()->text(), QStringLiteral("Play"));
}

TEST_F(VideoPlayback, PlainStartStillAutoPlays) {
    ASSERT_TRUE(w.startVideoFile(clip));
    EXPECT_TRUE(w.isActive());
    EXPECT_EQ(w.transport()->text(), QStringLiteral("Pause"));
    EXPECT_TRUE(pump([this] { return w.currentFrameNumber() > 0; }))
            << "plain startVideoFile must keep its auto-play semantics";
}

TEST_F(VideoPlayback, SourceSelectorHidingSurvivesSourceSwitch) {
    w.setSourceSelectorsVisible(false);
    ASSERT_NE(w.srcRow(), nullptr);
    EXPECT_FALSE(w.srcRow()->isVisible());
    EXPECT_FALSE(w.camRow()->isVisible());
    EXPECT_FALSE(w.vidRow()->isVisible());
    // A later source switch must not resurrect the hidden pickers.
    w.setInputSource(VideoPlaybackWidget::InputSource::Camera);
    w.setInputSource(VideoPlaybackWidget::InputSource::VideoFile);
    QCoreApplication::processEvents();
    EXPECT_FALSE(w.srcRow()->isVisible());
    EXPECT_FALSE(w.camRow()->isVisible());
    EXPECT_FALSE(w.vidRow()->isVisible());
    w.setSourceSelectorsVisible(true);
    EXPECT_TRUE(w.vidRow()->isVisible());
}

}  // namespace

#endif  // HAS_OPENCV_FACE_CAPTURE

int main(int argc, char** argv) {
    if (!qEnvironmentVariableIsSet("QT_QPA_PLATFORM")) {
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }
    QApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
