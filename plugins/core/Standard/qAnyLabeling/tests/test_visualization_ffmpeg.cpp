// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QColor>
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QProcess>
#include <QStandardPaths>
#include <QTemporaryDir>

#include "VideoSegmentExporter.h"

TEST(VisualizationVideoFfmpegTest, EncodesRgbFramesAndPreservesOutputOnCancel) {
    const QString ffmpeg =
            QStandardPaths::findExecutable(QStringLiteral("ffmpeg"));
    if (ffmpeg.isEmpty()) GTEST_SKIP() << "ffmpeg executable is unavailable";

    QTemporaryDir directory;
    ASSERT_TRUE(directory.isValid());
    const QString output =
            directory.filePath(QStringLiteral("visualization.mp4"));
    const QColor colors[] = {QColor(220, 20, 30), QColor(20, 210, 40),
                             QColor(30, 40, 220)};
    const auto render = [&colors](int index, QString*) {
        QImage frame(64, 64, QImage::Format_RGB888);
        frame.fill(colors[index]);
        return frame;
    };

    QString error;
    ASSERT_TRUE(exportVisualizationVideo(output, 17, 3, render, {}, &error))
            << error.toStdString();
    ASSERT_GT(QFileInfo(output).size(), 0);

    QProcess decoder;
    decoder.start(ffmpeg,
                  {QStringLiteral("-v"), QStringLiteral("error"),
                   QStringLiteral("-threads"), QStringLiteral("1"),
                   QStringLiteral("-i"), output, QStringLiteral("-f"),
                   QStringLiteral("rawvideo"), QStringLiteral("-pix_fmt"),
                   QStringLiteral("rgb24"), QStringLiteral("pipe:1")});
    ASSERT_TRUE(decoder.waitForStarted(5000))
            << decoder.errorString().toStdString();
    ASSERT_TRUE(decoder.waitForFinished(30000))
            << decoder.errorString().toStdString();
    ASSERT_EQ(decoder.exitStatus(), QProcess::NormalExit)
            << decoder.readAllStandardError().toStdString();
    ASSERT_EQ(decoder.exitCode(), 0)
            << decoder.readAllStandardError().toStdString();

    const QByteArray decoded = decoder.readAllStandardOutput();
    constexpr int frameBytes = 64 * 64 * 3;
    ASSERT_EQ(decoded.size(), frameBytes * 3);
    for (int frame = 0; frame < 3; ++frame) {
        const int center = frame * frameBytes + (32 * 64 + 32) * 3;
        const int red = static_cast<unsigned char>(decoded[center]);
        const int green = static_cast<unsigned char>(decoded[center + 1]);
        const int blue = static_cast<unsigned char>(decoded[center + 2]);
        EXPECT_NEAR(red, colors[frame].red(), 12);
        EXPECT_NEAR(green, colors[frame].green(), 12);
        EXPECT_NEAR(blue, colors[frame].blue(), 12);
    }

    QFile committed(output);
    ASSERT_TRUE(committed.open(QIODevice::ReadOnly));
    const QByteArray priorVideo = committed.readAll();
    committed.close();
    const auto cancelAfterOneFrame = [](int index, int) { return index < 1; };
    EXPECT_FALSE(exportVisualizationVideo(output, 17, 3, render,
                                          cancelAfterOneFrame, &error));
    EXPECT_EQ(error, QStringLiteral("Export cancelled"));
    ASSERT_TRUE(committed.open(QIODevice::ReadOnly));
    EXPECT_EQ(committed.readAll(), priorVideo);
    EXPECT_TRUE(
            QDir(directory.path())
                    .entryList({QStringLiteral(".qany-video-*")},
                               QDir::Dirs | QDir::Hidden | QDir::NoDotAndDotDot)
                    .isEmpty());
}

int main(int argc, char** argv) {
    QCoreApplication application(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
