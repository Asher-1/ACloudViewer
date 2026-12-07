// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconPi4Sampling.h"

#include <QFileInfo>
#include <algorithm>
#include <cmath>

#ifdef HAS_OPENCV_FACE_CAPTURE
#include <opencv2/imgproc.hpp>

#include "OpenCVFrameSource.h"
#include "VideoPlaybackWidget.h"
#endif

namespace MultiViewReconPi4Sampling {

QSize targetSize(int width, int height, int maxSize) {
    const double scale = double(maxSize) / std::max(width, height);
    const auto side = [scale](int v) {
        // Python round() is half-to-even: nearbyint under the default
        // FE_TONEAREST mode reproduces the official target exactly.
        return std::max(16, int(std::nearbyint(v * scale / 16.0)) * 16);
    };
    return QSize(side(width), side(height));
}

namespace {

void lanczosTo(const QImage& frame, const QSize& target, QImage* out) {
#ifdef HAS_OPENCV_FACE_CAPTURE
    const QImage rgb = frame.convertToFormat(QImage::Format_RGB888);
    // Borrowed read-only view (stride-aware); cv::resize only reads it.
    cv::Mat source(rgb.height(), rgb.width(), CV_8UC3,
                   const_cast<uchar*>(rgb.scanLine(0)),
                   static_cast<size_t>(rgb.bytesPerLine()));
    cv::Mat resized;
    cv::resize(source, resized, cv::Size(target.width(), target.height()), 0, 0,
               cv::INTER_LANCZOS4);
    *out = VideoPlaybackWidget::cvMatToQImage(resized);
#else
    *out = frame.scaled(target, Qt::IgnoreAspectRatio,
                        Qt::SmoothTransformation);
#endif
}

}  // namespace

bool resizeFrames(QVector<QImage>* frames, int maxSize) {
    if (frames == nullptr || frames->isEmpty()) return false;
    const QSize target = targetSize(frames->first().width(),
                                    frames->first().height(), maxSize);
    for (QImage& frame : *frames) {
        if (frame.size() == target) continue;
        lanczosTo(frame, target, &frame);
        if (frame.isNull()) return false;
    }
    return true;
}

bool sampleVideo(const QString& path,
                 int stride,
                 int maxFrames,
                 int maxSize,
                 QVector<QImage>* frames,
                 QVector<int>* indices,
                 double* fps,
                 QString* error) {
    if (frames == nullptr || indices == nullptr) return false;
    frames->clear();
    indices->clear();
    if (fps != nullptr) *fps = 0.0;
    stride = std::max(1, stride);
#ifdef HAS_OPENCV_FACE_CAPTURE
    OpenCVFrameSource source;
    if (!source.openVideo(path.toStdString())) {
        if (error != nullptr) *error = QStringLiteral("cannot open video");
        return false;
    }
    if (fps != nullptr) *fps = source.fps();
    QSize target;
    while (maxFrames <= 0 || frames->size() < maxFrames) {
        cv::Mat bgr;
        int64_t reported = 0;
        const auto result = source.read(bgr, &reported);
        if (result == IFrameSource::ReadResult::Eof) break;
        if (result != IFrameSource::ReadResult::Ok || bgr.empty()) continue;
        // OpenCVFrameSource reports cv::CAP_PROP_POS_FRAMES, the position of
        // the NEXT frame (1 after the first read); the official loader's
        // index counts the frame just read from 0 (using the reported value
        // samples frames 1, 3, 5, ... instead of 0, 2, 4, ...).
        const int64_t index = reported - 1;
        if (index < 0) continue;
        if (index % stride != 0) continue;
        if (!target.isValid()) {
            target = targetSize(bgr.cols, bgr.rows, maxSize);
        }
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(target.width(), target.height()), 0,
                   0, cv::INTER_LANCZOS4);
        frames->append(VideoPlaybackWidget::cvMatToQImage(resized));
        indices->append(int(index));
    }
    source.release();
    if (frames->isEmpty()) {
        if (error != nullptr) *error = QStringLiteral("no decodable frames");
        return false;
    }
    return true;
#else
    Q_UNUSED(path);
    Q_UNUSED(maxFrames);
    Q_UNUSED(maxSize);
    if (error != nullptr) {
        *error = QStringLiteral(
                "Video input needs the OpenCV video decoder (BUILD_OPENCV=ON); "
                "use images instead.");
    }
    return false;
#endif
}

}  // namespace MultiViewReconPi4Sampling
