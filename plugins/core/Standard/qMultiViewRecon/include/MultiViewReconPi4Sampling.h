// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QImage>
#include <QSize>
#include <QString>
#include <QVector>

namespace MultiViewReconPi4Sampling {

/** load_images target: the FIRST frame's aspect is shared by every frame,
 *  the longest side becomes \p maxSize and each side is rounded (half to
 *  even, Python round()) to a multiple of 16 (>= 16). */
QSize targetSize(int width, int height, int maxSize);

/** Image branch: every frame is LANCZOS-resized to the first frame's target
 *  (OpenCV INTER_LANCZOS4; QImage::SmoothTransformation without OpenCV). A
 *  frame already at the target is kept byte-for-byte. */
bool resizeFrames(QVector<QImage>* frames, int maxSize);

/** Video branch: sequential decode, every \p stride-th source frame counted
 *  from 0 like the official `index % stride`, up to \p maxFrames (<= 0: all),
 *  each LANCZOS-resized to the first frame's target. \p indices receives the
 *  0-based source frame numbers, \p fps the source frame rate. Needs the
 *  shared OpenCV decoder (video_base); false + \p error without it. */
bool sampleVideo(const QString& path,
                 int stride,
                 int maxFrames,
                 int maxSize,
                 QVector<QImage>* frames,
                 QVector<int>* indices,
                 double* fps,
                 QString* error);

}  // namespace MultiViewReconPi4Sampling
