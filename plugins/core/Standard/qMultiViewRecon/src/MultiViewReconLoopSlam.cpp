// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconLoopSlam.h"

#include <QImageIOHandler>
#include <QImageReader>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef HAS_OPENCV_FACE_CAPTURE
#include <opencv2/videoio.hpp>

#include "OpenCVFrameSource.h"
#include "VideoPlaybackWidget.h"
#endif

namespace MultiViewReconLoopSlam {

namespace {

void setError(QString* error, const QString& message) {
    if (error != nullptr) *error = message;
}

// ---- small 3x3 rotation / quaternion helpers ----------------------------

// Row-major 3x3 rotation -> scalar-last (xyzw) unit quaternion.
void mat3ToQuatXyzw(const double m[9], double q[4]) {
    const double m00 = m[0], m01 = m[1], m02 = m[2];
    const double m10 = m[3], m11 = m[4], m12 = m[5];
    const double m20 = m[6], m21 = m[7], m22 = m[8];
    double x, y, z, w;
    const double trace = m00 + m11 + m22;
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        w = 0.25 * s;
        x = (m21 - m12) / s;
        y = (m02 - m20) / s;
        z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        w = (m21 - m12) / s;
        x = 0.25 * s;
        y = (m01 + m10) / s;
        z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        w = (m02 - m20) / s;
        x = (m01 + m10) / s;
        y = 0.25 * s;
        z = (m12 + m21) / s;
    } else {
        const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        w = (m10 - m01) / s;
        x = (m02 + m20) / s;
        y = (m12 + m21) / s;
        z = 0.25 * s;
    }
    const double n = std::sqrt(x * x + y * y + z * z + w * w);
    if (n > 1e-12) {
        x /= n;
        y /= n;
        z /= n;
        w /= n;
    }
    q[0] = x;
    q[1] = y;
    q[2] = z;
    q[3] = w;
}

// Scalar-last (xyzw) quaternion -> row-major 3x3 rotation (same convention
// as MultiViewReconGeometry::quat_xyzw_to_mat3, kept in double precision).
void quatXyzwToMat3(const double q[4], double m[9]) {
    const double i = q[0], j = q[1], k = q[2], r = q[3];
    const double n = i * i + j * j + k * k + r * r;
    const double two_s = n > 1e-12 ? 2.0 / n : 0.0;
    m[0] = 1.0 - two_s * (j * j + k * k);
    m[1] = two_s * (i * j - k * r);
    m[2] = two_s * (i * k + j * r);
    m[3] = two_s * (i * j + k * r);
    m[4] = 1.0 - two_s * (i * i + k * k);
    m[5] = two_s * (j * k - i * r);
    m[6] = two_s * (i * k - j * r);
    m[7] = two_s * (j * k + i * r);
    m[8] = 1.0 - two_s * (i * i + j * j);
}

void slerpXyzw(const double a[4],
               const double b_in[4],
               double t,
               double out[4]) {
    double b[4] = {b_in[0], b_in[1], b_in[2], b_in[3]};
    double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0.0) {
        for (double& v : b) v = -v;
        dot = -dot;
    }
    if (dot > 0.9995) {
        // Nearly parallel: normalized linear interpolation.
        for (int i = 0; i < 4; ++i) out[i] = a[i] + t * (b[i] - a[i]);
    } else {
        dot = std::max(-1.0, std::min(1.0, dot));
        const double theta = std::acos(dot);
        const double sin_theta = std::sin(theta);
        if (sin_theta <= 1e-12) {
            for (int i = 0; i < 4; ++i) out[i] = a[i];
        } else {
            const double w1 = std::sin((1.0 - t) * theta) / sin_theta;
            const double w2 = std::sin(t * theta) / sin_theta;
            for (int i = 0; i < 4; ++i) out[i] = w1 * a[i] + w2 * b[i];
        }
    }
    const double n = std::sqrt(out[0] * out[0] + out[1] * out[1] +
                               out[2] * out[2] + out[3] * out[3]);
    if (n > 1e-12) {
        for (int i = 0; i < 4; ++i) out[i] /= n;
    }
}

bool finitePose16(const float* pose) {
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(pose[i])) return false;
    }
    return true;
}

void extractPose(const float* pose, double q[4], double t[3]) {
    // Row-major 4x4: rotation block rows 0..2 columns 0..2, translation
    // column 3.
    const double R[9] = {pose[0], pose[1], pose[2], pose[4], pose[5],
                         pose[6], pose[8], pose[9], pose[10]};
    mat3ToQuatXyzw(R, q);
    t[0] = pose[3];
    t[1] = pose[7];
    t[2] = pose[11];
}

void writePose(const double q[4], const double t[3], float* pose) {
    double R[9];
    quatXyzwToMat3(q, R);
    for (int i = 0; i < 16; ++i) pose[i] = 0.0f;
    pose[0] = float(R[0]);
    pose[1] = float(R[1]);
    pose[2] = float(R[2]);
    pose[3] = float(t[0]);
    pose[4] = float(R[3]);
    pose[5] = float(R[4]);
    pose[6] = float(R[5]);
    pose[7] = float(t[1]);
    pose[8] = float(R[6]);
    pose[9] = float(R[7]);
    pose[10] = float(R[8]);
    pose[11] = float(t[2]);
    pose[15] = 1.0f;
}

bool validateKeyframes(const QVector<int>& keyframes,
                       int numFrames,
                       QString* error) {
    if (numFrames < 1) {
        setError(error, QStringLiteral("numFrames must be positive"));
        return false;
    }
    if (keyframes.isEmpty()) {
        setError(error, QStringLiteral("frame positions must be nonempty"));
        return false;
    }
    if (keyframes.first() < 0 || keyframes.last() >= numFrames) {
        setError(error, QStringLiteral("frame positions must lie inside the "
                                       "sequence"));
        return false;
    }
    for (int i = 1; i < keyframes.size(); ++i) {
        if (keyframes[i] <= keyframes[i - 1]) {
            setError(error,
                     QStringLiteral("frame positions must strictly increase "
                                    "within the sequence"));
            return false;
        }
    }
    return true;
}

// Upstream _interpolation_axis: frame indices when timestamps are absent or
// affine (constant rate), otherwise the presentation time axis.
bool interpolationAxis(const QVector<double>& timestamps,
                       int numFrames,
                       QVector<double>* axis,
                       QString* error) {
    axis->resize(numFrames);
    if (timestamps.isEmpty()) {
        for (int i = 0; i < numFrames; ++i) (*axis)[i] = double(i);
        return true;
    }
    if (timestamps.size() != numFrames) {
        setError(error, QStringLiteral("timestamps must be finite and strictly "
                                       "increasing, one per frame"));
        return false;
    }
    double maxAbs = 0.0;
    for (int i = 0; i < numFrames; ++i) {
        const double t = timestamps[i];
        if (!std::isfinite(t) ||
            (i > 0 && timestamps[i] <= timestamps[i - 1])) {
            setError(error,
                     QStringLiteral("timestamps must be finite and strictly "
                                    "increasing, one per frame"));
            return false;
        }
        maxAbs = std::max(maxAbs, std::abs(t));
    }
    // An affine time axis gives the same fractions as frame indices; use the
    // indices to preserve interpolation exactly despite floating-point
    // rounding incurred by conversion to seconds.
    bool affine = true;
    if (numFrames > 1) {
        const double offsetEnd = timestamps[numFrames - 1] - timestamps[0];
        const double tolerance =
                4.0 * (std::nextafter(maxAbs,
                                      std::numeric_limits<double>::infinity()) -
                       maxAbs);
        for (int i = 1; i + 1 < numFrames; ++i) {
            const double offset = timestamps[i] - timestamps[0];
            const double regular =
                    offsetEnd * (double(i) / double(numFrames - 1));
            if (std::abs(offset - regular) > tolerance) {
                affine = false;
                break;
            }
        }
    }
    if (affine) {
        for (int i = 0; i < numFrames; ++i) (*axis)[i] = double(i);
    } else {
        *axis = timestamps;
    }
    return true;
}

}  // namespace

bool orientedImageSize(const QString& path,
                       int* width,
                       int* height,
                       QString* error) {
    if (width != nullptr) *width = 0;
    if (height != nullptr) *height = 0;
    QImageReader reader(path);
    reader.setAutoTransform(true);
    QSize size = reader.size();
    if (size.isValid() && !size.isEmpty()) {
        // TransformationRotate90 is the 90/270-orientation bit; the reader's
        // EXIF transform is applied on read, but size() stays unrotated.
        if ((reader.transformation() &
             QImageIOHandler::TransformationRotate90) != 0) {
            size = QSize(size.height(), size.width());
        }
    } else {
        const QImage image = reader.read();
        if (image.isNull()) {
            setError(error, QStringLiteral("cannot decode %1").arg(path));
            return false;
        }
        size = image.size();
    }
    if (size.width() <= 0 || size.height() <= 0) {
        setError(error, QStringLiteral("invalid image size"));
        return false;
    }
    if (width != nullptr) *width = size.width();
    if (height != nullptr) *height = size.height();
    return true;
}

bool inferenceSizeHw(int height,
                     int width,
                     int* outHeight,
                     int* outWidth,
                     int longSide,
                     int patchSize) {
    if (height <= 0 || width <= 0 || longSide <= 0 || patchSize <= 0) {
        return false;
    }
    if (longSide % patchSize != 0) return false;
    const double scale = double(longSide) / double(std::max(height, width));
    const auto side = [&](int size) {
        const int snapped =
                int(std::floor(double(size) * scale / patchSize + 0.5));
        return std::max(patchSize, snapped * patchSize);
    };
    if (outHeight != nullptr) *outHeight = side(height);
    if (outWidth != nullptr) *outWidth = side(width);
    return true;
}

bool keyframeStride(int numFrames,
                    int patchesPerFrame,
                    long long tokenBudget,
                    int maxKeyframes,
                    double streamHz,
                    double keyframeHz,
                    double minKeyframeHz,
                    int* stride,
                    QString* error) {
    if (numFrames < 1 || patchesPerFrame < 1) {
        setError(error, QStringLiteral("numFrames and patchesPerFrame must be "
                                       "positive"));
        return false;
    }
    const bool hasStream = streamHz > 0.0;
    const bool hasKeyframeHz = keyframeHz > 0.0;
    const bool hasMinKeyframeHz = minKeyframeHz > 0.0;
    if ((hasStream && !std::isfinite(streamHz)) ||
        (hasKeyframeHz && !std::isfinite(keyframeHz)) ||
        (hasMinKeyframeHz && !std::isfinite(minKeyframeHz))) {
        setError(error,
                 QStringLiteral("stream_hz, keyframe_hz and min_keyframe_hz "
                                "must be finite and positive"));
        return false;
    }
    if (!hasStream && (hasKeyframeHz || hasMinKeyframeHz)) {
        setError(error, QStringLiteral("keyframe_hz and min_keyframe_hz need "
                                       "stream_hz"));
        return false;
    }
    const long long endpoints = std::min(2, numFrames);
    const auto cappedStride = [&](long long cap, int* out) -> bool {
        if (cap < endpoints) {
            setError(error,
                     QStringLiteral("the cap must fit the first and last "
                                    "frame"));
            return false;
        }
        if (numFrames == 1) {
            *out = 1;
        } else {
            *out = int(1 + (static_cast<long long>(numFrames) - 2) / (cap - 1));
        }
        return true;
    };
    int result = 1;
    if (tokenBudget > 0) {
        const long long cap = tokenBudget / patchesPerFrame;
        if (cap < endpoints) {
            setError(error,
                     QStringLiteral("token_budget %1 cannot fit %2 required "
                                    "endpoint frame(s), %3 patches each")
                             .arg(tokenBudget)
                             .arg(endpoints)
                             .arg(patchesPerFrame));
            return false;
        }
        if (!cappedStride(cap, &result)) return false;
    }
    if (maxKeyframes > 0) {
        int capped = 1;
        if (!cappedStride(maxKeyframes, &capped)) return false;
        result = std::max(result, capped);
    }
    if (hasKeyframeHz) {
        result = std::max(result, int(std::ceil(streamHz / keyframeHz - 1e-9)));
    }
    if (hasMinKeyframeHz) {
        if (minKeyframeHz > streamHz) {
            setError(error, QStringLiteral("min_keyframe_hz cannot exceed "
                                           "stream_hz"));
            return false;
        }
        result = std::min(result,
                          int(std::floor(streamHz / minKeyframeHz + 1e-9)));
    }
    result = std::max(1, result);
    if (stride != nullptr) *stride = result;
    return true;
}

QVector<int> keyframePositions(int numFrames, int stride) {
    QVector<int> positions;
    if (numFrames < 1 || stride < 1) return positions;
    for (int i = 0; i < numFrames; i += stride) {
        positions.append(i);
    }
    if (positions.isEmpty() || positions.last() != numFrames - 1) {
        positions.append(numFrames - 1);
    }
    return positions;
}

QVector<double> frameTimestamps(int numFrames, double fps) {
    QVector<double> timestamps;
    if (numFrames <= 0) return timestamps;
    timestamps.resize(numFrames);
    const bool useFps = fps > 0.0 && std::isfinite(fps);
    for (int i = 0; i < numFrames; ++i) {
        timestamps[i] = useFps ? double(i) / fps : double(i);
    }
    return timestamps;
}

bool selectKeyframes(const KeyframeSelectionOptions& options,
                     KeyframeSelection* selection,
                     QString* error) {
    if (selection == nullptr) return false;
    *selection = KeyframeSelection();
    if (options.numFrames < 1) {
        setError(error, QStringLiteral("numFrames must be positive"));
        return false;
    }
    if (options.sourceHeight < 1 || options.sourceWidth < 1) {
        setError(error, QStringLiteral("invalid source size: %1x%2")
                                .arg(options.sourceWidth)
                                .arg(options.sourceHeight));
        return false;
    }
    int height = 0;
    int width = 0;
    if (!inferenceSizeHw(options.sourceHeight, options.sourceWidth, &height,
                         &width, options.longSide)) {
        setError(error, QStringLiteral("long side %1 must be a positive "
                                       "multiple of %2")
                                .arg(options.longSide)
                                .arg(kPatchSize));
        return false;
    }
    const int patchesPerFrame = (height / kPatchSize) * (width / kPatchSize);
    int stride = 0;
    if (options.strideOverride > 0) {
        stride = options.strideOverride;
    } else if (!keyframeStride(options.numFrames, patchesPerFrame,
                               options.tokenBudget, options.maxKeyframes,
                               options.streamHz, options.keyframeHz,
                               options.minKeyframeHz, &stride, error)) {
        return false;
    }
    selection->height = height;
    selection->width = width;
    selection->patchesPerFrame = patchesPerFrame;
    selection->stride = stride;
    selection->positions = keyframePositions(options.numFrames, stride);
    return true;
}

bool buildVideoTimeline(int numFrames,
                        double videoFps,
                        const QVector<double>& presentationTimes,
                        const VideoTimelineOptions& options,
                        SequenceTimeline* timeline,
                        QString* error) {
    if (timeline == nullptr) return false;
    *timeline = SequenceTimeline();
    if (numFrames < 1) {
        setError(error, QStringLiteral("video has no frames"));
        return false;
    }
    if (options.explicitFps != 0.0) {
        if (!std::isfinite(options.explicitFps) || options.explicitFps < 0.0) {
            setError(error, QStringLiteral("fps must be finite and positive"));
            return false;
        }
        timeline->timestamps = frameTimestamps(numFrames, options.explicitFps);
        timeline->source = QStringLiteral("fps_override");
        timeline->streamHz = options.explicitFps;
        return true;
    }
    if (!presentationTimes.isEmpty()) {
        if (presentationTimes.size() != numFrames) {
            setError(error,
                     QStringLiteral("timestamps must be finite and strictly "
                                    "increasing, one per frame"));
            return false;
        }
        for (int i = 0; i < numFrames; ++i) {
            if (!std::isfinite(presentationTimes[i]) ||
                (i > 0 && presentationTimes[i] <= presentationTimes[i - 1])) {
                setError(error, QStringLiteral("timestamps must be finite and "
                                               "strictly increasing, one per "
                                               "frame"));
                return false;
            }
        }
    }
    if (options.fallbackRateHz != 0.0 &&
        (!std::isfinite(options.fallbackRateHz) ||
         options.fallbackRateHz < 0.0)) {
        setError(error, QStringLiteral("fallback rate must be finite and "
                                       "non-negative"));
        return false;
    }
    const double rawFps = videoFps;
    const bool hasFps = std::isfinite(rawFps) && rawFps > 0.0;
    if (!presentationTimes.isEmpty()) {
        timeline->timestamps = presentationTimes;
        timeline->source = QStringLiteral("video_pts");
        if (hasFps) {
            timeline->streamHz = rawFps;
        } else if (options.fallbackRateHz > 0.0) {
            timeline->streamHz = options.fallbackRateHz;
        } else if (options.deriveStreamHzFromPts && numFrames > 1) {
            // demo_slam: stream_hz = (N - 1) / (t_last - t_first) from the
            // presentation-time span when the container reports no fps.
            const double span =
                    presentationTimes.last() - presentationTimes.first();
            timeline->streamHz =
                    span > 0.0 ? double(numFrames - 1) / span : 0.0;
        } else {
            timeline->streamHz = 0.0;
        }
        return true;
    }
    if (hasFps) {
        timeline->timestamps = frameTimestamps(numFrames, rawFps);
        timeline->source = QStringLiteral("video_fps");
        timeline->streamHz = rawFps;
        return true;
    }
    if (options.fallbackRateHz > 0.0) {
        timeline->timestamps =
                frameTimestamps(numFrames, options.fallbackRateHz);
        timeline->source = QStringLiteral("fps_override");
        timeline->streamHz = options.fallbackRateHz;
        return true;
    }
    timeline->timestamps = frameTimestamps(numFrames, 0.0);
    timeline->source = QStringLiteral("frame_index");
    timeline->streamHz = 0.0;
    return true;
}

SequenceTimeline buildImageTimeline(int numFrames, double fps) {
    SequenceTimeline timeline;
    if (numFrames <= 0) return timeline;
    const bool hasFps = std::isfinite(fps) && fps > 0.0;
    timeline.timestamps = frameTimestamps(numFrames, hasFps ? fps : 0.0);
    timeline.source = hasFps ? QStringLiteral("image_fps")
                             : QStringLiteral("frame_index");
    timeline.streamHz = hasFps ? fps : 0.0;
    return timeline;
}

bool interpolateCameraToWorld(const QVector<int>& keyframes,
                              const QVector<float>& keyframePoses16,
                              int numFrames,
                              const QVector<double>& timestamps,
                              QVector<float>* outPoses16,
                              QString* error) {
    if (outPoses16 == nullptr) return false;
    if (!validateKeyframes(keyframes, numFrames, error)) return false;
    const int keyCount = keyframes.size();
    if (keyframePoses16.size() != keyCount * 16) {
        setError(error, QStringLiteral("expected one finite (4, 4) pose per "
                                       "processed position"));
        return false;
    }
    for (int k = 0; k < keyCount; ++k) {
        if (!finitePose16(keyframePoses16.constData() + k * 16)) {
            setError(error,
                     QStringLiteral("expected one finite (4, 4) pose per "
                                    "processed position"));
            return false;
        }
    }
    QVector<double> axis;
    if (!interpolationAxis(timestamps, numFrames, &axis, error)) return false;
    outPoses16->resize(numFrames * 16);
    if (keyCount == 1) {
        const float* pose = keyframePoses16.constData();
        for (int i = 0; i < numFrames; ++i) {
            std::copy(pose, pose + 16, outPoses16->data() + i * 16);
        }
        return true;
    }
    // Precompute keyframe quaternions and translations.
    QVector<double> keyQuats(keyCount * 4);
    QVector<double> keyTrans(keyCount * 3);
    QVector<double> keyTimes(keyCount);
    for (int k = 0; k < keyCount; ++k) {
        const float* pose = keyframePoses16.constData() + k * 16;
        extractPose(pose, &keyQuats[k * 4], &keyTrans[k * 3]);
        keyTimes[k] = axis[keyframes[k]];
    }
    const double timeStart = keyTimes.first();
    const double timeEnd = keyTimes.last();
    int segment = 0;
    for (int i = 0; i < numFrames; ++i) {
        const double query = std::max(timeStart, std::min(timeEnd, axis[i]));
        while (segment + 1 < keyCount - 1 && query > keyTimes[segment + 1]) {
            ++segment;
        }
        // Linear translation + slerp rotation over the bracketing keyframes;
        // outside the keyframe span the nearest pose is held (query clamped).
        double a[4], b[4], q[4];
        const double t0 = keyTimes[segment];
        const double t1 = keyTimes[segment + 1];
        const double t = t1 > t0 ? (query - t0) / (t1 - t0) : 0.0;
        std::copy(&keyQuats[segment * 4], &keyQuats[segment * 4] + 4, a);
        std::copy(&keyQuats[(segment + 1) * 4],
                  &keyQuats[(segment + 1) * 4] + 4, b);
        slerpXyzw(a, b, t, q);
        double trans[3];
        for (int c = 0; c < 3; ++c) {
            const double ta = keyTrans[segment * 3 + c];
            const double tb = keyTrans[(segment + 1) * 3 + c];
            trans[c] = ta + t * (tb - ta);
        }
        writePose(q, trans, outPoses16->data() + i * 16);
    }
    // Keyframe poses are kept exactly; frames outside the span hold the
    // nearest keyframe pose verbatim.
    for (int k = 0; k < keyCount; ++k) {
        const float* pose = keyframePoses16.constData() + k * 16;
        std::copy(pose, pose + 16, outPoses16->data() + keyframes[k] * 16);
    }
    for (int i = 0; i < keyframes.first(); ++i) {
        const float* pose = keyframePoses16.constData();
        std::copy(pose, pose + 16, outPoses16->data() + i * 16);
    }
    for (int i = keyframes.last() + 1; i < numFrames; ++i) {
        const float* pose = keyframePoses16.constData() + (keyCount - 1) * 16;
        std::copy(pose, pose + 16, outPoses16->data() + i * 16);
    }
    return true;
}

bool interpolateIntrinsics(const QVector<int>& keyframes,
                           const QVector<float>& keyframeIntrinsics4,
                           int numFrames,
                           const QVector<double>& timestamps,
                           QVector<float>* outIntrinsics4,
                           QString* error) {
    if (outIntrinsics4 == nullptr) return false;
    if (!validateKeyframes(keyframes, numFrames, error)) return false;
    const int keyCount = keyframes.size();
    if (keyframeIntrinsics4.size() != keyCount * 4) {
        setError(error,
                 QStringLiteral("expected one finite (fx, fy, cx, cy) per "
                                "processed position"));
        return false;
    }
    for (float v : keyframeIntrinsics4) {
        if (!std::isfinite(v)) {
            setError(error,
                     QStringLiteral("expected one finite (fx, fy, cx, cy) "
                                    "per processed position"));
            return false;
        }
    }
    QVector<double> axis;
    if (!interpolationAxis(timestamps, numFrames, &axis, error)) return false;
    QVector<double> keyTimes(keyCount);
    for (int k = 0; k < keyCount; ++k) keyTimes[k] = axis[keyframes[k]];
    outIntrinsics4->resize(numFrames * 4);
    const double timeStart = keyTimes.first();
    const double timeEnd = keyTimes.last();
    int segment = 0;
    for (int i = 0; i < numFrames; ++i) {
        const double query = axis[i];
        if (query <= timeStart) {
            std::copy(&keyframeIntrinsics4[0], &keyframeIntrinsics4[0] + 4,
                      outIntrinsics4->data() + i * 4);
            continue;
        }
        if (query >= timeEnd) {
            const int last = (keyCount - 1) * 4;
            std::copy(&keyframeIntrinsics4[last],
                      &keyframeIntrinsics4[last] + 4,
                      outIntrinsics4->data() + i * 4);
            continue;
        }
        while (segment + 1 < keyCount - 1 && query > keyTimes[segment + 1]) {
            ++segment;
        }
        const double t0 = keyTimes[segment];
        const double t1 = keyTimes[segment + 1];
        const double t = t1 > t0 ? (query - t0) / (t1 - t0) : 0.0;
        for (int c = 0; c < 4; ++c) {
            const double a = keyframeIntrinsics4[segment * 4 + c];
            const double b = keyframeIntrinsics4[(segment + 1) * 4 + c];
            (*outIntrinsics4)[i * 4 + c] = float(a + t * (b - a));
        }
    }
    for (int k = 0; k < keyCount; ++k) {
        std::copy(&keyframeIntrinsics4[k * 4], &keyframeIntrinsics4[k * 4] + 4,
                  outIntrinsics4->data() + keyframes[k] * 4);
    }
    return true;
}

bool scanVideo(const QString& path,
               int* numFrames,
               double* fps,
               int* width,
               int* height,
               QVector<double>* presentationTimes,
               QString* error) {
    if (numFrames != nullptr) *numFrames = 0;
    if (fps != nullptr) *fps = 0.0;
    if (width != nullptr) *width = 0;
    if (height != nullptr) *height = 0;
    if (presentationTimes != nullptr) presentationTimes->clear();
#ifdef HAS_OPENCV_FACE_CAPTURE
    cv::VideoCapture capture;
    if (!capture.open(path.toStdString()) || !capture.isOpened()) {
        setError(error, QStringLiteral("cannot open video"));
        return false;
    }
    const double rawFps = capture.get(cv::CAP_PROP_FPS);
    double sourceFps = (std::isfinite(rawFps) && rawFps > 0.0) ? rawFps : 0.0;
    int w = int(capture.get(cv::CAP_PROP_FRAME_WIDTH));
    int h = int(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
    int count = 0;
    QVector<double> times;
    while (capture.grab()) {
        const double ms = capture.get(cv::CAP_PROP_POS_MSEC);
        if (std::isfinite(ms)) times.append(ms / 1000.0);
        ++count;
        if (w <= 0 || h <= 0) {
            w = int(capture.get(cv::CAP_PROP_FRAME_WIDTH));
            h = int(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
        }
    }
    capture.release();
    if (count == 0) {
        setError(error, QStringLiteral("no decodable frames"));
        return false;
    }
    if (numFrames != nullptr) *numFrames = count;
    if (fps != nullptr) *fps = sourceFps;
    if (width != nullptr) *width = w;
    if (height != nullptr) *height = h;
    // Presentation times are usable only as a complete, finite, strictly
    // increasing timeline; backends without timestamp support often report a
    // constant zero, so never mix real and invented timestamps.
    if (presentationTimes != nullptr && times.size() == count) {
        bool valid = true;
        for (int i = 0; i < count; ++i) {
            if (!std::isfinite(times[i]) ||
                (i > 0 && times[i] <= times[i - 1])) {
                valid = false;
                break;
            }
        }
        if (valid) *presentationTimes = times;
    }
    return true;
#else
    Q_UNUSED(path);
    setError(error, QStringLiteral("Video input needs the OpenCV video decoder "
                                   "(BUILD_OPENCV=ON); use images instead."));
    return false;
#endif
}

bool extractVideoFrames(const QString& path,
                        const QVector<int>& indices,
                        QVector<QImage>* frames,
                        QString* error) {
    if (frames == nullptr) return false;
    frames->clear();
    if (indices.isEmpty()) {
        setError(error, QStringLiteral("no frames requested"));
        return false;
    }
    // Output slot per requested source index (arbitrary request order).
    // Named 'order' because 'slots' is a Qt keyword macro.
    QVector<int> order(indices.size());
    for (int i = 0; i < indices.size(); ++i) {
        if (indices[i] < 0) {
            setError(error, QStringLiteral("negative frame index"));
            return false;
        }
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return indices[a] < indices[b]; });
    frames->resize(indices.size());
    QVector<bool> filled(indices.size(), false);
#ifdef HAS_OPENCV_FACE_CAPTURE
    OpenCVFrameSource source;
    if (!source.openVideo(path.toStdString())) {
        setError(error, QStringLiteral("cannot open video"));
        return false;
    }
    int nextSlot = 0;
    int decoded = 0;
    while (nextSlot < indices.size()) {
        cv::Mat bgr;
        int64_t reported = 0;
        const auto result = source.read(bgr, &reported);
        if (result == IFrameSource::ReadResult::Eof) break;
        if (result != IFrameSource::ReadResult::Ok || bgr.empty()) {
            // A failed read is a decode gap, not a frame.
            continue;
        }
        const int index = decoded++;
        while (nextSlot < indices.size() && indices[order[nextSlot]] == index) {
            (*frames)[order[nextSlot]] =
                    VideoPlaybackWidget::cvMatToQImage(bgr);
            filled[order[nextSlot]] = true;
            ++nextSlot;
        }
        // Duplicate requests of the same index.
        while (nextSlot < indices.size() && indices[order[nextSlot]] < index) {
            ++nextSlot;
        }
    }
    source.release();
    int got = 0;
    for (bool f : filled) got += f ? 1 : 0;
    if (got != indices.size()) {
        setError(error,
                 QStringLiteral("decoded %1 of %2 requested video frames")
                         .arg(got)
                         .arg(indices.size()));
        frames->clear();
        return false;
    }
    return true;
#else
    Q_UNUSED(path);
    setError(error, QStringLiteral("Video input needs the OpenCV video decoder "
                                   "(BUILD_OPENCV=ON); use images instead."));
    return false;
#endif
}

namespace {

bool sampleVideoImpl(const QString& path,
                     bool byFps,
                     int every,
                     double videoFps,
                     QVector<QImage>* frames,
                     QVector<int>* indices,
                     double* fps,
                     int* outEvery,
                     QString* error) {
#ifdef HAS_OPENCV_FACE_CAPTURE
    if (!byFps && every < 1) {
        setError(error,
                 QStringLiteral("video sampling interval must be positive"));
        return false;
    }
    OpenCVFrameSource source;
    if (!source.openVideo(path.toStdString())) {
        setError(error, QStringLiteral("cannot open video"));
        return false;
    }
    const double rawFps = source.fps();
    const double sourceFps =
            (std::isfinite(rawFps) && rawFps > 0.0) ? rawFps : 30.0;
    if (fps != nullptr) *fps = sourceFps;
    int step = every;
    if (byFps) {
        const double targetFps = videoFps > 0.0 ? videoFps : 1.0;
        // Upstream _extract_sampled_video_frames: Python round() is
        // half-to-even (nearbyint under the default rounding mode).
        step = std::max(
                1, int(std::nearbyint(sourceFps / std::max(targetFps, 1e-3))));
    }
    if (outEvery != nullptr) *outEvery = step;
    int decoded = 0;
    while (true) {
        cv::Mat bgr;
        int64_t reported = 0;
        const auto result = source.read(bgr, &reported);
        if (result == IFrameSource::ReadResult::Eof) break;
        if (result != IFrameSource::ReadResult::Ok || bgr.empty()) continue;
        const int index = decoded++;
        if (index % step != 0) continue;
        frames->append(VideoPlaybackWidget::cvMatToQImage(bgr));
        indices->append(index);
    }
    source.release();
    if (frames->isEmpty()) {
        setError(error, QStringLiteral("no decodable frames"));
        return false;
    }
    return true;
#else
    Q_UNUSED(path);
    Q_UNUSED(byFps);
    Q_UNUSED(every);
    Q_UNUSED(videoFps);
    Q_UNUSED(frames);
    Q_UNUSED(indices);
    Q_UNUSED(fps);
    Q_UNUSED(outEvery);
    setError(error, QStringLiteral("Video input needs the OpenCV video decoder "
                                   "(BUILD_OPENCV=ON); use images instead."));
    return false;
#endif
}

}  // namespace

bool sampleVideoAtFps(const QString& path,
                      double videoFps,
                      QVector<QImage>* frames,
                      QVector<int>* indices,
                      double* fps,
                      QString* error,
                      int* every) {
    if (frames == nullptr || indices == nullptr) return false;
    frames->clear();
    indices->clear();
    if (fps != nullptr) *fps = 0.0;
    if (every != nullptr) *every = 0;
    return sampleVideoImpl(path, true, 0, videoFps, frames, indices, fps, every,
                           error);
}

bool sampleVideoEvery(const QString& path,
                      int every,
                      QVector<QImage>* frames,
                      QVector<int>* indices,
                      double* fps,
                      QString* error) {
    if (frames == nullptr || indices == nullptr) return false;
    frames->clear();
    indices->clear();
    if (fps != nullptr) *fps = 0.0;
    if (every < 1) {
        setError(error,
                 QStringLiteral("video sampling interval must be positive"));
        return false;
    }
    return sampleVideoImpl(path, false, every, 0.0, frames, indices, fps,
                           nullptr, error);
}

}  // namespace MultiViewReconLoopSlam
