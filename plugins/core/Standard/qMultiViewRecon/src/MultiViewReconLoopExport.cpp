// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconLoopExport.h"

#include <QBuffer>
#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <QVector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "MultiViewReconGeometry.h"
#include "MultiViewReconLoopState.h"
#include "MultiViewReconReconstruction.h"
#include "MultiViewReconScene.h"
#include "MultiViewReconSceneExport.h"

namespace MultiViewReconLoopExport {

namespace {

using MultiViewReconSceneExport::ZipWriter;

void setError(QString* error, const QString& message) {
    if (error != nullptr) *error = message;
}

void putU16(QByteArray& b, quint16 v) {
    b.append(char(v & 0xff));
    b.append(char((v >> 8) & 0xff));
}

void putU32(QByteArray& b, quint32 v) {
    for (int i = 0; i < 4; ++i) b.append(char((v >> (8 * i)) & 0xff));
}

void putI32(QByteArray& b, qint32 v) { putU32(b, static_cast<quint32>(v)); }

void putU64(QByteArray& b, quint64 v) {
    for (int i = 0; i < 8; ++i) b.append(char((v >> (8 * i)) & 0xff));
}

void putDouble(QByteArray& b, double v) {
    quint64 bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    putU64(b, bits);
}

void putFloat(QByteArray& b, float v) {
    quint32 bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    putU32(b, bits);
}

void appendPadTo4(QByteArray& b) {
    while (b.size() % 4 != 0) b.append('\0');
}

bool ensureParentDir(const QString& path, QString* error) {
    const QFileInfo info(path);
    if (!info.absolutePath().isEmpty() && !QDir().mkpath(info.absolutePath())) {
        setError(error, QStringLiteral("cannot create output directory: %1")
                                .arg(info.absolutePath()));
        return false;
    }
    return true;
}

bool writeFile(const QString& path, const QByteArray& data, QString* error) {
    if (!ensureParentDir(path, error)) return false;
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        setError(error, QStringLiteral("cannot open %1: %2")
                                .arg(path, file.errorString()));
        return false;
    }
    if (file.write(data) != data.size() || !file.flush()) {
        setError(error, QStringLiteral("cannot write %1: %2")
                                .arg(path, file.errorString()));
        return false;
    }
    return true;
}

bool finiteMatrix16(const float* m) {
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(m[i])) return false;
    }
    return true;
}

bool orthonormalizeRotation(const float* R_in, double R[9]) {
    // Gram-Schmidt re-orthonormalization of the row-major 3x3 block
    // (matches scipy Rotation.from_matrix round-off cleanup).
    const double r0[3] = {R_in[0], R_in[1], R_in[2]};
    double n0 = std::sqrt(r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]);
    if (!(n0 > 1e-9) || !std::isfinite(n0)) return false;
    for (int i = 0; i < 3; ++i) R[i] = r0[i] / n0;
    const double r1[3] = {R_in[4], R_in[5], R_in[6]};
    double d = R[0] * r1[0] + R[1] * r1[1] + R[2] * r1[2];
    double u1[3] = {r1[0] - d * R[0], r1[1] - d * R[1], r1[2] - d * R[2]};
    double n1 = std::sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
    if (!(n1 > 1e-9) || !std::isfinite(n1)) return false;
    for (int i = 0; i < 3; ++i) R[3 + i] = u1[i] / n1;
    // Third row is the cross product of the first two rows.
    R[6] = R[1] * R[5] - R[2] * R[4];
    R[7] = R[2] * R[3] - R[0] * R[5];
    R[8] = R[0] * R[4] - R[1] * R[3];
    return std::isfinite(R[0]) && std::isfinite(R[4]) && std::isfinite(R[8]);
}

// Row-major 3x3 rotation -> scalar-last quaternion (x, y, z, w), w >= 0.
void mat3ToQuat(const double m[9], double q[4]) {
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
    if (w < 0.0) {
        x = -x;
        y = -y;
        z = -z;
        w = -w;
    }
    q[0] = x;
    q[1] = y;
    q[2] = z;
    q[3] = w;
}

bool intrinsicMatrix(const float* row, double m[9]) {
    const double fx = row[0], fy = row[1], cx = row[2], cy = row[3];
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) ||
        !std::isfinite(cy) || fx <= 0.0 || fy <= 0.0) {
        return false;
    }
    m[0] = fx;
    m[1] = 0.0;
    m[2] = cx;
    m[3] = 0.0;
    m[4] = fy;
    m[5] = cy;
    m[6] = 0.0;
    m[7] = 0.0;
    m[8] = 1.0;
    return true;
}

QString frameLabel(const MultiViewReconResult& result, int view) {
    QString label = result.frameLabels.value(view);
    if (label.isEmpty()) {
        return QStringLiteral("frame_%1.png")
                .arg(view + 1, 6, 10, QLatin1Char('0'));
    }
    return QFileInfo(label).fileName();
}

bool validateDensePass(const MultiViewReconResult& result,
                       const MultiViewReconLoopPass& pass,
                       QString* error) {
    const int views = result.viewCount;
    const int height = result.denseHeight;
    const int width = result.denseWidth;
    if (views <= 0 || height <= 0 || width <= 0) {
        setError(error, QStringLiteral("invalid dense grid"));
        return false;
    }
    const size_t plane = static_cast<size_t>(height) * width;
    if (pass.camPoses16.size() != views * 16 ||
        pass.intrinsics.size() != views * 4 ||
        pass.depth.size() != static_cast<int>(views * plane) ||
        pass.points.size() != static_cast<int>(views * plane * 3)) {
        setError(error,
                 QStringLiteral("decoded pass %1 dense arrays do not match "
                                "the %2x%3 grid")
                         .arg(pass.step)
                         .arg(width)
                         .arg(height));
        return false;
    }
    if (result.loopImages.size() != views) {
        setError(error,
                 QStringLiteral("processed inference images are missing"));
        return false;
    }
    return true;
}

// ---- NumPy .npy / .npz helpers -------------------------------------------

QByteArray numpyHeader(const QByteArray& descr,
                       const std::vector<qint64>& shape) {
    QByteArray shapeText;
    if (shape.empty()) {
        shapeText = "()";
    } else {
        shapeText = "(";
        for (size_t i = 0; i < shape.size(); ++i) {
            shapeText += QByteArray::number(shape[i]);
            if (i + 1 < shape.size()) shapeText += ", ";
        }
        if (shape.size() == 1) shapeText += ",";
        shapeText += ")";
    }
    QByteArray dict = "{'descr': '";
    dict += descr;
    dict += "', 'fortran_order': False, 'shape': ";
    dict += shapeText;
    dict += ", }";
    // NumPy v1 header: magic(6) + version(2) + header_len(2) + text, where
    // the total is padded to 64 bytes with spaces and ends in a newline.
    QByteArray text = dict;
    text.append('\n');
    const int pad = (64 - ((10 + text.size()) % 64)) % 64;
    text.chop(1);
    text.append(QByteArray(pad, ' '));
    text.append('\n');
    QByteArray header("\x93NUMPY\x01\x00", 8);
    putU16(header, static_cast<quint16>(text.size()));
    header += text;
    return header;
}

QByteArray npyFromBytes(const QByteArray& descr,
                        const std::vector<qint64>& shape,
                        const void* data,
                        size_t bytes) {
    QByteArray out = numpyHeader(descr, shape);
    if (bytes > 0) {
        out.append(static_cast<const char*>(data), static_cast<int>(bytes));
    }
    return out;
}

QByteArray npyFloat32(const std::vector<qint64>& shape,
                      const std::vector<float>& values) {
    return npyFromBytes(QByteArrayLiteral("<f4"), shape, values.data(),
                        values.size() * sizeof(float));
}

QByteArray npyFloat64(const std::vector<qint64>& shape,
                      const std::vector<double>& values) {
    return npyFromBytes(QByteArrayLiteral("<f8"), shape, values.data(),
                        values.size() * sizeof(double));
}

QByteArray npyInt64(const std::vector<qint64>& shape,
                    const qint64* values,
                    size_t count) {
    QByteArray data;
    data.reserve(static_cast<int>(count * 8));
    for (size_t i = 0; i < count; ++i) {
        putU64(data, static_cast<quint64>(values[i]));
    }
    return npyFromBytes(QByteArrayLiteral("<i8"), shape, data.constData(),
                        static_cast<size_t>(data.size()));
}

QByteArray npyScalarInt64(qint64 value) { return npyInt64({}, &value, 1); }

QByteArray npyUnicodeStrings(const QStringList& values) {
    int maxLen = 1;
    std::vector<QVector<uint>> encoded;
    encoded.reserve(static_cast<size_t>(values.size()));
    for (const QString& s : values) {
        const QVector<uint> u = s.toUcs4();
        maxLen = std::max(maxLen, static_cast<int>(u.size()));
        encoded.push_back(u);
    }
    QByteArray data;
    data.reserve(static_cast<int>(encoded.size() * maxLen * 4));
    for (const QVector<uint>& u : encoded) {
        for (int i = 0; i < maxLen; ++i) {
            putU32(data, i < u.size() ? static_cast<quint32>(u[i]) : 0u);
        }
    }
    const QByteArray descr =
            QByteArrayLiteral("<U") + QByteArray::number(maxLen);
    return npyFromBytes(descr, {static_cast<qint64>(values.size())},
                        data.constData(), static_cast<size_t>(data.size()));
}

// 0-d Unicode scalar (numpy `<U<len>` shape ()), matching a plain Python str
// saved by np.savez (e.g. trajectory.npz timestamp_source).
QByteArray npyUnicodeScalar(const QString& value) {
    const QVector<uint> u = value.toUcs4();
    const int length = std::max(1, static_cast<int>(u.size()));
    QByteArray data;
    data.reserve(length * 4);
    for (int i = 0; i < length; ++i) {
        putU32(data, i < u.size() ? static_cast<quint32>(u[i]) : 0u);
    }
    const QByteArray descr =
            QByteArrayLiteral("<U") + QByteArray::number(length);
    return npyFromBytes(descr, {}, data.constData(),
                        static_cast<size_t>(data.size()));
}

QByteArray npyBoolArray(const std::vector<uint8_t>& values) {
    return npyFromBytes(QByteArrayLiteral("|b1"),
                        {static_cast<qint64>(values.size())}, values.data(),
                        values.size());
}

// ---- TUM / trajectory helpers -------------------------------------------

QString tumText(const MultiViewReconResult& result,
                const MultiViewReconLoopPass& pass) {
    std::vector<float> poses;
    std::vector<double> timestamps;
    if (result.loopSlam && pass.trajectoryPoses16.size() >= 16) {
        poses.assign(pass.trajectoryPoses16.begin(),
                     pass.trajectoryPoses16.end());
        if (result.loopTimestamps.size() == int(poses.size() / 16)) {
            timestamps.assign(result.loopTimestamps.begin(),
                              result.loopTimestamps.end());
        }
    } else {
        poses.assign(pass.camPoses16.begin(), pass.camPoses16.end());
    }
    const size_t count = poses.size() / 16;
    if (timestamps.size() != count) {
        timestamps.resize(count);
        for (size_t i = 0; i < count; ++i)
            timestamps[i] = static_cast<double>(i);
    }
    QString text = QStringLiteral("# timestamp tx ty tz qx qy qz qw\n");
    for (size_t i = 0; i < count; ++i) {
        const float* m = &poses[i * 16];
        if (!finiteMatrix16(m)) continue;
        double R[9];
        if (!orthonormalizeRotation(m, R)) continue;
        double q[4];
        mat3ToQuat(R, q);
        char line[256];
        std::snprintf(line, sizeof(line),
                      "%.9f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n",
                      timestamps[i], static_cast<double>(m[3]),
                      static_cast<double>(m[7]), static_cast<double>(m[11]),
                      q[0], q[1], q[2], q[3]);
        text += QString::fromLatin1(line);
    }
    return text;
}

// ---- GLB builder ---------------------------------------------------------

struct GlbMesh {
    QJsonObject json;
};

struct GlbBuilder {
    QByteArray bin;
    QJsonArray bufferViews;
    QJsonArray accessors;
    QJsonArray meshes;
    QJsonArray nodes;
    QJsonArray materials;

    int addBufferView(const QByteArray& data, int target) {
        appendPadTo4(bin);
        const int offset = bin.size();
        bin.append(data);
        QJsonObject view;
        view.insert(QStringLiteral("buffer"), 0);
        view.insert(QStringLiteral("byteOffset"), offset);
        view.insert(QStringLiteral("byteLength"), data.size());
        if (target != 0) view.insert(QStringLiteral("target"), target);
        bufferViews.append(view);
        return bufferViews.size() - 1;
    }

    int addAccessor(const QByteArray& data,
                    int componentType,
                    const QString& type,
                    int count,
                    bool withMinMax,
                    const QVector<double>& minValues,
                    const QVector<double>& maxValues,
                    int target) {
        const int view = addBufferView(data, target);
        QJsonObject acc;
        acc.insert(QStringLiteral("bufferView"), view);
        acc.insert(QStringLiteral("componentType"), componentType);
        acc.insert(QStringLiteral("count"), count);
        acc.insert(QStringLiteral("type"), type);
        if (withMinMax) {
            QJsonArray mn, mx;
            for (double v : minValues) mn.append(v);
            for (double v : maxValues) mx.append(v);
            acc.insert(QStringLiteral("min"), mn);
            acc.insert(QStringLiteral("max"), mx);
        }
        accessors.append(acc);
        return accessors.size() - 1;
    }

    int addMaterial(double r, double g, double b, double a) {
        QJsonObject material;
        QJsonObject pbr;
        QJsonArray color;
        color.append(r);
        color.append(g);
        color.append(b);
        color.append(a);
        pbr.insert(QStringLiteral("baseColorFactor"), color);
        pbr.insert(QStringLiteral("metallicFactor"), 0.0);
        pbr.insert(QStringLiteral("roughnessFactor"), 0.8);
        material.insert(QStringLiteral("pbrMetallicRoughness"), pbr);
        material.insert(QStringLiteral("doubleSided"), true);
        materials.append(material);
        return materials.size() - 1;
    }
};

QByteArray packFloat3Vertices(const std::vector<float>& xyz,
                              QVector<double>* mn,
                              QVector<double>* mx) {
    QByteArray data;
    data.reserve(static_cast<int>(xyz.size() * 4));
    double minV[3] = {std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
    double maxV[3] = {-std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity(),
                      -std::numeric_limits<double>::infinity()};
    for (size_t i = 0; i + 2 < xyz.size(); i += 3) {
        for (int c = 0; c < 3; ++c) {
            const double v = xyz[i + c];
            minV[c] = std::min(minV[c], v);
            maxV[c] = std::max(maxV[c], v);
            putFloat(data, xyz[i + c]);
        }
    }
    if (mn != nullptr) {
        mn->clear();
        mx->clear();
        for (int c = 0; c < 3; ++c) {
            mn->append(minV[c]);
            mx->append(maxV[c]);
        }
    }
    return data;
}

// Upstream loopmap.utils.visualization.wireframe_mesh: a thin hexagonal
// prism ("tube") along each edge, non-indexed triangle vertices in the
// target (glTF) axes. Zero-length edges are skipped like upstream.
void appendWireframeTube(std::vector<float>& out,
                         const double a[3],
                         const double b[3],
                         double radius) {
    const double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!(len > 1e-12) || !(radius > 0.0)) return;
    const double axis[3] = {d[0] / len, d[1] / len, d[2] / len};
    double ref[3] = {0.0, 0.0, 1.0};
    if (std::fabs(axis[2]) > 0.9) {
        ref[0] = 1.0;
        ref[1] = 0.0;
        ref[2] = 0.0;
    }
    double u[3] = {axis[1] * ref[2] - axis[2] * ref[1],
                   axis[2] * ref[0] - axis[0] * ref[2],
                   axis[0] * ref[1] - axis[1] * ref[0]};
    const double un = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (!(un > 1e-12)) return;
    for (int k = 0; k < 3; ++k) u[k] /= un;
    const double v[3] = {axis[1] * u[2] - axis[2] * u[1],
                         axis[2] * u[0] - axis[0] * u[2],
                         axis[0] * u[1] - axis[1] * u[0]};
    constexpr int kSides = 6;
    constexpr double kTwoPi = 6.28318530717958647692;
    double ringA[kSides][3];
    double ringB[kSides][3];
    for (int i = 0; i < kSides; ++i) {
        const double theta = kTwoPi * double(i) / double(kSides);
        const double c = std::cos(theta) * radius;
        const double s = std::sin(theta) * radius;
        for (int k = 0; k < 3; ++k) {
            const double off = c * u[k] + s * v[k];
            ringA[i][k] = a[k] + off;
            ringB[i][k] = b[k] + off;
        }
    }
    auto addTriangle = [&out](const double p[3], const double q[3],
                              const double r[3]) {
        for (const double* point : {p, q, r}) {
            for (int k = 0; k < 3; ++k) {
                out.push_back(static_cast<float>(point[k]));
            }
        }
    };
    for (int i = 0; i < kSides; ++i) {
        const int j = (i + 1) % kSides;
        addTriangle(ringA[i], ringA[j], ringB[j]);
        addTriangle(ringA[i], ringB[j], ringB[i]);
        addTriangle(a, ringA[j], ringA[i]);
        addTriangle(b, ringB[i], ringB[j]);
    }
}

// numpy.percentile(norm(points - center), 90): linear interpolation on the
// ordered distances, clamped at 1e-6 for camera/trajectory sizing.
double percentile90Distance(const MultiViewReconLoopFilter::Selection& sel,
                            const double center[3]) {
    const int nPoints = sel.pointCount();
    if (nPoints <= 0) return 1.0;
    std::vector<float> radii(static_cast<size_t>(nPoints));
    for (int i = 0; i < nPoints; ++i) {
        const double dx = sel.xyz[i * 3 + 0] - center[0];
        const double dy = sel.xyz[i * 3 + 1] - center[1];
        const double dz = sel.xyz[i * 3 + 2] - center[2];
        radii[static_cast<size_t>(i)] =
                static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    const double rank = 0.9 * double(nPoints - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const double frac = rank - double(lo);
    std::nth_element(radii.begin(), radii.begin() + lo, radii.end());
    const double lower = static_cast<double>(radii[lo]);
    double p90 = lower;
    if (lo + 1 < radii.size()) {
        const double upper = static_cast<double>(
                *std::min_element(radii.begin() + lo + 1, radii.end()));
        p90 = lower + frac * (upper - lower);
    }
    return std::max(p90, 1e-6);
}

// Scene center (per-axis median) and extent (90th percentile distance) of a
// selected display cloud (upstream reconstruction_scene / add_trajectory).
void computeSceneCenterExtent(const MultiViewReconLoopFilter::Selection& sel,
                              double center[3],
                              double* outExtent) {
    center[0] = center[1] = center[2] = 0.0;
    double extent = 1.0;
    const int nPoints = sel.pointCount();
    if (nPoints > 0) {
        std::vector<float> xs(static_cast<size_t>(nPoints));
        std::vector<float> ys(static_cast<size_t>(nPoints));
        std::vector<float> zs(static_cast<size_t>(nPoints));
        for (int i = 0; i < nPoints; ++i) {
            xs[static_cast<size_t>(i)] = sel.xyz[i * 3 + 0];
            ys[static_cast<size_t>(i)] = sel.xyz[i * 3 + 1];
            zs[static_cast<size_t>(i)] = sel.xyz[i * 3 + 2];
        }
        auto medianOf = [](std::vector<float>& v) {
            const size_t n = v.size();
            const size_t mid = n / 2;
            std::nth_element(v.begin(), v.begin() + mid, v.end());
            const double upper = static_cast<double>(v[mid]);
            if (n % 2 == 1) return upper;
            const double lower = static_cast<double>(
                    *std::max_element(v.begin(), v.begin() + mid));
            return 0.5 * (upper + lower);
        };
        center[0] = medianOf(xs);
        center[1] = medianOf(ys);
        center[2] = medianOf(zs);
        extent = percentile90Distance(sel, center);
    }
    if (outExtent != nullptr) *outExtent = extent;
}

bool buildGlb(const MultiViewReconResult& result,
              const MultiViewReconLoopPass& pass,
              const ExportOptions& options,
              const QString& path,
              QString* error) {
    const int views = result.viewCount;
    const int height = result.denseHeight;
    const int width = result.denseWidth;
    if (views <= 0 || height <= 0 || width <= 0) {
        setError(error, QStringLiteral("invalid dense grid"));
        return false;
    }
    if (options.includeCameras && (pass.camPoses16.size() != views * 16 ||
                                   pass.intrinsics.size() != views * 4)) {
        setError(error, QStringLiteral("decoded pass cameras are incomplete"));
        return false;
    }
    // Points follow the upstream viewer select_points path on dense passes
    // (filters + max_points); preview-only results fall back to the stored
    // display sample with the brightness filters.
    MultiViewReconLoopFilter::Selection selection;
    if (MultiViewReconLoopFilter::hasDenseGrid(result, pass)) {
        if (!MultiViewReconLoopFilter::selectDisplayPoints(
                    result, pass, options.filters, options.nonSkyMasks,
                    &selection, error)) {
            return false;
        }
    } else {
        MultiViewReconLoopFilter::selectPreviewPoints(pass, options.filters,
                                                      &selection);
    }
    const int nPoints = selection.pointCount();
    // Scene center / extent come from the selected points; with a shared
    // reference pass (K_stop) every exported pass uses that pass's frame
    // instead (upstream shared center and camera scale).
    double center[3] = {0.0, 0.0, 0.0};
    double extent = 1.0;
    if (options.sharedCenterPass != nullptr &&
        options.sharedCenterPass != &pass) {
        MultiViewReconLoopFilter::Selection reference;
        if (MultiViewReconLoopFilter::hasDenseGrid(result,
                                                   *options.sharedCenterPass)) {
            if (!MultiViewReconLoopFilter::selectDisplayPoints(
                        result, *options.sharedCenterPass, options.filters,
                        options.nonSkyMasks, &reference, error)) {
                return false;
            }
        } else {
            MultiViewReconLoopFilter::selectPreviewPoints(
                    *options.sharedCenterPass, options.filters, &reference);
        }
        computeSceneCenterExtent(reference, center, &extent);
    } else {
        computeSceneCenterExtent(selection, center, &extent);
    }

    GlbBuilder glb;
    QJsonArray sceneNodes;
    if (nPoints > 0) {
        // OpenCV -> glTF axes: diag(1, -1, -1); centers the scene on `center`.
        std::vector<float> pointVerts(static_cast<size_t>(nPoints) * 3);
        std::vector<float> pointColors(static_cast<size_t>(nPoints) * 3);
        for (int i = 0; i < nPoints; ++i) {
            pointVerts[static_cast<size_t>(i) * 3 + 0] =
                    selection.xyz[i * 3 + 0] - static_cast<float>(center[0]);
            pointVerts[static_cast<size_t>(i) * 3 + 1] =
                    -(selection.xyz[i * 3 + 1] - static_cast<float>(center[1]));
            pointVerts[static_cast<size_t>(i) * 3 + 2] =
                    -(selection.xyz[i * 3 + 2] - static_cast<float>(center[2]));
            for (int c = 0; c < 3; ++c) {
                const int ci = i * 3 + c;
                pointColors[static_cast<size_t>(ci)] =
                        ci < selection.rgb.size() ? selection.rgb[ci] / 255.0f
                                                  : 1.0f;
            }
        }
        QVector<double> mn, mx;
        const QByteArray posBytes = packFloat3Vertices(pointVerts, &mn, &mx);
        const int posAcc =
                glb.addAccessor(posBytes, 5126, QStringLiteral("VEC3"), nPoints,
                                true, mn, mx, 34962);
        QByteArray colorBytes;
        colorBytes.reserve(static_cast<int>(pointColors.size() * 4));
        for (float v : pointColors) putFloat(colorBytes, v);
        const int colorAcc =
                glb.addAccessor(colorBytes, 5126, QStringLiteral("VEC3"),
                                nPoints, false, {}, {}, 34962);
        const int pointsMaterial = glb.addMaterial(1.0, 1.0, 1.0, 1.0);
        QJsonObject pointsPrimitive;
        QJsonObject pointsAttr;
        pointsAttr.insert(QStringLiteral("POSITION"), posAcc);
        pointsAttr.insert(QStringLiteral("COLOR_0"), colorAcc);
        pointsPrimitive.insert(QStringLiteral("attributes"), pointsAttr);
        pointsPrimitive.insert(QStringLiteral("material"), pointsMaterial);
        pointsPrimitive.insert(QStringLiteral("mode"), 0);
        QJsonObject pointsMesh;
        pointsMesh.insert(QStringLiteral("name"), QStringLiteral("points"));
        pointsMesh.insert(QStringLiteral("primitives"),
                          QJsonArray{pointsPrimitive});
        const int pointsMeshIndex = glb.meshes.size();
        glb.meshes.append(pointsMesh);
        QJsonObject pointsNode;
        pointsNode.insert(QStringLiteral("name"), QStringLiteral("points"));
        pointsNode.insert(QStringLiteral("mesh"), pointsMeshIndex);
        const int pointsNodeIndex = glb.nodes.size();
        glb.nodes.append(pointsNode);
        sceneNodes.append(pointsNodeIndex);
    }

    const double cameraScale = 0.1 * extent;
    for (int v = 0; options.includeCameras && v < views; ++v) {
        const float* c2w = &pass.camPoses16[v * 16];
        if (!finiteMatrix16(c2w)) continue;
        const float* kin = &pass.intrinsics[v * 4];
        double K[9];
        if (!intrinsicMatrix(kin, K)) continue;
        // Local frustum vertices in camera (OpenCV) axes, then C =
        // diag(1,-1,-1).
        const double corners[4][2] = {{-0.5, -0.5},
                                      {width - 0.5, -0.5},
                                      {width - 0.5, height - 0.5},
                                      {-0.5, height - 0.5}};
        double local[5][3];
        local[0][0] = local[0][1] = local[0][2] = 0.0;
        for (int c = 0; c < 4; ++c) {
            const double y = (corners[c][1] - K[5]) / K[4];
            const double x = (corners[c][0] - K[2] - K[1] * y) / K[0];
            local[c + 1][0] = x * cameraScale;
            local[c + 1][1] = -(y * cameraScale);
            local[c + 1][2] = -cameraScale;
        }
        const int edges[8][2] = {{0, 1}, {0, 2}, {0, 3}, {0, 4},
                                 {1, 2}, {2, 3}, {3, 4}, {4, 1}};
        std::vector<float> camVerts;
        for (const auto& e : edges) {
            appendWireframeTube(camVerts, local[e[0]], local[e[1]],
                                0.015 * cameraScale);
        }
        QVector<double> cmn, cmx;
        const QByteArray camPos = packFloat3Vertices(camVerts, &cmn, &cmx);
        const int camAcc = glb.addAccessor(
                camPos, 5126, QStringLiteral("VEC3"),
                static_cast<int>(camVerts.size() / 3), true, cmn, cmx, 34962);
        int cameraMaterial = 1;
        if (glb.materials.size() < 2) {
            cameraMaterial = glb.addMaterial(214.0 / 255.0, 40.0 / 255.0,
                                             57.0 / 255.0, 1.0);
        }
        QJsonObject prim;
        QJsonObject attr;
        attr.insert(QStringLiteral("POSITION"), camAcc);
        prim.insert(QStringLiteral("attributes"), attr);
        prim.insert(QStringLiteral("material"), cameraMaterial);
        prim.insert(QStringLiteral("mode"), 4);
        const QString camName =
                QStringLiteral("camera_%1").arg(v, 3, 10, QLatin1Char('0'));
        QJsonObject mesh;
        mesh.insert(QStringLiteral("name"), camName);
        mesh.insert(QStringLiteral("primitives"), QJsonArray{prim});
        const int meshIndex = glb.meshes.size();
        glb.meshes.append(mesh);
        // Node matrix = [C R C | C (t - center)] in column-major order,
        // C = diag(1, -1, -1).
        double R[9];
        if (!orthonormalizeRotation(c2w, R)) continue;
        const double tx = static_cast<double>(c2w[3]) - center[0];
        const double ty = -(static_cast<double>(c2w[7]) - center[1]);
        const double tz = -(static_cast<double>(c2w[11]) - center[2]);
        QJsonArray matrix;
        matrix.append(R[0]);
        matrix.append(-R[3]);
        matrix.append(-R[6]);
        matrix.append(0.0);
        matrix.append(-R[1]);
        matrix.append(R[4]);
        matrix.append(R[7]);
        matrix.append(0.0);
        matrix.append(-R[2]);
        matrix.append(R[5]);
        matrix.append(R[8]);
        matrix.append(0.0);
        matrix.append(tx);
        matrix.append(ty);
        matrix.append(tz);
        matrix.append(1.0);
        QJsonObject node;
        node.insert(QStringLiteral("name"), camName);
        node.insert(QStringLiteral("mesh"), meshIndex);
        node.insert(QStringLiteral("matrix"), matrix);
        const int nodeIndex = glb.nodes.size();
        glb.nodes.append(node);
        sceneNodes.append(nodeIndex);
    }
    if (result.loopSlam && pass.trajectoryPoses16.size() >= 32 &&
        options.includeCameras && options.includeTrajectory) {
        const int frames = pass.trajectoryPoses16.size() / 16;
        std::vector<int> idx;
        const int maxSeg = 2000;
        if (frames <= maxSeg + 1) {
            for (int i = 0; i < frames; ++i) idx.push_back(i);
        } else {
            for (int i = 0; i <= maxSeg; ++i) {
                idx.push_back(static_cast<int>(std::llround(
                        double(i) * double(frames - 1) / double(maxSeg))));
            }
        }
        std::vector<float> pathVerts;
        // Upstream add_trajectory measures this pass's points around the
        // shared scene center for the tube radius.
        const double pathExtent =
                options.sharedCenterPass != nullptr &&
                                options.sharedCenterPass != &pass
                        ? percentile90Distance(selection, center)
                        : extent;
        const double pathRadius = 0.004 * std::max(pathExtent, 1e-6);
        double previous[3] = {0.0, 0.0, 0.0};
        bool havePrevious = false;
        for (int fi : idx) {
            const float* m = &pass.trajectoryPoses16[fi * 16];
            if (!finiteMatrix16(m)) {
                havePrevious = false;
                continue;
            }
            const double current[3] = {
                    static_cast<double>(m[3]) - center[0],
                    -(static_cast<double>(m[7]) - center[1]),
                    -(static_cast<double>(m[11]) - center[2])};
            if (havePrevious) {
                appendWireframeTube(pathVerts, previous, current, pathRadius);
            }
            for (int k = 0; k < 3; ++k) previous[k] = current[k];
            havePrevious = true;
        }
        if (!pathVerts.empty()) {
            QVector<double> pmn, pmx;
            const QByteArray pathPos =
                    packFloat3Vertices(pathVerts, &pmn, &pmx);
            const int pathAcc =
                    glb.addAccessor(pathPos, 5126, QStringLiteral("VEC3"),
                                    static_cast<int>(pathVerts.size() / 3),
                                    true, pmn, pmx, 34962);
            const int pathMat = glb.addMaterial(40.0 / 255.0, 40.0 / 255.0,
                                                40.0 / 255.0, 1.0);
            QJsonObject prim;
            QJsonObject attr;
            attr.insert(QStringLiteral("POSITION"), pathAcc);
            prim.insert(QStringLiteral("attributes"), attr);
            prim.insert(QStringLiteral("material"), pathMat);
            prim.insert(QStringLiteral("mode"), 4);
            QJsonObject mesh;
            mesh.insert(QStringLiteral("name"), QStringLiteral("trajectory"));
            mesh.insert(QStringLiteral("primitives"), QJsonArray{prim});
            const int meshIndex = glb.meshes.size();
            glb.meshes.append(mesh);
            QJsonObject node;
            node.insert(QStringLiteral("name"), QStringLiteral("trajectory"));
            node.insert(QStringLiteral("mesh"), meshIndex);
            const int nodeIndex = glb.nodes.size();
            glb.nodes.append(node);
            sceneNodes.append(nodeIndex);
        }
    }

    QJsonObject root;
    QJsonObject asset;
    asset.insert(QStringLiteral("version"), QStringLiteral("2.0"));
    asset.insert(QStringLiteral("generator"),
                 QStringLiteral("ACloudViewer LoopMap"));
    root.insert(QStringLiteral("asset"), asset);
    root.insert(QStringLiteral("scene"), 0);
    QJsonObject scene;
    scene.insert(QStringLiteral("nodes"), sceneNodes);
    root.insert(QStringLiteral("scenes"), QJsonArray{scene});
    root.insert(QStringLiteral("nodes"), glb.nodes);
    root.insert(QStringLiteral("meshes"), glb.meshes);
    root.insert(QStringLiteral("materials"), glb.materials);
    root.insert(QStringLiteral("accessors"), glb.accessors);
    root.insert(QStringLiteral("bufferViews"), glb.bufferViews);
    QJsonObject buffer;
    appendPadTo4(glb.bin);
    buffer.insert(QStringLiteral("byteLength"), glb.bin.size());
    root.insert(QStringLiteral("buffers"), QJsonArray{buffer});
    QByteArray json = QJsonDocument(root).toJson(QJsonDocument::Compact);
    while (json.size() % 4 != 0) json.append(' ');
    QByteArray out("\x67\x6c\x54\x46", 4);
    putU32(out, 2);
    const quint32 total =
            static_cast<quint32>(12 + 8 + json.size() + 8 + glb.bin.size());
    putU32(out, total);
    putU32(out, static_cast<quint32>(json.size()));
    putU32(out, 0x4E4F534A);  // JSON
    out += json;
    putU32(out, static_cast<quint32>(glb.bin.size()));
    putU32(out, 0x004E4942);  // BIN
    out += glb.bin;
    return writeFile(path, out, error);
}

// ---- COLMAP binary ZIP ---------------------------------------------------

std::vector<int> fairBudgets(const std::vector<int>& counts, int budget) {
    const int views = static_cast<int>(counts.size());
    std::vector<int> quotas(static_cast<size_t>(views), 0);
    if (budget <= 0) return quotas;
    long long total = 0;
    int maxCount = 0;
    for (int c : counts) {
        total += c;
        maxCount = std::max(maxCount, c);
    }
    if (total <= budget) {
        quotas = counts;
        return quotas;
    }
    int low = 0;
    int high = maxCount;
    while (high - low > 1) {
        const int mid = (low + high) / 2;
        long long sum = 0;
        for (int c : counts) sum += std::min(c, mid);
        if (sum <= budget) {
            low = mid;
        } else {
            high = mid;
        }
    }
    long long used = 0;
    for (int i = 0; i < views; ++i) {
        quotas[static_cast<size_t>(i)] =
                std::min(counts[static_cast<size_t>(i)], low);
        used += quotas[static_cast<size_t>(i)];
    }
    int remainder = static_cast<int>(budget - used);
    for (int i = 0; i < views && remainder > 0; ++i) {
        if (counts[static_cast<size_t>(i)] > low) {
            ++quotas[static_cast<size_t>(i)];
            --remainder;
        }
    }
    return quotas;
}

bool buildColmapZip(const MultiViewReconResult& result,
                    const MultiViewReconLoopPass& pass,
                    const ExportOptions& options,
                    const QString& path,
                    QString* error) {
    if (!validateDensePass(result, pass, error)) return false;
    const int views = result.viewCount;
    const int height = result.denseHeight;
    const int width = result.denseWidth;
    const size_t plane = static_cast<size_t>(height) * width;
    constexpr int kMaxPoints = 100000;
    // Upstream _export_colmap applies the active viewer filters (sky/edge
    // masks + black/white background) to the eligible observations; frame
    // selection (GLB/viewer only) does not change the COLMAP export.
    const auto& filters = options.filters;
    QVector<quint8> edges;
    if (filters.filterEdges &&
        !MultiViewReconLoopFilter::nonEdgeMasks(pass, views, height, width,
                                                &edges, error)) {
        return false;
    }
    if (filters.maskSky &&
        options.nonSkyMasks.size() != int(static_cast<size_t>(views) * plane)) {
        setError(error,
                 QStringLiteral("non-sky masks of the sequence are missing"));
        return false;
    }

    struct ViewData {
        double R[9] = {0};  // world-to-camera rotation (row-major)
        double t[3] = {0};
        double qwxyz[4] = {0};
        double fx = 0, fy = 0, cx = 0, cy = 0;
        QImage rgbImage;
        std::vector<int> validPixels;
    };
    std::vector<ViewData> viewsData(static_cast<size_t>(views));
    for (int v = 0; v < views; ++v) {
        const float* c2w = &pass.camPoses16[v * 16];
        if (!finiteMatrix16(c2w)) {
            setError(error,
                     QStringLiteral("camera pose of view %1 is not finite")
                             .arg(v + 1));
            return false;
        }
        double Rc[9];
        if (!orthonormalizeRotation(c2w, Rc)) {
            setError(error,
                     QStringLiteral("camera pose of view %1 is degenerate")
                             .arg(v + 1));
            return false;
        }
        ViewData& vd = viewsData[static_cast<size_t>(v)];
        // world-to-camera = transpose(R_c2w); t_w2c = -R_w2c * t_c2w.
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) vd.R[r * 3 + c] = Rc[c * 3 + r];
        const double tx = c2w[3], ty = c2w[7], tz = c2w[11];
        vd.t[0] = -(vd.R[0] * tx + vd.R[1] * ty + vd.R[2] * tz);
        vd.t[1] = -(vd.R[3] * tx + vd.R[4] * ty + vd.R[5] * tz);
        vd.t[2] = -(vd.R[6] * tx + vd.R[7] * ty + vd.R[8] * tz);
        double qxyzw[4];
        mat3ToQuat(vd.R, qxyzw);
        vd.qwxyz[0] = qxyzw[3];
        vd.qwxyz[1] = qxyzw[0];
        vd.qwxyz[2] = qxyzw[1];
        vd.qwxyz[3] = qxyzw[2];
        double K[9];
        if (!intrinsicMatrix(&pass.intrinsics[v * 4], K)) {
            setError(error, QStringLiteral("intrinsics of view %1 are invalid")
                                    .arg(v + 1));
            return false;
        }
        vd.fx = K[0];
        vd.fy = K[4];
        vd.cx = K[2];
        vd.cy = K[5];
        const QImage& sourceImage = result.loopImages[v];
        vd.rgbImage =
                sourceImage.format() == QImage::Format_RGB888
                        ? sourceImage
                        : sourceImage.convertToFormat(QImage::Format_RGB888);
        if (vd.rgbImage.width() != width || vd.rgbImage.height() != height) {
            setError(error,
                     QStringLiteral("processed image of view %1 does not "
                                    "match the %2x%3 grid")
                             .arg(v + 1)
                             .arg(width)
                             .arg(height));
            return false;
        }
        const float* pts = &pass.points[static_cast<size_t>(v) * plane * 3];
        const quint8* edgeRow =
                filters.filterEdges
                        ? edges.constData() + static_cast<size_t>(v) * plane
                        : nullptr;
        const quint8* skyRow = filters.maskSky
                                       ? options.nonSkyMasks.constData() +
                                                 static_cast<size_t>(v) * plane
                                       : nullptr;
        vd.validPixels.reserve(plane / 2);
        for (size_t idx = 0; idx < plane; ++idx) {
            const float* p = &pts[idx * 3];
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
                !std::isfinite(p[2]))
                continue;
            if (skyRow != nullptr && skyRow[idx] == 0) continue;
            if (edgeRow != nullptr && edgeRow[idx] == 0) continue;
            if (filters.filterBlack || filters.filterWhite) {
                const int y =
                        static_cast<int>(idx / static_cast<size_t>(width));
                const int x =
                        static_cast<int>(idx % static_cast<size_t>(width));
                const QRgb color = vd.rgbImage.pixel(x, y);
                const int sum = qRed(color) + qGreen(color) + qBlue(color);
                // Upstream thresholds on RGB in [0,1]:
                // sum > 3*16/255 (= 48/255), sum < 3*240/255 (= 720/255).
                if (filters.filterBlack && !(sum > 48)) continue;
                if (filters.filterWhite && !(sum < 720)) continue;
            }
            const double xc =
                    vd.R[0] * p[0] + vd.R[1] * p[1] + vd.R[2] * p[2] + vd.t[0];
            const double yc =
                    vd.R[3] * p[0] + vd.R[4] * p[1] + vd.R[5] * p[2] + vd.t[1];
            const double zc =
                    vd.R[6] * p[0] + vd.R[7] * p[1] + vd.R[8] * p[2] + vd.t[2];
            if (!std::isfinite(zc) || !(zc > 0.0)) continue;
            const double u = xc / zc * vd.fx + vd.cx + 0.5;
            const double w = yc / zc * vd.fy + vd.cy + 0.5;
            if (!std::isfinite(std::hypot(u, w))) continue;
            vd.validPixels.push_back(static_cast<int>(idx));
        }
    }
    std::vector<int> counts(static_cast<size_t>(views));
    for (int v = 0; v < views; ++v)
        counts[static_cast<size_t>(v)] = static_cast<int>(
                viewsData[static_cast<size_t>(v)].validPixels.size());
    const std::vector<int> quotas = fairBudgets(counts, kMaxPoints);

    QByteArray cameras;
    QByteArray images;
    QByteArray rigs;
    QByteArray frames;
    QByteArray pointRecords;
    putU64(cameras, static_cast<quint64>(views));
    putU64(images, static_cast<quint64>(views));
    putU64(rigs, static_cast<quint64>(views));
    putU64(frames, static_cast<quint64>(views));
    quint64 pointCount = 0;
    struct PendingPng {
        QString name;
        QByteArray bytes;
    };
    std::vector<PendingPng> pngs;
    // Upstream write_colmap_zip: one Generator(0) shared by all views, drawn
    // only when a view's eligible pixels exceed its fair quota, then sorted.
    MultiViewReconScene::NumpyPcg64 rng(0);

    for (int v = 0; v < views; ++v) {
        ViewData& vd = viewsData[static_cast<size_t>(v)];
        const int imageId = v + 1;
        const QString name = QStringLiteral("frame_%1.png")
                                     .arg(imageId, 6, 10, QLatin1Char('0'));
        putI32(cameras, imageId);
        putI32(cameras, 1);  // PINHOLE
        putU64(cameras, static_cast<quint64>(width));
        putU64(cameras, static_cast<quint64>(height));
        putDouble(cameras, vd.fx);
        putDouble(cameras, vd.fy);
        putDouble(cameras, vd.cx + 0.5);
        putDouble(cameras, vd.cy + 0.5);

        putI32(images, imageId);
        for (int k = 0; k < 4; ++k) putDouble(images, vd.qwxyz[k]);
        for (int k = 0; k < 3; ++k) putDouble(images, vd.t[k]);
        putI32(images, imageId);

        putU32(rigs, static_cast<quint32>(imageId));
        putU32(rigs, 1);
        putI32(rigs, 0);
        putU32(rigs, static_cast<quint32>(imageId));

        putU32(frames, static_cast<quint32>(imageId));
        putU32(frames, static_cast<quint32>(imageId));
        for (int k = 0; k < 4; ++k) putDouble(frames, vd.qwxyz[k]);
        for (int k = 0; k < 3; ++k) putDouble(frames, vd.t[k]);
        putI32(frames, 1);
        putI32(frames, 0);
        putU32(frames, static_cast<quint32>(imageId));
        putU64(frames, static_cast<quint64>(imageId));

        const QByteArray ascii = name.toLatin1();
        images.append(ascii);
        images.append('\0');

        const QImage& rgb = vd.rgbImage;
        QByteArray png;
        QBuffer buffer(&png);
        if (!buffer.open(QIODevice::WriteOnly) || !rgb.save(&buffer, "PNG")) {
            setError(
                    error,
                    QStringLiteral("cannot encode PNG for view %1").arg(v + 1));
            return false;
        }
        pngs.push_back({QStringLiteral("images/") + name, png});

        const int quota = quotas[static_cast<size_t>(v)];
        std::vector<int> selected;
        if (quota > 0) {
            const auto& valid = vd.validPixels;
            if (static_cast<int>(valid.size()) <= quota) {
                selected = valid;
            } else {
                const QVector<qint64> picked =
                        rng.choiceSorted(qint64(valid.size()), qint64(quota));
                selected.reserve(static_cast<size_t>(picked.size()));
                for (qint64 idx : picked)
                    selected.push_back(valid[static_cast<size_t>(idx)]);
            }
        }
        putU64(images, static_cast<quint64>(selected.size()));
        const float* pts = &pass.points[static_cast<size_t>(v) * plane * 3];
        const QImage& img = vd.rgbImage;
        for (size_t k = 0; k < selected.size(); ++k) {
            const int pix = selected[k];
            const int y = pix / width;
            const int x = pix % width;
            const float* p = &pts[static_cast<size_t>(pix) * 3];
            const double xc =
                    vd.R[0] * p[0] + vd.R[1] * p[1] + vd.R[2] * p[2] + vd.t[0];
            const double yc =
                    vd.R[3] * p[0] + vd.R[4] * p[1] + vd.R[5] * p[2] + vd.t[1];
            const double zc =
                    vd.R[6] * p[0] + vd.R[7] * p[1] + vd.R[8] * p[2] + vd.t[2];
            const double px = x + 0.5;
            const double py = y + 0.5;
            const double u = xc / zc * vd.fx + vd.cx + 0.5;
            const double w = yc / zc * vd.fy + vd.cy + 0.5;
            const double err =
                    std::sqrt((u - px) * (u - px) + (w - py) * (w - py));
            if (!std::isfinite(err)) {
                setError(error,
                         QStringLiteral("nonfinite COLMAP reprojection error "
                                        "in view %1")
                                 .arg(v + 1));
                return false;
            }
            const quint64 pointId = pointCount + 1;
            putDouble(images, px);
            putDouble(images, py);
            putU64(images, pointId);
            putU64(pointRecords, pointId);
            putDouble(pointRecords, p[0]);
            putDouble(pointRecords, p[1]);
            putDouble(pointRecords, p[2]);
            const QRgb color = img.pixel(x, y);
            pointRecords.append(char(qRed(color)));
            pointRecords.append(char(qGreen(color)));
            pointRecords.append(char(qBlue(color)));
            putDouble(pointRecords, err);
            putU64(pointRecords, 1);
            putI32(pointRecords, imageId);
            putI32(pointRecords, static_cast<qint32>(k));
            ++pointCount;
        }
    }
    QByteArray points3D;
    putU64(points3D, pointCount);
    points3D += pointRecords;

    if (!ensureParentDir(path, error)) return false;
    ZipWriter zip(path);
    if (!zip.isOpen()) {
        setError(error, QStringLiteral("cannot create %1").arg(path));
        return false;
    }
    if (!zip.addFile(QStringLiteral("sparse/0/cameras.bin"), cameras) ||
        !zip.addFile(QStringLiteral("sparse/0/images.bin"), images) ||
        !zip.addFile(QStringLiteral("sparse/0/rigs.bin"), rigs) ||
        !zip.addFile(QStringLiteral("sparse/0/frames.bin"), frames) ||
        !zip.addFile(QStringLiteral("sparse/0/points3D.bin"), points3D)) {
        setError(error, QStringLiteral("cannot write COLMAP archive members"));
        return false;
    }
    for (const PendingPng& png : pngs) {
        if (!zip.addFile(png.name, png.bytes, false)) {
            setError(error, QStringLiteral("cannot write %1").arg(png.name));
            return false;
        }
    }
    return zip.finish(error);
}

bool exportNpz(const MultiViewReconResult& result,
               const MultiViewReconLoopPass& pass,
               const QString& path,
               QString* error) {
    if (!validateDensePass(result, pass, error)) return false;
    const int views = result.viewCount;
    const int height = result.denseHeight;
    const int width = result.denseWidth;
    const size_t plane = static_cast<size_t>(height) * width;
    // images: float32 RGB (V, 3, H, W) in [0, 1].
    std::vector<float> images(static_cast<size_t>(views) * 3 * plane);
    for (int v = 0; v < views; ++v) {
        const QImage img =
                result.loopImages[v].convertToFormat(QImage::Format_RGB888);
        if (img.width() != width || img.height() != height) {
            setError(error,
                     QStringLiteral("processed image of view %1 does not "
                                    "match the inference grid")
                             .arg(v + 1));
            return false;
        }
        for (int y = 0; y < height; ++y) {
            const uchar* line = img.constScanLine(y);
            for (int x = 0; x < width; ++x) {
                const size_t idx = static_cast<size_t>(y) * width + x;
                for (int c = 0; c < 3; ++c) {
                    images[(static_cast<size_t>(v) * 3 + c) * plane + idx] =
                            static_cast<float>(line[x * 3 + c]) / 255.0f;
                }
            }
        }
    }
    std::vector<float> intrinsics(static_cast<size_t>(views) * 9, 0.0f);
    for (int v = 0; v < views; ++v) {
        double K[9];
        if (!intrinsicMatrix(&pass.intrinsics[v * 4], K)) {
            setError(error, QStringLiteral("intrinsics of view %1 are invalid")
                                    .arg(v + 1));
            return false;
        }
        for (int k = 0; k < 9; ++k) {
            intrinsics[static_cast<size_t>(v) * 9 + k] =
                    static_cast<float>(K[k]);
        }
    }
    std::vector<float> depth(pass.depth.begin(), pass.depth.end());
    std::vector<float> points(pass.points.begin(), pass.points.end());
    std::vector<float> c2w(pass.camPoses16.begin(), pass.camPoses16.end());
    QStringList frames;
    frames.reserve(views);
    for (int v = 0; v < views; ++v) frames << frameLabel(result, v);

    if (!ensureParentDir(path, error)) return false;
    ZipWriter zip(path);
    if (!zip.isOpen()) {
        setError(error, QStringLiteral("cannot create %1").arg(path));
        return false;
    }
    if (!zip.addFile(QStringLiteral("images.npy"),
                     npyFloat32({views, 3, height, width}, images), false) ||
        !zip.addFile(QStringLiteral("camera_to_world.npy"),
                     npyFloat32({views, 4, 4}, c2w), false) ||
        !zip.addFile(QStringLiteral("intrinsics.npy"),
                     npyFloat32({views, 3, 3}, intrinsics), false) ||
        !zip.addFile(QStringLiteral("depth.npy"),
                     npyFloat32({views, height, width}, depth), false) ||
        !zip.addFile(QStringLiteral("points.npy"),
                     npyFloat32({views, height, width, 3}, points), false) ||
        !zip.addFile(QStringLiteral("refinement_steps.npy"),
                     npyScalarInt64(pass.step), false) ||
        !zip.addFile(QStringLiteral("frames.npy"), npyUnicodeStrings(frames),
                     false)) {
        setError(error, QStringLiteral("cannot write NPZ archive members"));
        return false;
    }
    if (result.loopSlam && !result.loopKeyframePositions.isEmpty()) {
        std::vector<qint64> kf;
        kf.reserve(static_cast<size_t>(result.loopKeyframePositions.size()));
        for (int p : result.loopKeyframePositions) kf.push_back(p);
        if (!zip.addFile(QStringLiteral("keyframes.npy"),
                         npyInt64({static_cast<qint64>(kf.size())}, kf.data(),
                                  kf.size()),
                         false)) {
            setError(error,
                     QStringLiteral("cannot write NPZ keyframes member"));
            return false;
        }
    }
    return zip.finish(error);
}

bool exportTrajectoryNpz(const MultiViewReconResult& result,
                         const MultiViewReconLoopPass& pass,
                         const QString& path,
                         QString* error) {
    if (!result.loopSlam || pass.trajectoryPoses16.size() < 16 ||
        result.loopSourceFrameCount <= 0) {
        setError(error, QStringLiteral("SLAM trajectory requires keyframe-SLAM "
                                       "output"));
        return false;
    }
    const int frames = result.loopSourceFrameCount;
    if (pass.trajectoryPoses16.size() != frames * 16 ||
        pass.trajectoryIntrinsics.size() != frames * 4) {
        setError(error,
                 QStringLiteral("SLAM trajectory does not cover all frames"));
        return false;
    }
    // Upstream interpolates in float64 (keyframe poses cast to double), so
    // trajectory.npz stores floats in double precision.
    std::vector<double> c2w(pass.trajectoryPoses16.begin(),
                            pass.trajectoryPoses16.end());
    std::vector<double> intrinsics(static_cast<size_t>(frames) * 9, 0.0);
    for (int i = 0; i < frames; ++i) {
        double K[9];
        if (!intrinsicMatrix(&pass.trajectoryIntrinsics[i * 4], K)) {
            setError(error,
                     QStringLiteral("SLAM intrinsics of frame %1 are invalid")
                             .arg(i));
            return false;
        }
        for (int k = 0; k < 9; ++k) {
            intrinsics[static_cast<size_t>(i) * 9 + k] = K[k];
        }
    }
    std::vector<double> timestamps;
    if (result.loopTimestamps.size() == frames) {
        timestamps.assign(result.loopTimestamps.begin(),
                          result.loopTimestamps.end());
    } else {
        timestamps.resize(static_cast<size_t>(frames));
        for (int i = 0; i < frames; ++i)
            timestamps[static_cast<size_t>(i)] = static_cast<double>(i);
    }
    std::vector<uint8_t> isKeyframe(static_cast<size_t>(frames), 0);
    for (int pos : result.loopKeyframePositions) {
        if (pos >= 0 && pos < frames) isKeyframe[static_cast<size_t>(pos)] = 1;
    }
    std::vector<qint64> keyframes;
    keyframes.reserve(static_cast<size_t>(result.loopKeyframePositions.size()));
    for (int p : result.loopKeyframePositions) keyframes.push_back(p);
    QStringList labels = result.loopSequenceLabels;
    if (labels.size() != frames) {
        labels.clear();
        for (int i = 0; i < frames; ++i) {
            labels << QStringLiteral("frame_%1.png")
                              .arg(i + 1, 6, 10, QLatin1Char('0'));
        }
    }
    const QString timestampSource = result.loopTimestampSource.isEmpty()
                                            ? QStringLiteral("frame_index")
                                            : result.loopTimestampSource;
    if (!ensureParentDir(path, error)) return false;
    ZipWriter zip(path);
    if (!zip.isOpen()) {
        setError(error, QStringLiteral("cannot create %1").arg(path));
        return false;
    }
    bool ok = zip.addFile(QStringLiteral("camera_to_world.npy"),
                          npyFloat64({frames, 4, 4}, c2w), false) &&
              zip.addFile(QStringLiteral("intrinsics.npy"),
                          npyFloat64({frames, 3, 3}, intrinsics), false) &&
              zip.addFile(QStringLiteral("is_keyframe.npy"),
                          npyBoolArray(isKeyframe), false) &&
              zip.addFile(QStringLiteral("keyframes.npy"),
                          npyInt64({static_cast<qint64>(keyframes.size())},
                                   keyframes.data(), keyframes.size()),
                          false) &&
              zip.addFile(QStringLiteral("frames.npy"),
                          npyUnicodeStrings(labels), false) &&
              zip.addFile(QStringLiteral("timestamps.npy"),
                          npyFloat64({frames}, timestamps), false) &&
              zip.addFile(QStringLiteral("timestamp_source.npy"),
                          npyUnicodeScalar(timestampSource), false) &&
              zip.addFile(QStringLiteral("stop_step.npy"),
                          npyScalarInt64(result.loopStopStep), false) &&
              zip.addFile(QStringLiteral("trajectory_step.npy"),
                          npyScalarInt64(pass.step), false);
    if (ok) {
        for (const MultiViewReconLoopPass& p : result.loopPasses) {
            if (p.trajectoryPoses16.size() != frames * 16) continue;
            std::vector<double> poses(p.trajectoryPoses16.begin(),
                                      p.trajectoryPoses16.end());
            const QString name =
                    QStringLiteral("camera_to_world_K%1.npy").arg(p.step);
            if (!zip.addFile(name, npyFloat64({frames, 4, 4}, poses), false)) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        setError(error,
                 QStringLiteral("cannot write SLAM trajectory NPZ members"));
        return false;
    }
    return zip.finish(error);
}

}  // namespace

QString displayName(Format format) {
    switch (format) {
        case Format::Npz:
            return QStringLiteral("NumPy (.npz)");
        case Format::Glb:
            return QStringLiteral("3D scene (.glb)");
        case Format::Colmap:
            return QStringLiteral("COLMAP (.zip)");
        case Format::Tum:
            return QStringLiteral("TUM trajectory (.txt)");
        case Format::TrajectoryNpz:
            return QStringLiteral("SLAM trajectory (.npz)");
    }
    return QString();
}

QString suffix(Format format) {
    switch (format) {
        case Format::Npz:
            return QStringLiteral(".npz");
        case Format::Glb:
            return QStringLiteral(".glb");
        case Format::Colmap:
            return QStringLiteral(".zip");
        case Format::Tum:
            return QStringLiteral(".txt");
        case Format::TrajectoryNpz:
            return QStringLiteral(".npz");
    }
    return QString();
}

QString defaultFileName(Format format, int passStep, bool isStop, bool slam) {
    const QString pass = isStop ? QStringLiteral("K_stop")
                                : QStringLiteral("K%1").arg(passStep);
    switch (format) {
        case Format::Npz:
            return QStringLiteral("%1.npz").arg(pass);
        case Format::Glb:
            return QStringLiteral("scene_%1.glb").arg(pass);
        case Format::Colmap:
            return QStringLiteral("colmap_%1.zip").arg(pass);
        case Format::Tum:
            return QStringLiteral("trajectory_tum_%1.txt").arg(pass);
        case Format::TrajectoryNpz:
            return QStringLiteral("trajectory.npz");
    }
    Q_UNUSED(slam)
    return QString();
}

bool available(const MultiViewReconResult& result,
               const MultiViewReconLoopPass& pass,
               Format format,
               QString* reason) {
    if (result.viewCount <= 0 || result.denseHeight <= 0 ||
        result.denseWidth <= 0) {
        setError(reason, QStringLiteral("no decoded pass is selected"));
        return false;
    }
    if (format == Format::TrajectoryNpz) {
        if (!result.loopSlam || pass.trajectoryPoses16.empty()) {
            setError(reason,
                     QStringLiteral("SLAM trajectory requires keyframe-SLAM "
                                    "mode"));
            return false;
        }
    }
    return true;
}

bool exportPass(const MultiViewReconResult& result,
                const MultiViewReconLoopPass& pass,
                Format format,
                const QString& path,
                QString* error) {
    return exportPass(result, pass, format, path, ExportOptions(), error);
}

bool exportPass(const MultiViewReconResult& result,
                const MultiViewReconLoopPass& pass,
                Format format,
                const QString& path,
                const ExportOptions& options,
                QString* error) {
    switch (format) {
        case Format::Npz:
            return exportNpz(result, pass, path, error);
        case Format::Glb:
            return buildGlb(result, pass, options, path, error);
        case Format::Colmap:
            return buildColmapZip(result, pass, options, path, error);
        case Format::Tum: {
            const QString text = tumText(result, pass);
            QByteArray bytes = text.toUtf8();
            return writeFile(path, bytes, error);
        }
        case Format::TrajectoryNpz:
            return exportTrajectoryNpz(result, pass, path, error);
    }
    setError(error, QStringLiteral("unsupported export format"));
    return false;
}

bool exportRunFolder(const MultiViewReconResult& result,
                     const QString& outputDir,
                     const RunFolderOptions& options,
                     QString* error) {
    if (result.loopPasses.isEmpty()) {
        setError(error, QStringLiteral("no decoded LoopMap pass"));
        return false;
    }
    QString directoryError;
    if (!MultiViewReconLoopState::ensureWritableDirectory(outputDir,
                                                          &directoryError)) {
        setError(error, directoryError);
        return false;
    }
    MultiViewReconResult exportResult = result;
    const int views = exportResult.viewCount;
    const int height = exportResult.denseHeight;
    const int width = exportResult.denseWidth;
    if (views <= 0 || height <= 0 || width <= 0 ||
        exportResult.loopImages.size() != views) {
        setError(error,
                 QStringLiteral("processed images or dense grid are missing"));
        return false;
    }
    const int frames =
            exportResult.loopSlam && exportResult.loopSourceFrameCount > 0
                    ? exportResult.loopSourceFrameCount
                    : views;
    // Reconstruction results have no SLAM timeline: synthesize the matching
    // one-frame-per-view trajectory so trajectory.npz / TUM / GLB carry the
    // same artifact set as the headless SLAM run folder.
    if (!exportResult.loopSlam ||
        exportResult.loopKeyframePositions.isEmpty() ||
        exportResult.loopSourceFrameCount <= 0) {
        exportResult.loopSlam = true;
        exportResult.loopSourceFrameCount = frames;
        exportResult.loopKeyframePositions.clear();
        exportResult.loopKeyframePositions.reserve(frames);
        for (int v = 0; v < frames; ++v)
            exportResult.loopKeyframePositions.append(v);
        if (exportResult.loopTimestamps.size() != frames) {
            exportResult.loopTimestamps.clear();
            exportResult.loopTimestamps.reserve(frames);
            for (int v = 0; v < frames; ++v)
                exportResult.loopTimestamps.append(double(v));
        }
        if (exportResult.loopTimestampSource.isEmpty()) {
            exportResult.loopTimestampSource = QStringLiteral("frame_index");
        }
        if (exportResult.loopSequenceLabels.size() != frames) {
            exportResult.loopSequenceLabels.clear();
            exportResult.loopSequenceLabels.reserve(frames);
            for (int v = 0; v < frames; ++v) {
                exportResult.loopSequenceLabels.append(frameLabel(result, v));
            }
        }
    }
    for (MultiViewReconLoopPass& pass : exportResult.loopPasses) {
        if (pass.camPoses16.size() == views * 16 &&
            pass.intrinsics.size() == views * 4) {
            if (pass.trajectoryPoses16.size() != frames * 16) {
                pass.trajectoryPoses16 = pass.camPoses16;
            }
            if (pass.trajectoryIntrinsics.size() != frames * 4) {
                pass.trajectoryIntrinsics = pass.intrinsics;
            }
        }
    }
    const MultiViewReconLoopPass* stopPass = nullptr;
    for (const MultiViewReconLoopPass& pass : exportResult.loopPasses) {
        if (pass.step == exportResult.loopStopStep) {
            stopPass = &pass;
            break;
        }
    }
    if (stopPass == nullptr) {
        for (const MultiViewReconLoopPass& pass : exportResult.loopPasses) {
            if (pass.isStop) {
                stopPass = &pass;
                break;
            }
        }
    }
    if (stopPass == nullptr) {
        const auto it = std::max_element(exportResult.loopPasses.begin(),
                                         exportResult.loopPasses.end(),
                                         [](const MultiViewReconLoopPass& a,
                                            const MultiViewReconLoopPass& b) {
                                             return a.step < b.step;
                                         });
        stopPass = &*it;
    }
    const auto passivePass = [&](int step) -> const MultiViewReconLoopPass* {
        for (const MultiViewReconLoopPass& pass : exportResult.loopPasses) {
            if (pass.step == step) return &pass;
        }
        return nullptr;
    };
    const int stopStep =
            stopPass != nullptr ? stopPass->step : exportResult.loopStopStep;
    const QString directory = QDir(outputDir).absolutePath();
    const auto atomicExport =
            [&](Format format, const MultiViewReconLoopPass& pass,
                const QString& finalPath, const ExportOptions* options,
                QString* outError) -> bool {
        const QString tempPath = finalPath + QStringLiteral(".tmp");
        QFile::remove(tempPath);
        const bool ok = options != nullptr
                                ? exportPass(exportResult, pass, format,
                                             tempPath, *options, outError)
                                : exportPass(exportResult, pass, format,
                                             tempPath, outError);
        if (!ok) {
            QFile::remove(tempPath);
            return false;
        }
        if (!MultiViewReconLoopState::replaceFileAtomic(tempPath, finalPath,
                                                        outError)) {
            QFile::remove(tempPath);
            return false;
        }
        return true;
    };
    QString exportError;
    for (const MultiViewReconLoopPass& pass : exportResult.loopPasses) {
        const QString passName = pass.step == stopStep
                                         ? QStringLiteral("K_stop")
                                         : QStringLiteral("K%1").arg(pass.step);
        const QString path = QDir(directory).filePath(
                QStringLiteral("keyframes_%1.npz").arg(passName));
        if (!atomicExport(Format::Npz, pass, path, nullptr, &exportError)) {
            setError(error, QStringLiteral("cannot write %1: %2")
                                    .arg(path, exportError));
            return false;
        }
    }
    if (stopPass == nullptr) {
        setError(error, QStringLiteral("no primary LoopMap pass"));
        return false;
    }
    const QString trajectoryNpzPath =
            QDir(directory).filePath(QStringLiteral("trajectory.npz"));
    if (!atomicExport(Format::TrajectoryNpz, *stopPass, trajectoryNpzPath,
                      nullptr, &exportError)) {
        setError(error, QStringLiteral("cannot write %1: %2")
                                .arg(trajectoryNpzPath, exportError));
        return false;
    }
    const QString trajectoryTumPath =
            QDir(directory).filePath(QStringLiteral("trajectory_tum.txt"));
    if (!atomicExport(Format::Tum, *stopPass, trajectoryTumPath, nullptr,
                      &exportError)) {
        setError(error, QStringLiteral("cannot write %1: %2")
                                .arg(trajectoryTumPath, exportError));
        return false;
    }
    if (!options.noScene) {
        const MultiViewReconLoopPass* sceneSource = passivePass(stopStep);
        if (sceneSource == nullptr) sceneSource = stopPass;
        MultiViewReconLoopFilter::Filters sceneFilters;
        sceneFilters.maxPoints = options.maxPoints;
        MultiViewReconLoopFilter::Selection selection;
        QString filterError;
        if (!MultiViewReconLoopFilter::selectDisplayPoints(
                    exportResult, *sceneSource, sceneFilters, {}, &selection,
                    &filterError)) {
            setError(error,
                     QStringLiteral("cannot select run-folder points: %1")
                             .arg(filterError));
            return false;
        }
        const QString keyframesPlyPath =
                QDir(directory).filePath(QStringLiteral("keyframes.ply"));
        const QString plyTemp = keyframesPlyPath + QStringLiteral(".tmp");
        QFile::remove(plyTemp);
        MultiViewReconReconstruction::Cloud plyCloud;
        plyCloud.xyz.assign(selection.xyz.begin(), selection.xyz.end());
        plyCloud.rgb.assign(selection.rgb.begin(), selection.rgb.end());
        plyCloud.view.assign((size_t)selection.pointCount(), 0);
        const std::string plyTempPath =
                QFile::encodeName(plyTemp).toStdString();
        if (!MultiViewReconReconstruction::write_ply(
                    plyTempPath, plyCloud, nullptr,
                    options.hasPlyOffset ? options.plyOffset : nullptr)) {
            QFile::remove(plyTemp);
            setError(error,
                     QStringLiteral("cannot write %1").arg(keyframesPlyPath));
            return false;
        }
        if (!MultiViewReconLoopState::replaceFileAtomic(
                    plyTemp, keyframesPlyPath, &exportError)) {
            QFile::remove(plyTemp);
            setError(error, QStringLiteral("cannot write %1: %2")
                                    .arg(keyframesPlyPath, exportError));
            return false;
        }
        ExportOptions glbOptions;
        glbOptions.filters = sceneFilters;
        const QString sceneGlbPath =
                QDir(directory).filePath(QStringLiteral("scene.glb"));
        if (!atomicExport(Format::Glb, *sceneSource, sceneGlbPath, &glbOptions,
                          &exportError)) {
            setError(error, QStringLiteral("cannot write %1: %2")
                                    .arg(sceneGlbPath, exportError));
            return false;
        }
    }
    QJsonObject summary;
    summary.insert(QStringLiteral("source"), options.source.isEmpty()
                                                     ? result.sourceLabel
                                                     : options.source);
    summary.insert(QStringLiteral("timestamp_source"),
                   exportResult.loopTimestampSource);
    summary.insert(QStringLiteral("trajectory_step"), stopStep);
    summary.insert(QStringLiteral("num_frames"), static_cast<qint64>(frames));
    summary.insert(QStringLiteral("stream_hz"),
                   options.streamHz > 0.0 ? QJsonValue(options.streamHz)
                                          : QJsonValue(QJsonValue::Null));
    summary.insert(QStringLiteral("resolution_hw"), QJsonArray{height, width});
    summary.insert(QStringLiteral("patches_per_frame"),
                   options.patchesPerFrame);
    summary.insert(QStringLiteral("stride"), options.stride);
    summary.insert(QStringLiteral("num_keyframes"),
                   exportResult.loopKeyframePositions.size());
    const auto optionalNumber = [](double value) {
        return value > 0.0 ? QJsonValue(value) : QJsonValue(QJsonValue::Null);
    };
    summary.insert(
            QStringLiteral("keyframe_selection"),
            QJsonObject{
                    {QStringLiteral("token_budget"),
                     QJsonValue(static_cast<qint64>(options.tokenBudget))},
                    {QStringLiteral("max_keyframes"),
                     options.maxKeyframes > 0 ? QJsonValue(options.maxKeyframes)
                                              : QJsonValue(QJsonValue::Null)},
                    {QStringLiteral("keyframe_hz"),
                     optionalNumber(options.keyframeHz)},
                    {QStringLiteral("min_keyframe_hz"),
                     optionalNumber(options.minKeyframeHz)},
                    {QStringLiteral("stride"),
                     options.stride > 0 ? QJsonValue(options.stride)
                                        : QJsonValue(QJsonValue::Null)}});
    summary.insert(QStringLiteral("max_steps"),
                   options.maxSteps > 0 ? options.maxSteps
                                        : exportResult.loopMaxSteps);
    summary.insert(QStringLiteral("stopping_rule"),
                   QJsonObject{{QStringLiteral("criterion"),
                                QStringLiteral("latent_token_rmse")},
                               {QStringLiteral("cutoff"), options.cutoff},
                               {QStringLiteral("patience"), options.patience}});
    summary.insert(QStringLiteral("stop_step"), stopStep);
    summary.insert(QStringLiteral("stopped"), exportResult.loopStopped);
    summary.insert(QStringLiteral("executed_steps"),
                   exportResult.loopExecutedSteps);
    QJsonArray decodedJson;
    std::vector<int> decodedSteps;
    for (const MultiViewReconLoopPass& pass : exportResult.loopPasses) {
        decodedSteps.push_back(pass.step);
    }
    std::sort(decodedSteps.begin(), decodedSteps.end());
    decodedSteps.erase(std::unique(decodedSteps.begin(), decodedSteps.end()),
                       decodedSteps.end());
    for (int step : decodedSteps) decodedJson.append(step);
    summary.insert(QStringLiteral("decoded_steps"), decodedJson);
    QJsonArray signalsJson;
    for (float value : exportResult.loopSignals) {
        if (std::isfinite(value))
            signalsJson.append(double(value));
        else
            signalsJson.append(QJsonValue(QJsonValue::Null));
    }
    summary.insert(QStringLiteral("signals"), signalsJson);
    summary.insert(QStringLiteral("accelerate"),
                   options.accelerate.isEmpty()
                           ? exportResult.loopAccelerateResolved
                           : options.accelerate);
    summary.insert(QStringLiteral("memory_efficient"), options.memoryEfficient);
    summary.insert(QStringLiteral("num_gpus"), options.numGpus);
    summary.insert(QStringLiteral("load_seconds"), options.loadSeconds);
    summary.insert(QStringLiteral("loop_seconds"), options.loopSeconds);
    const QString summaryPath =
            QDir(directory).filePath(QStringLiteral("summary.json"));
    if (!MultiViewReconLoopState::writeBytesAtomic(
                summaryPath,
                QJsonDocument(summary).toJson(QJsonDocument::Indented),
                &exportError)) {
        setError(error, QStringLiteral("cannot write %1: %2")
                                .arg(summaryPath, exportError));
        return false;
    }
    return true;
}

}  // namespace MultiViewReconLoopExport
