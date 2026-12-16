// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MultiViewReconSceneExport.h"

#include <QBuffer>
#include <QCryptographicHash>
#include <QDir>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <QTemporaryDir>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "aicore/assets_capi.h"

namespace MultiViewReconSceneExport {
namespace {

void put32(QByteArray* b, quint32 v) {
    char p[4];
    std::memcpy(p, &v, 4);  // little-endian hosts (the bundle format)
    b->append(p, 4);
}

void put16(QByteArray* b, quint16 v) {
    char p[2];
    std::memcpy(p, &v, 2);
    b->append(p, 2);
}

QJsonObject arrayDescription(const char* dtype,
                             std::initializer_list<qint64> shape,
                             quint32 offset,
                             quint32 bytes) {
    QJsonObject a;
    a.insert(QStringLiteral("dtype"), QString::fromLatin1(dtype));
    QJsonArray s;
    for (qint64 d : shape) s.append(double(d));
    a.insert(QStringLiteral("shape"), s);
    a.insert(QStringLiteral("offset"), double(offset));
    a.insert(QStringLiteral("bytes"), double(bytes));
    return a;
}

// geometry_confidence / depth_normal_edge constants (pi4/geometry.py).
QJsonObject depthNormalEdge() {
    QJsonObject e;
    e.insert(QStringLiteral("relative_depth_threshold"), 0.03);
    e.insert(QStringLiteral("normal_threshold_degrees"), 5);
    e.insert(QStringLiteral("kernel_size"), 3);
    e.insert(QStringLiteral("confidence_value"), 0);
    return e;
}

// The preview record carries the same constants without confidence_value.
QJsonObject depthNormalEdgeConstants() {
    QJsonObject e = depthNormalEdge();
    e.remove(QStringLiteral("confidence_value"));
    return e;
}

template <typename T>
quint32 appendAligned(QByteArray* out, const T* data, size_t count) {
    while (out->size() % 4) out->append('\0');
    const auto offset = static_cast<quint32>(out->size());
    out->append(reinterpret_cast<const char*>(data), int(count * sizeof(T)));
    return offset;
}

QByteArray deflateRaw(const QByteArray& data,
                      quint32* crc,
                      quint32* compressed) {
    *crc = crc32(0, reinterpret_cast<const Bytef*>(data.constData()),
                 (uInt)data.size());
    QByteArray out;
    out.reserve(data.size() / 2);
    z_stream zs{};
    // Raw deflate (windowBits -15): the ZIP container supplies the header.
    if (deflateInit2(&zs, 6, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        return QByteArray();
    }
    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(data.constData()));
    zs.avail_in = (uInt)data.size();
    std::vector<char> buf(1 << 16);
    int rc = Z_OK;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(buf.data());
        zs.avail_out = (uInt)buf.size();
        rc = deflate(&zs, Z_FINISH);
        if (rc != Z_OK && rc != Z_STREAM_END && rc != Z_BUF_ERROR) {
            deflateEnd(&zs);
            return QByteArray();
        }
        out.append(buf.data(), int(buf.size() - zs.avail_out));
    } while (rc != Z_STREAM_END);
    deflateEnd(&zs);
    *compressed = (quint32)out.size();
    return out;
}

bool writeAll(QFile& file, const QByteArray& data, QString* error) {
    if (file.write(data) == data.size()) return true;
    if (error) *error = file.errorString();
    return false;
}

/** Serializes tracks.bin (official _write_bundle: every array 4-byte
 *  aligned) and returns its `arrays` description. */
QJsonObject tracksArrays(const MultiViewReconScene::Scene& scene,
                         QByteArray* bin) {
    using namespace MultiViewReconScene;
    const TrackArrays& t = scene.tracks;
    const int T = t.frameCount;
    const quint32 Q = (quint32)t.queryCount, TT = (quint32)T;
    QJsonObject arrays;
    quint32 offset = appendAligned(bin, t.queryUv.constData(), size_t(Q) * 2);
    arrays.insert(QStringLiteral("query_uv"),
                  arrayDescription("<f4", {Q, 2}, offset, Q * 8));
    offset = appendAligned(bin, t.queryRgb.constData(), size_t(Q) * 3);
    arrays.insert(QStringLiteral("query_rgb"),
                  arrayDescription("|u1", {Q, 3}, offset, Q * 3));
    offset = appendAligned(bin, t.worldXyz.constData(), size_t(TT) * Q * 3);
    arrays.insert(QStringLiteral("world_xyz"),
                  arrayDescription("<f4", {T, Q, 3}, offset, TT * Q * 12));
    offset = appendAligned(bin, t.pixelXy.constData(), size_t(TT) * Q * 2);
    arrays.insert(QStringLiteral("pixel_xy"),
                  arrayDescription("<f4", {T, Q, 2}, offset, TT * Q * 8));
    offset = appendAligned(bin, t.visibility.constData(), size_t(TT) * Q);
    arrays.insert(QStringLiteral("visibility"),
                  arrayDescription("<f4", {T, Q}, offset, TT * Q * 4));
    offset = appendAligned(bin, t.confidence.constData(), size_t(TT) * Q);
    arrays.insert(QStringLiteral("confidence"),
                  arrayDescription("<f4", {T, Q}, offset, TT * Q * 4));
    offset = appendAligned(bin, t.valid.constData(), size_t(TT) * Q);
    arrays.insert(QStringLiteral("valid"),
                  arrayDescription("|u1", {T, Q}, offset, TT * Q));
    return arrays;
}

bool integer(const QJsonValue& value, qint64 maximum, qint64* result) {
    const double n = value.toDouble(-1);
    if (!std::isfinite(n) || n < 0 || n > maximum || n != std::floor(n))
        return false;
    *result = qint64(n);
    return true;
}

template <typename T>
bool readArray(const QJsonObject& arrays,
               const char* name,
               std::initializer_list<qint64> shape,
               const QByteArray& bin,
               QVector<T>* out) {
    const QJsonObject desc = arrays.value(QLatin1String(name)).toObject();
    const QString dtype =
            sizeof(T) == 4 ? QStringLiteral("<f4") : QStringLiteral("|u1");
    if (desc.value(QStringLiteral("dtype")).toString() != dtype) return false;
    const QJsonArray dimensions = desc.value(QStringLiteral("shape")).toArray();
    if (dimensions.size() != int(shape.size())) return false;
    qint64 count = 1;
    int i = 0;
    for (qint64 dimension : shape) {
        if (dimensions[i++].toDouble(-1) != double(dimension)) return false;
        if (count && dimension > bin.size() / qint64(sizeof(T)) / count)
            return false;
        count *= dimension;
    }
    qint64 offset = 0, bytes = 0;
    if (!integer(desc.value(QStringLiteral("offset")), bin.size(), &offset) ||
        offset % 4 != 0 ||
        !integer(desc.value(QStringLiteral("bytes")), bin.size(), &bytes) ||
        bytes != count * qint64(sizeof(T)) || offset + bytes > bin.size())
        return false;
    out->resize(int(count));
    if (bytes)
        std::memcpy(out->data(), bin.constData() + offset, size_t(bytes));
    return true;
}

}  // namespace

QByteArray plyHeader(qint64 count) {
    return QByteArray("ply\nformat binary_little_endian 1.0\nelement vertex ") +
           QByteArray::number(count) +
           "\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n";
}

bool writePly(const QVector<float>& xyz,
              const QVector<quint8>& rgb,
              const QString& path,
              QString* error) {
    const qint64 n = xyz.size() / 3;
    if (xyz.size() % 3 != 0 || rgb.size() != n * 3) {
        if (error) *error = QStringLiteral("xyz/rgb sizes differ");
        return false;
    }
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        if (error) *error = file.errorString();
        return false;
    }
    if (!writeAll(file, plyHeader(n), error)) return false;
    // Interleaved 15-byte records: 64 KiB blocks keep the peak memory flat.
    QByteArray block;
    block.reserve(15 * 65536);
    for (qint64 i = 0; i < n; ++i) {
        block.append(reinterpret_cast<const char*>(xyz.constData() + 3 * i),
                     12);
        block.append(reinterpret_cast<const char*>(rgb.constData() + 3 * i), 3);
        if (block.size() >= 15 * 65536 || i + 1 == n) {
            if (!writeAll(file, block, error)) return false;
            block.clear();
        }
    }
    file.close();
    return true;
}

bool writePreviewPly(const MultiViewReconScene::Scene& scene,
                     const QString& path,
                     QString* error) {
    return writePly(scene.previewXyz, scene.previewRgb, path, error);
}

QByteArray sceneJsonDocument(const MultiViewReconScene::Scene& scene,
                             const QJsonObject& viewer) {
    using namespace MultiViewReconScene;
    const int T = scene.frameCount;
    const TrackArrays& t = scene.tracks;
    QJsonObject root;
    root.insert(QStringLiteral("format"), QStringLiteral("pi4_scene_v1"));
    root.insert(QStringLiteral("coordinates"), QStringLiteral("metric_world"));
    root.insert(QStringLiteral("camera_convention"),
                QStringLiteral("camera_to_world"));
    QJsonArray imageSize;
    imageSize.append(scene.width);
    imageSize.append(scene.height);
    root.insert(QStringLiteral("image_size"), imageSize);
    root.insert(QStringLiteral("metric_scale"), double(scene.metricScale));
    QJsonObject source;
    source.insert(QStringLiteral("source"), scene.sourceLabel);
    if (scene.sourceFps > 0.0) {
        source.insert(QStringLiteral("source_fps"), scene.sourceFps);
        QJsonArray ts;
        for (double v : scene.timestamps) ts.append(v);
        source.insert(QStringLiteral("source_timestamps_s"), ts);
    } else {
        QJsonArray files;
        for (const QString& f : scene.sourceFiles) files.append(f);
        source.insert(QStringLiteral("source_files"), files);
    }
    QJsonArray indices;
    for (int v : scene.sourceFrameIndices) indices.append(v);
    source.insert(QStringLiteral("source_frame_indices"), indices);
    QJsonArray fed;
    fed.append(scene.images.isEmpty() ? scene.width
                                      : scene.images.first().width());
    fed.append(scene.images.isEmpty() ? scene.height
                                      : scene.images.first().height());
    source.insert(QStringLiteral("image_size"), fed);
    source.insert(
            QStringLiteral("resize"),
            QStringLiteral(
                    "shared first-image aspect ratio; patch-aligned resize"));
    root.insert(QStringLiteral("source"), source);

    // tracks.bin description (the bytes are serialized by tracksArrays()).
    QJsonObject tracks;
    if (scene.hasTracks) {
        QByteArray bin;
        QJsonObject arrays = tracksArrays(scene, &bin);
        tracks.insert(QStringLiteral("file"), QStringLiteral("tracks.bin"));
        tracks.insert(QStringLiteral("bytes"), double(bin.size()));
        tracks.insert(QStringLiteral("arrays"), arrays);
        tracks.insert(QStringLiteral("query_frame"), t.queryFrame);
        tracks.insert(QStringLiteral("query_count"), t.queryCount);
        tracks.insert(QStringLiteral("visibility_threshold"),
                      double(kTrackVisibilityThreshold));
        if (t.motionMaskFilter) {
            QJsonObject f;
            f.insert(QStringLiteral("threshold"), double(kMotionMaskThreshold));
            f.insert(QStringLiteral("erosion_kernel_size"),
                     2 * kTrajectoryMaskErosionPixels + 1);
            f.insert(QStringLiteral("query_and_target"), true);
            f.insert(QStringLiteral("pixel_sampling"),
                     QStringLiteral("nearest"));
            tracks.insert(QStringLiteral("motion_mask_filter"), f);
        } else {
            tracks.insert(QStringLiteral("motion_mask_filter"),
                          QJsonValue::Null);
        }
    }
    root.insert(QStringLiteral("tracks"),
                scene.hasTracks ? QJsonValue(tracks) : QJsonValue::Null);

    QJsonObject preview;
    preview.insert(QStringLiteral("file"), QStringLiteral("pc_preview.ply"));
    preview.insert(QStringLiteral("points"),
                   double(scene.previewXyz.size() / 3));
    preview.insert(QStringLiteral("bytes"),
                   double(plyHeader(scene.previewXyz.size() / 3).size() +
                          scene.previewXyz.size() / 3 * 15));
    preview.insert(QStringLiteral("confidence_threshold"),
                   double(kPointConfidenceThreshold));
    preview.insert(
            QStringLiteral("sampling"),
            QStringLiteral("random_without_replacement_after_filtering"));
    preview.insert(QStringLiteral("sampling_seed"), double(kPointSamplingSeed));
    preview.insert(QStringLiteral("max_bytes"), double(kPreviewMaxBytes));
    preview.insert(QStringLiteral("depth_normal_edge"),
                   depthNormalEdgeConstants());
    QJsonArray finite, eligible;
    for (int v : scene.previewFinite) finite.append(v);
    for (int v : scene.previewEligible) eligible.append(v);
    preview.insert(QStringLiteral("finite_points_per_frame"), finite);
    preview.insert(QStringLiteral("eligible_points_per_frame"), eligible);
    root.insert(QStringLiteral("preview"), preview);

    QJsonArray frames;
    for (int g = 0; g < T; ++g) {
        const Frame& f = scene.frames[g];
        QJsonObject fr;
        QJsonArray c2w;
        for (int r = 0; r < 4; ++r) {
            QJsonArray row;
            for (int c = 0; c < 4; ++c)
                row.append(double(f.cameraToWorld[r * 4 + c]));
            c2w.append(row);
        }
        fr.insert(QStringLiteral("camera_to_world"), c2w);
        fr.insert(QStringLiteral("chunk"), f.chunk);
        fr.insert(QStringLiteral("start"), f.start);
        fr.insert(QStringLiteral("count"), f.xyz.size() / 3);
        fr.insert(QStringLiteral("finite_points"), f.finitePoints);
        fr.insert(QStringLiteral("image"), f.image);
        frames.append(fr);
    }
    root.insert(QStringLiteral("frames"), frames);
    if (!viewer.isEmpty()) root.insert(QStringLiteral("viewer"), viewer);
    return QJsonDocument(root).toJson(QJsonDocument::Indented);
}

QByteArray sceneJson(const MultiViewReconScene::Scene& scene) {
    return sceneJsonDocument(scene, QJsonObject());
}

ZipWriter::ZipWriter(QString path) {
    m_file = new QFile(path);
    if (!m_file->open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        m_error = m_file->errorString();
        delete m_file;
        m_file = nullptr;
    }
}

ZipWriter::~ZipWriter() { delete m_file; }

bool ZipWriter::isOpen() const { return m_file != nullptr; }

bool ZipWriter::addFile(const QString& name,
                        const QByteArray& data,
                        bool deflate) {
    if (m_file == nullptr) return false;
    const QByteArray encoded = name.toUtf8();
    Entry e;
    e.name = name;
    e.offset = (quint32)m_file->pos();
    e.size = (quint32)data.size();
    e.method = 0;
    QByteArray payload = data;
    if (deflate) {
        quint32 crc = 0, compressed = 0;
        QByteArray deflated = deflateRaw(data, &crc, &compressed);
        if (!deflated.isNull() && compressed < (quint32)data.size()) {
            payload = deflated;
            e.crc = crc;
            e.compressed = compressed;
            e.method = 8;
        }
    }
    if (e.method == 0) {
        e.crc = crc32(0, reinterpret_cast<const Bytef*>(data.constData()),
                      (uInt)data.size());
        e.compressed = e.size;
    }
    QByteArray header;
    put32(&header, 0x04034b50u);
    put16(&header, 20);      // version needed
    put16(&header, 0x0800);  // UTF-8 names
    put16(&header, e.method);
    put16(&header, 0);     // dos time
    put16(&header, 0x21);  // dos date 1980-01-01 (reproducible bundles)
    put32(&header, e.crc);
    put32(&header, e.compressed);
    put32(&header, e.size);
    put16(&header, (quint16)encoded.size());
    put16(&header, 0);
    header.append(encoded);
    if (!writeAll(*m_file, header, &m_error) ||
        !writeAll(*m_file, payload, &m_error)) {
        return false;
    }
    m_entries.append(e);
    return true;
}

bool ZipWriter::finish(QString* error) {
    if (m_file == nullptr) {
        if (error) *error = m_error;
        return false;
    }
    if (m_finished) return true;
    const quint32 centralOffset = (quint32)m_file->pos();
    for (const Entry& e : m_entries) {
        const QByteArray encoded = e.name.toUtf8();
        QByteArray c;
        put32(&c, 0x02014b50u);
        put16(&c, 20);
        put16(&c, 20);
        put16(&c, 0x0800);
        put16(&c, e.method);
        put16(&c, 0);
        put16(&c, 0x21);
        put32(&c, e.crc);
        put32(&c, e.compressed);
        put32(&c, e.size);
        put16(&c, (quint16)encoded.size());
        put16(&c, 0);
        put16(&c, 0);
        put16(&c, 0);
        put16(&c, 0);
        put32(&c, 0);
        put32(&c, e.offset);
        c.append(encoded);
        if (!writeAll(*m_file, c, &m_error)) {
            if (error) *error = m_error;
            return false;
        }
    }
    const quint32 centralSize = (quint32)m_file->pos() - centralOffset;
    QByteArray eocd;
    put32(&eocd, 0x06054b50u);
    put16(&eocd, 0);
    put16(&eocd, 0);
    put16(&eocd, (quint16)m_entries.size());
    put16(&eocd, (quint16)m_entries.size());
    put32(&eocd, centralSize);
    put32(&eocd, centralOffset);
    put16(&eocd, 0);
    if (!writeAll(*m_file, eocd, &m_error)) {
        if (error) *error = m_error;
        return false;
    }
    m_file->close();
    m_finished = true;
    return true;
}

bool writeSceneZip(const MultiViewReconScene::Scene& scene,
                   const QString& path,
                   QString* error) {
    using namespace MultiViewReconScene;
    const int T = scene.frameCount;
    if (!scene.hasCameras) {
        if (error)
            *error = QStringLiteral("the model published no camera poses");
        return false;
    }
    for (int g = 0; g < T; ++g) {
        for (int k = 0; k < 16; ++k) {
            if (!std::isfinite(scene.frames[g].cameraToWorld[k])) {
                if (error)
                    *error =
                            QStringLiteral("non-finite camera pose in frame %1")
                                    .arg(g);
                return false;
            }
        }
    }
    ZipWriter zip(path);
    if (!zip.isOpen()) {
        if (error) *error = QStringLiteral("cannot create %1").arg(path);
        return false;
    }
    auto fail = [&](const QString& msg) {
        if (error) *error = msg;
        QFile::remove(path);
        return false;
    };
    // Member order follows save_results(viewer=True): preview, tracks, viewer
    // (point chunks + JPEG frames), then scene.json.
    {
        QByteArray ply = plyHeader(scene.previewXyz.size() / 3);
        const qint64 n = scene.previewXyz.size() / 3;
        ply.reserve(int(ply.size() + n * 15));
        for (qint64 i = 0; i < n; ++i) {
            ply.append(reinterpret_cast<const char*>(
                               scene.previewXyz.constData() + 3 * i),
                       12);
            ply.append(reinterpret_cast<const char*>(
                               scene.previewRgb.constData() + 3 * i),
                       3);
        }
        if (!zip.addFile(QStringLiteral("pc_preview.ply"), ply))
            return fail(QStringLiteral("ZIP write failed: pc_preview.ply"));
    }
    if (scene.hasTracks) {
        QByteArray bin;
        tracksArrays(scene, &bin);
        if (!zip.addFile(QStringLiteral("tracks.bin"), bin))
            return fail(QStringLiteral("ZIP write failed: tracks.bin"));
    }
    // Viewer chunks (8 frames per points/NNNNNN.bin) + JPEG frames.
    QJsonArray chunks;
    qint64 totalBytes = 0;
    for (int c = 0; c < scene.chunkCount; ++c) {
        const int end = std::min(T, (c + 1) * kViewerChunkFrames);
        QByteArray bin;
        QByteArray position, color, motion, confidence;
        for (int g = c * kViewerChunkFrames; g < end; ++g) {
            const Frame& f = scene.frames[g];
            position.append(reinterpret_cast<const char*>(f.xyz.constData()),
                            int(f.xyz.size() * 4));
            color.append(reinterpret_cast<const char*>(f.rgb.constData()),
                         int(f.rgb.size()));
            motion.append(reinterpret_cast<const char*>(f.motion.constData()),
                          int(f.motion.size()));
            confidence.append(reinterpret_cast<const char*>(f.conf.constData()),
                              int(f.conf.size() * 4));
        }
        QJsonObject arrays;
        quint32 offset = appendAligned(&bin, position.constData(),
                                       (size_t)position.size());
        arrays.insert(QStringLiteral("position"),
                      arrayDescription("<f4", {position.size() / 12, 3}, offset,
                                       (quint32)position.size()));
        offset = appendAligned(&bin, color.constData(), (size_t)color.size());
        arrays.insert(QStringLiteral("color"),
                      arrayDescription("|u1", {color.size() / 3, 3}, offset,
                                       (quint32)color.size()));
        offset = appendAligned(&bin, motion.constData(), (size_t)motion.size());
        arrays.insert(QStringLiteral("motion"),
                      arrayDescription("|u1", {motion.size()}, offset,
                                       (quint32)motion.size()));
        offset = appendAligned(&bin, confidence.constData(),
                               (size_t)confidence.size());
        arrays.insert(QStringLiteral("confidence"),
                      arrayDescription("<f4", {confidence.size() / 4}, offset,
                                       (quint32)confidence.size()));
        const QString name =
                QStringLiteral("points/%1.bin")
                        .arg(c * kViewerChunkFrames, 6, 10, QLatin1Char('0'));
        if (!zip.addFile(name, bin))
            return fail(QStringLiteral("ZIP write failed: %1").arg(name));
        QJsonObject chunk;
        chunk.insert(QStringLiteral("file"), name);
        chunk.insert(QStringLiteral("bytes"), double(bin.size()));
        chunk.insert(QStringLiteral("arrays"), arrays);
        chunks.append(chunk);
        totalBytes += bin.size();
    }
    if (totalBytes > kViewerMaxBytes) {
        return fail(QStringLiteral("Viewer point-chunk budget exceeded"));
    }
    for (int g = 0; g < T; ++g) {
        QByteArray jpg;
        QBuffer buffer(&jpg);
        QImage rgb = scene.images[g].convertToFormat(QImage::Format_RGB888);
        if (!buffer.open(QIODevice::WriteOnly) ||
            !rgb.save(&buffer, "JPEG", 85)) {
            return fail(QStringLiteral(
                    "JPEG encoding failed (Qt image formats plugin)"));
        }
        if (!zip.addFile(scene.frames[g].image, jpg, false))
            return fail(QStringLiteral("ZIP write failed: %1")
                                .arg(scene.frames[g].image));
    }
    QJsonObject viewer;
    viewer.insert(QStringLiteral("chunks"), chunks);
    viewer.insert(QStringLiteral("max_points_per_frame"), scene.pointLimit);
    viewer.insert(QStringLiteral("max_bytes"), double(kViewerMaxBytes));
    viewer.insert(QStringLiteral("bytes"), double(totalBytes));
    viewer.insert(QStringLiteral("bytes_per_point"), kBytesPerPoint);
    qint64 points = 0;
    for (const Frame& f : scene.frames) points += f.xyz.size() / 3;
    viewer.insert(QStringLiteral("points"), double(points));
    viewer.insert(QStringLiteral("sampling"),
                  QStringLiteral("random_without_replacement"));
    viewer.insert(QStringLiteral("sampling_seed"), double(kPointSamplingSeed));
    viewer.insert(QStringLiteral("chunk_frames"), kViewerChunkFrames);
    viewer.insert(QStringLiteral("pointcloud_mode"),
                  QStringLiteral("confidence_filterable_preview"));
    QJsonObject confidence;
    confidence.insert(QStringLiteral("source"),
                      QStringLiteral("geometry_confidence"));
    confidence.insert(QStringLiteral("default_threshold"),
                      double(kPointConfidenceThreshold));
    confidence.insert(QStringLiteral("depth_normal_edge"), depthNormalEdge());
    viewer.insert(QStringLiteral("confidence"), confidence);
    viewer.insert(QStringLiteral("has_motion_mask"), scene.hasMotionMask);
    viewer.insert(QStringLiteral("motion_mask_threshold"),
                  scene.hasMotionMask ? QJsonValue(double(kMotionMaskThreshold))
                                      : QJsonValue::Null);
    viewer.insert(QStringLiteral("motion_mask_dilation_pixels"),
                  scene.hasMotionMask
                          ? QJsonValue(kBackgroundMaskDilationPixels)
                          : QJsonValue::Null);
    viewer.insert(
            QStringLiteral("motion_mask_encoding"),
            scene.hasMotionMask
                    ? QJsonValue(QStringLiteral("native_bit_0_dilated_bit_1"))
                    : QJsonValue::Null);
    QByteArray json = sceneJsonDocument(scene, viewer);
    json.append('\n');  // json.dumps(...) + "\n"
    if (!zip.addFile(QStringLiteral("scene.json"), json))
        return fail(QStringLiteral("ZIP write failed: scene.json"));
    if (!zip.finish(error)) {
        QFile::remove(path);
        return false;
    }
    return true;
}

bool readSceneZip(const QString& path,
                  MultiViewReconScene::Scene* scene,
                  QString* error) {
    using namespace MultiViewReconScene;
    const auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };
    if (!scene) return fail(QStringLiteral("missing scene destination"));
    QFile archive(path);
    QCryptographicHash digest(QCryptographicHash::Sha256);
    if (!archive.open(QIODevice::ReadOnly) || !digest.addData(&archive))
        return fail(QStringLiteral("cannot read scene archive"));
    archive.close();
    QTemporaryDir temporary;
    if (!temporary.isValid()) return fail(QStringLiteral("cannot stage scene"));
    const QString directory = temporary.filePath(QStringLiteral("scene"));
    aicore_asset_extract_options options = AICORE_ASSET_EXTRACT_OPTIONS_INIT;
    options.maximum_uncompressed_bytes = 2ull * 1024 * 1024 * 1024;
    options.maximum_entries = 20000;
    char message[1024] = {};
    const QByteArray source = path.toUtf8();
    const QByteArray destination = directory.toUtf8();
    if (aicore_asset_extract_archive(
                source.constData(), digest.result().toHex().constData(),
                destination.constData(), &options, nullptr, nullptr, nullptr,
                message, sizeof(message)) != AICORE_ASSET_OK)
        return fail(QString::fromUtf8(message));
    const auto memberPath = [&directory](const QJsonValue& value) {
        const QString name = value.toString();
        if (name.isEmpty() || QDir::isAbsolutePath(name) ||
            name.contains(QLatin1Char('\\')) || QDir::cleanPath(name) != name ||
            name == QStringLiteral("..") ||
            name.startsWith(QStringLiteral("../")))
            return QString();
        const QFileInfo file(QDir(directory).filePath(name));
        return file.isFile() && !file.isSymLink() &&
                               file.canonicalFilePath().startsWith(directory +
                                                                   '/')
                       ? file.absoluteFilePath()
                       : QString();
    };
    const auto readMember = [&memberPath](const QJsonValue& name, qint64 limit,
                                          QByteArray* data) {
        QFile file(memberPath(name));
        if (!file.open(QIODevice::ReadOnly) || file.size() > limit)
            return false;
        *data = file.readAll();
        return data->size() == file.size();
    };
    QByteArray json;
    if (!readMember(QStringLiteral("scene.json"), 16 * 1024 * 1024, &json))
        return fail(QStringLiteral("cannot read scene.json"));
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(json, &parseError);
    const QJsonObject root = document.object();
    if (parseError.error != QJsonParseError::NoError ||
        root.value(QStringLiteral("format")).toString() != "pi4_scene_v1" ||
        root.value(QStringLiteral("coordinates")).toString() !=
                "metric_world" ||
        root.value(QStringLiteral("camera_convention")).toString() !=
                "camera_to_world")
        return fail(QStringLiteral("unsupported scene document"));
    Scene loaded;
    const QJsonArray size = root.value(QStringLiteral("image_size")).toArray();
    qint64 width = 0, height = 0;
    if (size.size() != 2 || !integer(size[0], 65536, &width) || !width ||
        !integer(size[1], 65536, &height) || !height ||
        width * height > INT_MAX)
        return fail(QStringLiteral("invalid dense grid size"));
    loaded.width = int(width);
    loaded.height = int(height);
    const double scale =
            root.value(QStringLiteral("metric_scale")).toDouble(-1);
    if (!std::isfinite(scale) || scale <= 0 ||
        scale > std::numeric_limits<float>::max())
        return fail(QStringLiteral("invalid metric scale"));
    loaded.metricScale = float(scale);
    const QJsonArray frames = root.value(QStringLiteral("frames")).toArray();
    if (frames.isEmpty() || frames.size() > 10000)
        return fail(QStringLiteral("invalid scene frame count"));
    loaded.frameCount = int(frames.size());
    const QJsonObject sourceInfo =
            root.value(QStringLiteral("source")).toObject();
    loaded.sourceLabel = sourceInfo.value(QStringLiteral("source")).toString();
    loaded.sourceFps =
            sourceInfo.value(QStringLiteral("source_fps")).toDouble();
    if (!std::isfinite(loaded.sourceFps) || loaded.sourceFps < 0)
        return fail(QStringLiteral("invalid source frame rate"));
    const QJsonArray sourceSize =
            sourceInfo.value(QStringLiteral("image_size")).toArray();
    if (sourceSize.size() != 2 || !integer(sourceSize[0], 65536, &width) ||
        !width || !integer(sourceSize[1], 65536, &height) || !height ||
        width * height > 64000000)
        return fail(QStringLiteral("invalid source image size"));
    loaded.sourceImageSize = QSize(int(width), int(height));
    const QJsonArray indices =
            sourceInfo.value(QStringLiteral("source_frame_indices")).toArray();
    const QJsonArray timestamps =
            sourceInfo.value(QStringLiteral("source_timestamps_s")).toArray();
    const QJsonArray files =
            sourceInfo.value(QStringLiteral("source_files")).toArray();
    if (indices.size() != loaded.frameCount ||
        (loaded.sourceFps > 0 && timestamps.size() != loaded.frameCount) ||
        (!files.isEmpty() && files.size() != loaded.frameCount))
        return fail(QStringLiteral("source metadata does not match frames"));
    for (int g = 0; g < loaded.frameCount; ++g) {
        qint64 index = 0;
        if (!integer(indices[g], INT_MAX, &index))
            return fail(QStringLiteral("invalid source frame index"));
        loaded.sourceFrameIndices.append(int(index));
        if (loaded.sourceFps > 0) {
            const double time = timestamps[g].toDouble(-1);
            if (!std::isfinite(time) || time < 0 ||
                (g > 0 && time < loaded.timestamps.last()))
                return fail(QStringLiteral("invalid source timestamp"));
            loaded.timestamps.append(time);
        } else if (!files.isEmpty()) {
            if (!files[g].isString())
                return fail(QStringLiteral("invalid source file"));
            loaded.sourceFiles.append(files[g].toString());
        }
    }
    const QJsonObject viewer = root.value(QStringLiteral("viewer")).toObject();
    const QJsonArray chunks = viewer.value(QStringLiteral("chunks")).toArray();
    loaded.chunkCount =
            (loaded.frameCount + kViewerChunkFrames - 1) / kViewerChunkFrames;
    qint64 pointLimit = 0;
    if (chunks.size() != loaded.chunkCount ||
        !integer(viewer.value(QStringLiteral("max_points_per_frame")),
                 kViewerMaxBytes / kBytesPerPoint, &pointLimit))
        return fail(QStringLiteral("invalid viewer chunks"));
    loaded.pointLimit = int(pointLimit);
    loaded.hasMotionMask =
            viewer.value(QStringLiteral("has_motion_mask")).toBool();
    qint64 totalBytes = 0;
    for (int c = 0; c < loaded.chunkCount; ++c) {
        const int end =
                std::min(loaded.frameCount, (c + 1) * kViewerChunkFrames);
        qint64 points = 0;
        for (int g = c * kViewerChunkFrames; g < end; ++g) {
            const QJsonObject frame = frames[g].toObject();
            qint64 count = 0;
            if (frame.value(QStringLiteral("chunk")).toDouble(-1) != c ||
                frame.value(QStringLiteral("start")).toDouble(-1) != points ||
                !integer(frame.value(QStringLiteral("count")), pointLimit,
                         &count))
                return fail(QStringLiteral("invalid frame point range"));
            points += count;
        }
        const QJsonObject chunk = chunks[c].toObject();
        QByteArray bin;
        if (!readMember(chunk.value(QStringLiteral("file")),
                        kViewerMaxBytes - totalBytes, &bin) ||
            chunk.value(QStringLiteral("bytes")).toDouble(-1) != bin.size())
            return fail(QStringLiteral("invalid viewer chunk data"));
        totalBytes += bin.size();
        QVector<float> xyz, confidence;
        QVector<quint8> rgb, motion;
        const QJsonObject arrays =
                chunk.value(QStringLiteral("arrays")).toObject();
        if (!readArray(arrays, "position", {points, 3}, bin, &xyz) ||
            !readArray(arrays, "color", {points, 3}, bin, &rgb) ||
            !readArray(arrays, "confidence", {points}, bin, &confidence) ||
            !readArray(arrays, "motion", {points}, bin, &motion))
            return fail(QStringLiteral("invalid viewer array descriptor"));
        const auto finiteFloat = [](float value) {
            return std::isfinite(value);
        };
        if (!std::all_of(xyz.cbegin(), xyz.cend(), finiteFloat) ||
            !std::all_of(confidence.cbegin(), confidence.cend(), finiteFloat))
            return fail(QStringLiteral("non-finite viewer point data"));
        for (int g = c * kViewerChunkFrames; g < end; ++g) {
            const QJsonObject description = frames[g].toObject();
            Frame frame;
            frame.chunk = c;
            frame.start = description.value(QStringLiteral("start")).toInt();
            const int count =
                    description.value(QStringLiteral("count")).toInt();
            qint64 finite = 0;
            if (!integer(description.value(QStringLiteral("finite_points")),
                         qint64(loaded.width) * loaded.height, &finite) ||
                finite < count)
                return fail(QStringLiteral("invalid finite point count"));
            frame.finitePoints = int(finite);
            frame.xyz = xyz.mid(frame.start * 3, count * 3);
            frame.rgb = rgb.mid(frame.start * 3, count * 3);
            frame.conf = confidence.mid(frame.start, count);
            frame.motion = motion.mid(frame.start, count);
            const QJsonArray pose =
                    description.value(QStringLiteral("camera_to_world"))
                            .toArray();
            if (pose.size() != 4)
                return fail(QStringLiteral("invalid camera pose"));
            for (int r = 0; r < 4; ++r) {
                const QJsonArray row = pose[r].toArray();
                if (row.size() != 4)
                    return fail(QStringLiteral("invalid camera row"));
                for (int k = 0; k < 4; ++k) {
                    const double value = row[k].toDouble(
                            std::numeric_limits<double>::quiet_NaN());
                    if (!std::isfinite(value) ||
                        std::abs(value) > std::numeric_limits<float>::max())
                        return fail(QStringLiteral("non-finite camera pose"));
                    frame.cameraToWorld[r * 4 + k] = float(value);
                }
            }
            frame.image = description.value(QStringLiteral("image")).toString();
            QImageReader image(memberPath(frame.image));
            if (image.size() != loaded.sourceImageSize)
                return fail(QStringLiteral(
                        "frame image dimensions differ from source"));
            QImage decoded = image.read();
            if (decoded.isNull())
                return fail(QStringLiteral("cannot decode frame image"));
            loaded.images.append(decoded);
            loaded.frames.append(frame);
        }
    }
    loaded.hasCameras = true;
    const QJsonObject preview =
            root.value(QStringLiteral("preview")).toObject();
    qint64 previewPoints = 0;
    QByteArray ply;
    if (!integer(preview.value(QStringLiteral("points")), kPreviewMaxBytes / 15,
                 &previewPoints) ||
        !readMember(preview.value(QStringLiteral("file")),
                    kPreviewMaxBytes + 1024, &ply))
        return fail(QStringLiteral("invalid preview point cloud"));
    const QByteArray header = plyHeader(previewPoints);
    if (!ply.startsWith(header) ||
        ply.size() != header.size() + previewPoints * 15)
        return fail(QStringLiteral("invalid preview PLY layout"));
    loaded.previewXyz.resize(int(previewPoints * 3));
    loaded.previewRgb.resize(int(previewPoints * 3));
    for (int i = 0; i < previewPoints; ++i) {
        const char* record = ply.constData() + header.size() + i * 15;
        std::memcpy(loaded.previewXyz.data() + i * 3, record, 12);
        std::memcpy(loaded.previewRgb.data() + i * 3, record + 12, 3);
    }
    for (float value : loaded.previewXyz)
        if (!std::isfinite(value))
            return fail(QStringLiteral("non-finite preview point"));
    const QJsonArray finite =
            preview.value(QStringLiteral("finite_points_per_frame")).toArray();
    const QJsonArray eligible =
            preview.value(QStringLiteral("eligible_points_per_frame"))
                    .toArray();
    if (finite.size() != loaded.frameCount ||
        eligible.size() != loaded.frameCount)
        return fail(QStringLiteral("invalid preview frame counts"));
    for (int g = 0; g < loaded.frameCount; ++g) {
        qint64 n = 0, kept = 0;
        if (!integer(finite[g], qint64(loaded.width) * loaded.height, &n) ||
            !integer(eligible[g], n, &kept))
            return fail(QStringLiteral("invalid preview sampling counts"));
        loaded.previewFinite.append(int(n));
        loaded.previewEligible.append(int(kept));
    }
    const QJsonValue tracksValue = root.value(QStringLiteral("tracks"));
    if (!tracksValue.isNull()) {
        const QJsonObject tracks = tracksValue.toObject();
        TrackArrays& t = loaded.tracks;
        qint64 queries = 0, queryFrame = 0;
        QByteArray bin;
        if (!integer(tracks.value(QStringLiteral("query_count")),
                     INT_MAX / (3 * loaded.frameCount), &queries) ||
            !queries ||
            !integer(tracks.value(QStringLiteral("query_frame")),
                     loaded.frameCount - 1, &queryFrame) ||
            !readMember(tracks.value(QStringLiteral("file")), 512 * 1024 * 1024,
                        &bin) ||
            tracks.value(QStringLiteral("bytes")).toDouble(-1) != bin.size())
            return fail(QStringLiteral("invalid track metadata"));
        const QJsonObject arrays =
                tracks.value(QStringLiteral("arrays")).toObject();
        const qint64 T = loaded.frameCount, Q = queries;
        if (!readArray(arrays, "query_uv", {Q, 2}, bin, &t.queryUv) ||
            !readArray(arrays, "query_rgb", {Q, 3}, bin, &t.queryRgb) ||
            !readArray(arrays, "world_xyz", {T, Q, 3}, bin, &t.worldXyz) ||
            !readArray(arrays, "pixel_xy", {T, Q, 2}, bin, &t.pixelXy) ||
            !readArray(arrays, "visibility", {T, Q}, bin, &t.visibility) ||
            !readArray(arrays, "confidence", {T, Q}, bin, &t.confidence) ||
            !readArray(arrays, "valid", {T, Q}, bin, &t.valid))
            return fail(QStringLiteral("invalid track array descriptor"));
        t.queryFrame = int(queryFrame);
        t.queryCount = int(queries);
        t.frameCount = loaded.frameCount;
        t.motionMaskFilter =
                tracks.value(QStringLiteral("motion_mask_filter")).isObject();
        for (int i = 0; i < t.valid.size(); ++i) {
            if (t.valid[i] > 1 || !std::isfinite(t.visibility[i]) ||
                !std::isfinite(t.confidence[i]))
                return fail(
                        QStringLiteral("invalid track validity or confidence"));
            if (t.valid[i]) {
                for (int k = 0; k < 3; ++k)
                    if (!std::isfinite(t.worldXyz[i * 3 + k]))
                        return fail(QStringLiteral("non-finite valid track"));
                for (int k = 0; k < 2; ++k)
                    if (!std::isfinite(t.pixelXy[i * 2 + k]))
                        return fail(
                                QStringLiteral("non-finite valid track pixel"));
            }
        }
        loaded.hasTracks = true;
    }
    *scene = std::move(loaded);
    return true;
}

}  // namespace MultiViewReconSceneExport
