// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "MapAnythingSceneExport.h"

#include <QBuffer>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace MapAnythingSceneExport {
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
                             std::initializer_list<int> shape,
                             quint32 offset,
                             quint32 bytes) {
    QJsonObject a;
    a.insert(QStringLiteral("dtype"), QString::fromLatin1(dtype));
    QJsonArray s;
    for (int d : shape) s.append(d);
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
void appendAligned(QByteArray* out, const T* data, size_t count) {
    while (out->size() % 4) out->append('\0');
    out->append(reinterpret_cast<const char*>(data), int(count * sizeof(T)));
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
QJsonObject tracksArrays(const MapAnythingScene::Scene& scene,
                         QByteArray* bin) {
    using namespace MapAnythingScene;
    const TrackArrays& t = scene.tracks;
    const int T = t.frameCount;
    const quint32 Q = (quint32)t.queryCount, TT = (quint32)T;
    QJsonObject arrays;
    quint32 offset = (quint32)bin->size();
    appendAligned(bin, t.queryUv.constData(), size_t(Q) * 2);
    arrays.insert(QStringLiteral("query_uv"),
                  arrayDescription("<f4", {int(Q), 2}, offset, Q * 8));
    offset = (quint32)bin->size();
    appendAligned(bin, t.queryRgb.constData(), size_t(Q) * 3);
    arrays.insert(QStringLiteral("query_rgb"),
                  arrayDescription("|u1", {int(Q), 3}, offset, Q * 3));
    offset = (quint32)bin->size();
    appendAligned(bin, t.worldXyz.constData(), size_t(TT) * Q * 3);
    arrays.insert(QStringLiteral("world_xyz"),
                  arrayDescription("<f4", {T, int(Q), 3}, offset, TT * Q * 12));
    offset = (quint32)bin->size();
    appendAligned(bin, t.pixelXy.constData(), size_t(TT) * Q * 2);
    arrays.insert(QStringLiteral("pixel_xy"),
                  arrayDescription("<f4", {T, int(Q), 2}, offset, TT * Q * 8));
    offset = (quint32)bin->size();
    appendAligned(bin, t.visibility.constData(), size_t(TT) * Q);
    arrays.insert(QStringLiteral("visibility"),
                  arrayDescription("<f4", {T, int(Q)}, offset, TT * Q * 4));
    offset = (quint32)bin->size();
    appendAligned(bin, t.confidence.constData(), size_t(TT) * Q);
    arrays.insert(QStringLiteral("confidence"),
                  arrayDescription("<f4", {T, int(Q)}, offset, TT * Q * 4));
    offset = (quint32)bin->size();
    appendAligned(bin, t.valid.constData(), size_t(TT) * Q);
    arrays.insert(QStringLiteral("valid"),
                  arrayDescription("|u1", {T, int(Q)}, offset, TT * Q));
    return arrays;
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

bool writePreviewPly(const MapAnythingScene::Scene& scene,
                     const QString& path,
                     QString* error) {
    return writePly(scene.previewXyz, scene.previewRgb, path, error);
}

QByteArray sceneJsonDocument(const MapAnythingScene::Scene& scene,
                             const QJsonObject& viewer) {
    using namespace MapAnythingScene;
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

QByteArray sceneJson(const MapAnythingScene::Scene& scene) {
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

bool writeSceneZip(const MapAnythingScene::Scene& scene,
                   const QString& path,
                   QString* error) {
    using namespace MapAnythingScene;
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
        appendAligned(&bin, position.constData(), (size_t)position.size());
        arrays.insert(QStringLiteral("position"),
                      arrayDescription("<f4", {position.size() / 12, 3}, 0,
                                       (quint32)position.size()));
        quint32 offset = (quint32)bin.size();
        appendAligned(&bin, color.constData(), (size_t)color.size());
        arrays.insert(QStringLiteral("color"),
                      arrayDescription("|u1", {color.size() / 3, 3}, offset,
                                       (quint32)color.size()));
        offset = (quint32)bin.size();
        appendAligned(&bin, motion.constData(), (size_t)motion.size());
        arrays.insert(QStringLiteral("motion"),
                      arrayDescription("|u1", {motion.size()}, offset,
                                       (quint32)motion.size()));
        offset = (quint32)bin.size();
        appendAligned(&bin, confidence.constData(), (size_t)confidence.size());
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

}  // namespace MapAnythingSceneExport
