// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>
#include <zlib.h>

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QSet>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QtEndian>
#include <cstdio>
#include <cstring>
#ifdef Q_OS_UNIX
#include <unistd.h>
#endif

#include "PointCloudDatasetExporter.h"

namespace {

// Upstream reads the archive with zipfile.ZipFile. This reads what
// exportPointCloudDataset writes: deflate members without a data descriptor.
// A malformed archive yields no members.
quint16 le16(const uchar* bytes) { return qFromLittleEndian<quint16>(bytes); }

quint32 le32(const uchar* bytes) { return qFromLittleEndian<quint32>(bytes); }

bool inflateRaw(const QByteArray& input, int expected, QByteArray* output) {
    z_stream stream{};
    if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) return false;
    stream.next_in =
            reinterpret_cast<Bytef*>(const_cast<char*>(input.constData()));
    stream.avail_in = static_cast<uInt>(input.size());
    output->resize(expected);
    stream.next_out = reinterpret_cast<Bytef*>(output->data());
    stream.avail_out = static_cast<uInt>(expected);
    int status = Z_OK;
    while (status == Z_OK) status = inflate(&stream, Z_FINISH);
    const bool complete =
            status == Z_STREAM_END && stream.total_out == uLong(expected);
    inflateEnd(&stream);
    return complete;
}

QMap<QString, QByteArray> archiveMembers(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    const QByteArray data = file.readAll();
    if (data.isEmpty()) return {};
    const uchar* bytes = reinterpret_cast<const uchar*>(data.constData());
    const int size = data.size();
    const int eocd = data.lastIndexOf(QByteArray("\x50\x4b\x05\x06", 4));
    if (eocd < 0 || eocd + 22 > size) return {};
    int position = int(le32(bytes + eocd + 16));
    QMap<QString, QByteArray> members;
    for (int i = 0, count = le16(bytes + eocd + 10); i < count; ++i) {
        if (position < 0 || position + 46 > size ||
            le32(bytes + position) != 0x02014b50u)
            return {};
        const int method = le16(bytes + position + 10);
        const int compressed = int(le32(bytes + position + 20));
        const int expected = int(le32(bytes + position + 24));
        const int nameLength = le16(bytes + position + 28);
        const int extraLength = le16(bytes + position + 30);
        const int commentLength = le16(bytes + position + 32);
        const int local = int(le32(bytes + position + 42));
        if (position + 46 + nameLength > size || local < 0 || local + 30 > size)
            return {};
        const QString name =
                QString::fromUtf8(data.constData() + position + 46, nameLength);
        // Local file header: name length at 26, extra length at 28.
        const int start = local + 30 + le16(bytes + local + 26) +
                          le16(bytes + local + 28);
        if (start < 0 || start + compressed > size) return {};
        QByteArray content;
        if (method == 8) {
            if (!inflateRaw(data.mid(start, compressed), expected, &content))
                return {};
        } else
            content = data.mid(start, compressed);
        members.insert(name, content);
        position += 46 + nameLength + extraLength + commentLength;
    }
    return members;
}

// Upstream tests/test_pointcloud/test_export.py dataset: three BIN frames of
// two points; the first two carry the same box on disk.
bool writeDataset(QTemporaryDir* temporary,
                  QVector<PointCloudFrame>* frames,
                  PointCloudCuboid* box) {
    QByteArray points;
    for (float value : {1.0f, 2.0f, 3.0f, 0.25f, 4.0f, 5.0f, 6.0f, 0.5f}) {
        quint32 bits;
        std::memcpy(&bits, &value, 4);
        char raw[4];
        qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
        points.append(raw, 4);
    }
    *box = PointCloudCuboid();
    box->id = 1;
    box->classId = 10;
    box->center = {{5.0, 6.0, 7.0}};
    box->size = {{2.0, 3.0, 4.0}};
    box->rotation = {{0.1, 0.2, -0.3}};
    box->occluded = true;
    box->locked = true;
    frames->clear();
    for (int index = 0; index < 3; ++index) {
        PointCloudFrame frame;
        frame.path = temporary->filePath(
                QStringLiteral("%1.bin").arg(index, 6, 10, QLatin1Char('0')));
        const QString stem = QFileInfo(frame.path).completeBaseName();
        frame.labelPath = QDir(temporary->path())
                                  .filePath(stem + QStringLiteral(".label"));
        frame.cuboidPath =
                QDir(temporary->path())
                        .filePath(stem + QStringLiteral(".cuboids.json"));
        QFile file(frame.path);
        if (!file.open(QIODevice::WriteOnly) ||
            file.write(points) != points.size())
            return false;
        frames->append(frame);
    }
    QString error;
    return savePointCloudCuboids(frames->at(0).cuboidPath, frames->at(0).path,
                                 {*box}, &error) &&
           savePointCloudCuboids(frames->at(1).cuboidPath, frames->at(1).path,
                                 {*box}, &error);
}

PointCloudDatasetExportOptions options(const QString& format,
                                       const QString& path,
                                       const QVector<PointCloudFrame>& frames) {
    PointCloudDatasetExportOptions options;
    options.format = format;
    options.outputPath = path;
    options.frames = frames;
    // Upstream default: the cuboids only, no point-cloud payload.
    options.includePointCloud = false;
    return options;
}

QByteArray readFileBytes(const QString& path) {
    QFile file(path);
    return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
}

QJsonArray datumaroItems(const QMap<QString, QByteArray>& members) {
    return QJsonDocument::fromJson(
                   members.value(QStringLiteral("annotations/default.json")))
            .object()[QStringLiteral("items")]
            .toArray();
}

QJsonArray slyFigures(const QMap<QString, QByteArray>& members,
                      const QString& stem) {
    return QJsonDocument::fromJson(
                   members.value(
                           QStringLiteral("ds0/ann/%1.pcd.json").arg(stem)))
            .object()[QStringLiteral("figures")]
            .toArray();
}

}  // namespace

TEST(PointCloudDatasetExporter, ExportsFormatsAndPreservesExistingArchives) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid())
            << (QStringLiteral("temporary folder unavailable")).toStdString();

    PointCloudFrame frame;
    frame.path = temporary.filePath(QStringLiteral("frame_01.bin"));
    frame.points = {QVector4D(1.0f, 2.0f, 3.0f, 0.5f),
                    QVector4D(4.0f, 5.0f, 6.0f, 0.75f)};
    PointCloudCuboid cuboid;
    cuboid.id = 7;
    cuboid.classId = 1;
    cuboid.center = {{1.0, 2.0, 3.0}};
    cuboid.size = {{4.0, 2.0, 1.5}};
    cuboid.rotation = {{0.1, 0.2, 0.3}};
    cuboid.occluded = true;
    frame.cuboids = {cuboid};

    PointCloudDatasetExportOptions options;
    options.frames = {frame};
    options.classNames.insert(1, QStringLiteral("car"));
    options.classColors.insert(1, QColor(QStringLiteral("#123456")));
    const QString unzip =
            QStandardPaths::findExecutable(QStringLiteral("unzip"));
    for (const QString& format :
         {QStringLiteral("datumaro"), QStringLiteral("kitti_raw"),
          QStringLiteral("sly_pointcloud")}) {
        options.format = format;
        options.outputPath =
                temporary.filePath(format + QStringLiteral(".zip"));
        int progress = -1;
        QString error;
        ASSERT_TRUE(exportPointCloudDataset(
                options,
                [&](int current, int total) {
                    if (total != 1 || current < progress || current > total)
                        return false;
                    progress = current;
                    return true;
                },
                &error))
                << (QStringLiteral("%1 export failed: %2").arg(format, error))
                           .toStdString();
        ASSERT_TRUE(progress == 1)
                << (QStringLiteral("%1 export progress missing").arg(format))
                           .toStdString();
        ASSERT_TRUE(QFile::exists(options.outputPath))
                << (QStringLiteral("%1 archive missing").arg(format))
                           .toStdString();
        if (!unzip.isEmpty()) {
            ASSERT_TRUE(QProcess::execute(unzip, {QStringLiteral("-tqq"),
                                                  options.outputPath}) == 0)
                    << (QStringLiteral("%1 ZIP integrity failed").arg(format))
                               .toStdString();
        }
        if (!unzip.isEmpty()) {
            QProcess listing;
            listing.start(unzip, {QStringLiteral("-l"), options.outputPath});
            ASSERT_TRUE(listing.waitForFinished() && listing.exitCode() == 0)
                    << (QStringLiteral("%1 ZIP listing failed").arg(format))
                               .toStdString();
            const QString contents =
                    QString::fromLocal8Bit(listing.readAllStandardOutput());
            const QStringList expected =
                    format == QStringLiteral("datumaro")
                            ? QStringList{QStringLiteral(
                                                  "annotations/default.json"),
                                          QStringLiteral("point_clouds/default/"
                                                         "frame_01.pcd")}
                    : format == QStringLiteral("kitti_raw")
                            ? QStringList{QStringLiteral("tracklet_labels.xml"),
                                          QStringLiteral("frame_list.txt"),
                                          QStringLiteral("velodyne_points/data/"
                                                         "frame_01.pcd")}
                            : QStringList{
                                      QStringLiteral("meta.json"),
                                      QStringLiteral("key_id_map.json"),
                                      QStringLiteral(
                                              "ds0/ann/frame_01.pcd.json"),
                                      QStringLiteral(
                                              "ds0/pointcloud/frame_01.pcd")};
            for (const QString& entry : expected) {
                ASSERT_TRUE(contents.contains(entry))
                        << (QStringLiteral("%1 ZIP missing %2")
                                    .arg(format, entry))
                                   .toStdString();
            }
        }
    }

    options.format = QStringLiteral("datumaro");
    options.outputPath = temporary.filePath(QStringLiteral("cancelled.zip"));
    QString error;
    ASSERT_TRUE(!exportPointCloudDataset(
            options, [](int, int) { return false; }, &error))
            << (QStringLiteral("cancellation must fail")).toStdString();
    ASSERT_TRUE(!QFile::exists(options.outputPath))
            << (QStringLiteral("cancelled archive was installed"))
                       .toStdString();
    QFile previous(options.outputPath);
    const QByteArray original("previous archive must survive");
    ASSERT_TRUE(previous.open(QIODevice::WriteOnly) &&
                previous.write(original) == original.size())
            << (QStringLiteral("existing archive fixture failed"))
                       .toStdString();
    previous.close();
    int callbacks = 0;
    ASSERT_TRUE(!exportPointCloudDataset(
            options, [&](int, int) { return ++callbacks < 3; }, &error))
            << (QStringLiteral("ZIP writing cancellation must fail"))
                       .toStdString();
    ASSERT_TRUE(previous.open(QIODevice::ReadOnly) &&
                previous.readAll() == original)
            << (QStringLiteral("cancellation must preserve the previous ZIP"))
                       .toStdString();
    previous.close();
    auto invalid = options;
    invalid.classNames.insert(2, QStringLiteral("car"));
    ASSERT_TRUE(!exportPointCloudDataset(invalid, {}, &error))
            << (QStringLiteral("duplicate class names must be rejected"))
                       .toStdString();
    invalid = options;
    invalid.frames[0].cuboids.append(cuboid);
    ASSERT_TRUE(!exportPointCloudDataset(invalid, {}, &error))
            << (QStringLiteral("duplicate cuboid IDs must be rejected"))
                       .toStdString();
    invalid = options;
    invalid.frames[0].path = options.outputPath;
    ASSERT_TRUE(!exportPointCloudDataset(invalid, {}, &error))
            << (QStringLiteral("source overwrite must be rejected"))
                       .toStdString();
    ASSERT_TRUE(previous.open(QIODevice::ReadOnly) &&
                previous.readAll() == original)
            << (QStringLiteral("invalid export must preserve the previous ZIP"))
                       .toStdString();
    previous.close();
    // PLY permits intensity and RGB together. Both fields must survive PCD
    // export in the upstream order, with explicit little-endian records.
    options.frames[0].rgb = {QColor(1, 2, 3), QColor(4, 5, 6)};
    ASSERT_TRUE(exportPointCloudDataset(options, {}, &error))
            << (QStringLiteral("RGB/intensity export failed: %1").arg(error))
                       .toStdString();
    if (!unzip.isEmpty()) {
        QProcess payload;
        payload.start(unzip,
                      {QStringLiteral("-p"), options.outputPath,
                       QStringLiteral("point_clouds/default/frame_01.pcd")});
        ASSERT_TRUE(payload.waitForFinished() && payload.exitCode() == 0)
                << (QStringLiteral("could not read RGB PCD payload"))
                           .toStdString();
        const QByteArray pcd = payload.readAllStandardOutput();
        const QByteArray marker("DATA binary\n");
        const int start = pcd.indexOf(marker) + marker.size();
        ASSERT_TRUE(pcd.contains("FIELDS x y z intensity rgb\n") &&
                    pcd.contains("TYPE F F F F U\n") &&
                    start >= marker.size() && pcd.size() - start == 40 &&
                    qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(
                            pcd.constData() + start)) == 0x3f800000u &&
                    qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(
                            pcd.constData() + start + 12)) == 0x3f000000u &&
                    qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(
                            pcd.constData() + start + 16)) == 0x010203u)
                << (QStringLiteral(
                            "RGB/intensity PCD binary contract mismatch"))
                           .toStdString();
    }
}

// ---- Upstream tests/test_pointcloud/test_export.py ----

// test_deleted_current_boxes_do_not_reappear: the archive carries the boxes
// of the frames in memory, not the ones still on disk.
TEST(PointCloudDatasetExporter, CurrentCuboidsComeFromMemoryNotFromDisk) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QVector<PointCloudFrame> frames;
    PointCloudCuboid box;
    ASSERT_TRUE(writeDataset(&temporary, &frames, &box));
    // The first frame still has its box on disk, but its last box was
    // deleted in the dialog. The second frame keeps its box in memory.
    frames[1].cuboids = {box};
    const QStringList stems{"000000", "000001", "000002"};
    for (const QString& format :
         {QStringLiteral("datumaro"), QStringLiteral("kitti_raw"),
          QStringLiteral("sly_pointcloud")}) {
        const QString target =
                temporary.filePath(format + QStringLiteral(".zip"));
        QString error;
        ASSERT_TRUE(exportPointCloudDataset(options(format, target, frames), {},
                                            &error))
                << error.toStdString();
        const auto members = archiveMembers(target);
        ASSERT_FALSE(members.isEmpty()) << format.toStdString();
        for (auto it = members.cbegin(); it != members.cend(); ++it)
            ASSERT_TRUE(!it.key().endsWith(QStringLiteral(".pcd")) &&
                        !it.key().endsWith(QStringLiteral(".label")))
                    << it.key().toStdString();
        if (format == QStringLiteral("datumaro")) {
            const auto items = datumaroItems(members);
            ASSERT_EQ(items.size(), 3);
            for (int i = 0; i < items.size(); ++i) {
                EXPECT_EQ(
                        items.at(i).toObject()[QStringLiteral("id")].toString(),
                        stems.at(i));
                EXPECT_EQ(items.at(i)
                                  .toObject()[QStringLiteral("annotations")]
                                  .toArray()
                                  .size(),
                          i == 1 ? 1 : 0);
            }
        } else if (format == QStringLiteral("kitti_raw")) {
            const QByteArray xml =
                    members.value(QStringLiteral("tracklet_labels.xml"));
            ASSERT_TRUE(xml.contains("<count>1</count>")) << xml.toStdString();
            EXPECT_TRUE(xml.contains("<first_frame>1</first_frame>"));
            ASSERT_EQ(
                    members.value(QStringLiteral("frame_list.txt")).count('\n'),
                    3);
        } else {
            // meta.json, key_id_map.json and one annotation file per frame.
            ASSERT_EQ(members.size(), 5);
            EXPECT_TRUE(slyFigures(members, stems.at(0)).isEmpty());
            EXPECT_TRUE(slyFigures(members, stems.at(2)).isEmpty());
            EXPECT_EQ(slyFigures(members, stems.at(1)).size(), 1);
        }
    }
}

// test_cuboid_paths_match_loader_and_export_handles_unknown_classes, export
// half: a box of a class the configuration does not list is exported under
// the upstream default name.
TEST(PointCloudDatasetExporter, UnknownClassesGetDefaultNames) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QVector<PointCloudFrame> frames;
    PointCloudCuboid box;
    ASSERT_TRUE(writeDataset(&temporary, &frames, &box));
    for (PointCloudFrame& frame : frames) frame.cuboids = {box};
    const QString target = temporary.filePath(QStringLiteral("export.zip"));
    QString error;
    ASSERT_TRUE(exportPointCloudDataset(
            options(QStringLiteral("datumaro"), target, frames), {}, &error))
            << error.toStdString();
    const auto labels =
            QJsonDocument::fromJson(archiveMembers(target).value(QStringLiteral(
                                            "annotations/default.json")))
                    .object()[QStringLiteral("categories")]
                    .toObject()[QStringLiteral("label")]
                    .toObject()[QStringLiteral("labels")]
                    .toArray();
    ASSERT_EQ(labels.size(), 1);
    EXPECT_EQ(labels.at(0).toObject()[QStringLiteral("name")].toString(),
              QStringLiteral("Class 10"));
}

// test_duplicate_names_and_source_protection: two frames with the same file
// name get distinct item IDs, and the archive never replaces a frame, also
// not through a symbolic or a hard link.
TEST(PointCloudDatasetExporter,
     DuplicateNamesStayUniqueAndSourcesAreProtected) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QVector<PointCloudFrame> frames;
    PointCloudCuboid box;
    ASSERT_TRUE(writeDataset(&temporary, &frames, &box));
    PointCloudCuboid moved = box;
    moved.center = {{8.0, 9.0, 10.0}};
    frames[0].cuboids = {moved};
    frames[1].cuboids = {box};
    const QString nested = temporary.filePath(QStringLiteral("nested"));
    ASSERT_TRUE(QDir().mkpath(nested));
    PointCloudFrame duplicate = frames.at(0);
    duplicate.path = nested + QStringLiteral("/000000.bin");
    ASSERT_TRUE(QFile::copy(frames.at(0).path, duplicate.path));
    frames.append(duplicate);
    const QString target = temporary.filePath(QStringLiteral("export.zip"));
    QString error;
    ASSERT_TRUE(exportPointCloudDataset(
            options(QStringLiteral("datumaro"), target, frames), {}, &error))
            << error.toStdString();
    const auto items = datumaroItems(archiveMembers(target));
    ASSERT_EQ(items.size(), 4);
    QSet<QString> ids;
    for (const auto& item : items)
        ids.insert(item.toObject()[QStringLiteral("id")].toString());
    EXPECT_EQ(ids.size(), 4);
    EXPECT_TRUE(ids.contains(QStringLiteral("000000")) &&
                ids.contains(QStringLiteral("3_000000")));
    const auto annotation =
            items.at(0).toObject()[QStringLiteral("annotations")].toArray();
    ASSERT_EQ(annotation.size(), 1);
    const auto position =
            annotation.at(0).toObject()[QStringLiteral("position")].toArray();
    ASSERT_EQ(position.size(), 3);
    EXPECT_EQ(position.at(0).toDouble(), 8.0);

#ifdef Q_OS_UNIX
    // A link to a frame is the frame: the export is refused with the
    // upstream message before a byte is written, and the frame keeps its
    // content.
    const QString source = frames.at(0).path;
    const QByteArray content = readFileBytes(source);
    ASSERT_TRUE(QFile::remove(target));
    ASSERT_TRUE(QFile::link(source, target));
    ASSERT_FALSE(exportPointCloudDataset(
            options(QStringLiteral("datumaro"), target, frames), {}, &error));
    EXPECT_TRUE(
            error.contains(QStringLiteral("source file"), Qt::CaseInsensitive))
            << error.toStdString();
    EXPECT_EQ(readFileBytes(source), content);
    ASSERT_TRUE(QFile::remove(target));
    ASSERT_EQ(::link(QFile::encodeName(source).constData(),
                     QFile::encodeName(target).constData()),
              0);
    ASSERT_FALSE(exportPointCloudDataset(
            options(QStringLiteral("datumaro"), target, frames), {}, &error));
    EXPECT_TRUE(
            error.contains(QStringLiteral("source file"), Qt::CaseInsensitive))
            << error.toStdString();
    EXPECT_EQ(readFileBytes(source), content);
    EXPECT_EQ(readFileBytes(target), content);
#endif
}

// test_invalid_annotations_do_not_create_partial_export: the annotations are
// validated before the archive is created.
TEST(PointCloudDatasetExporter, InvalidCuboidCreatesNoArchive) {
    QTemporaryDir temporary;
    ASSERT_TRUE(temporary.isValid());
    QVector<PointCloudFrame> frames;
    PointCloudCuboid box;
    ASSERT_TRUE(writeDataset(&temporary, &frames, &box));
    PointCloudCuboid broken = box;
    broken.size = {{0.0, 3.0, 4.0}};
    frames[1].cuboids = {box, broken};
    const QString target = temporary.filePath(QStringLiteral("export.zip"));
    QString error;
    EXPECT_FALSE(exportPointCloudDataset(
            options(QStringLiteral("sly_pointcloud"), target, frames), {},
            &error));
    EXPECT_FALSE(error.isEmpty());
    EXPECT_FALSE(QFile::exists(target));
    // The upstream case is a corrupt cuboid file of another frame: the
    // loader refuses the frame before the export starts.
    QFile corrupt(frames.at(0).cuboidPath);
    ASSERT_TRUE(corrupt.open(QIODevice::WriteOnly) && corrupt.write("{}") == 2);
    corrupt.close();
    PointCloudFrame reloaded;
    EXPECT_FALSE(loadPointCloudFrame(frames.at(0).path, &reloaded, &error))
            << error.toStdString();
    // Upstream matches the error on "cuboids".
    EXPECT_TRUE(error.contains(QStringLiteral("cuboids"), Qt::CaseInsensitive))
            << error.toStdString();
    EXPECT_FALSE(QFile::exists(target));
}

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
