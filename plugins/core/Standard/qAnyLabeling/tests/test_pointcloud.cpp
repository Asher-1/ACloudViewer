// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QtEndian>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#ifdef Q_OS_UNIX
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "PointCloudColors.h"
#include "PointCloudDocument.h"

static void appendFloat(QByteArray* data, float value) {
    quint32 bits;
    std::memcpy(&bits, &value, 4);
    char raw[4];
    qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
    data->append(raw, 4);
}

static bool writeFile(const QString& path, const QByteArray& data) {
    QFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(data) == data.size();
}

static QByteArray readFile(const QString& path) {
    QFile file(path);
    return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
}

static QByteArray labelBytes(const QVector<quint32>& labels) {
    QByteArray data;
    for (quint32 label : labels) {
        char raw[4];
        qToLittleEndian<quint32>(label, reinterpret_cast<uchar*>(raw));
        data.append(raw, 4);
    }
    return data;
}

// One PLY scalar of the test fixtures: B = uchar, i = int32, f = float32,
// d = float64.
static void appendScalar(QByteArray* data,
                         bool little,
                         char code,
                         double value) {
    const int size = code == 'B' ? 1 : code == 'd' ? 8 : 4;
    quint64 bits = 0;
    if (code == 'B')
        bits = quint64(value);
    else if (code == 'i')
        bits = quint64(qint64(value));
    else if (code == 'f') {
        const float number = float(value);
        quint32 raw;
        std::memcpy(&raw, &number, 4);
        bits = raw;
    } else
        std::memcpy(&bits, &value, 8);
    char raw[8];
    for (int i = 0; i < size; ++i)
        raw[i] = char((bits >> (8 * (little ? i : size - 1 - i))) & 0xFF);
    data->append(raw, size);
}

// Upstream tests/test_pointcloud/test_io.py ply_file: the vertex properties
// are out of order and the faces carry a list property.
static bool writePlyFile(const QString& path,
                         const char* encoding,
                         bool intensity,
                         bool mesh) {
    QByteArray header =
            QByteArray("ply\nformat ") + encoding +
            " 1.0\ncomment test\nelement vertex 2\nproperty float "
            "z\nproperty double x\nproperty float y\nproperty uchar "
            "red\n";
    if (intensity) header += "property float intensity\n";
    if (mesh)
        header +=
                "element face 1\nproperty list uchar int "
                "vertex_indices\n";
    header += "end_header\n";
    const double rows[2][5] = {{3, 1, 2, 255, 0.5}, {6, 4, 5, 0, 0.8}};
    const bool ascii = !std::strcmp(encoding, "ascii");
    const bool little = !std::strcmp(encoding, "binary_little_endian");
    QByteArray payload;
    for (const auto& row : rows) {
        if (ascii) {
            QStringList tokens;
            for (int i = 0; i < (intensity ? 5 : 4); ++i)
                tokens << QString::number(row[i]);
            payload += tokens.join(QLatin1Char(' ')).toLatin1() + '\n';
        } else {
            appendScalar(&payload, little, 'f', row[0]);
            appendScalar(&payload, little, 'd', row[1]);
            appendScalar(&payload, little, 'f', row[2]);
            appendScalar(&payload, little, 'B', row[3]);
            if (intensity) appendScalar(&payload, little, 'f', row[4]);
        }
    }
    if (mesh) {
        if (ascii) {
            payload += "3 0 1 0\n";
        } else {
            appendScalar(&payload, little, 'B', 3);
            for (double index : {0.0, 1.0, 0.0})
                appendScalar(&payload, little, 'i', index);
        }
    }
    return writeFile(path, header + payload);
}

static QStringList fileNames(const QStringList& paths) {
    QStringList names;
    for (const QString& path : paths) names << QFileInfo(path).fileName();
    return names;
}

int runColorsProbe(int argc, char** argv) {
    if (argc == 4 && QString::fromLocal8Bit(argv[1]) == "--colors-probe") {
        QFile input(QString::fromLocal8Bit(argv[2]));
        if (!input.open(QIODevice::ReadOnly)) return 1;
        QJsonArray results;
        for (const auto& value :
             QJsonDocument::fromJson(input.readAll()).array()) {
            const auto item = value.toObject();
            QHash<quint16, QColor> palette;
            const auto definitions = item["palette"].toObject();
            for (auto it = definitions.begin(); it != definitions.end(); ++it)
                palette.insert(quint16(it.key().toInt()),
                               QColor(it.value().toString()));
            QColor rgb;
            const auto channels = item["rgb"].toArray();
            if (!channels.isEmpty())
                rgb = QColor(channels[0].toInt(), channels[1].toInt(),
                             channels[2].toInt());
            const auto color = pointCloudDisplayColor(
                    quint32(item["label"].toDouble()),
                    float(item["intensity"].toDouble()),
                    channels.isEmpty() ? nullptr : &rgb,
                    PointCloudColorMode(item["mode"].toInt()), palette,
                    item["low"].toDouble(), item["high"].toDouble(),
                    item["selected"].toBool());
            results.append(QJsonArray{double(color.x()), double(color.y()),
                                      double(color.z())});
        }
        QFile output(QString::fromLocal8Bit(argv[3]));
        return output.open(QIODevice::WriteOnly) &&
                               output.write(QJsonDocument(results).toJson()) > 0
                       ? 0
                       : 1;
    }
    return 0;
}

class PointCloudDocumentTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(temporary.isValid());
        binary = temporary.filePath("00001.bin");
        for (float value : {1.0f, 2.0f, 3.0f, 0.2f, 4.0f, 5.0f, 6.0f, 0.8f})
            appendFloat(&points, value);
        ASSERT_TRUE(writeFile(binary, points));
        ASSERT_TRUE(loadPointCloudFrame(binary, &frame, &error))
                << error.toStdString();
        ASSERT_EQ(frame.points.size(), 2);
    }
    QTemporaryDir temporary;
    QString binary, error;
    QByteArray points;
    PointCloudFrame frame;
};

TEST_F(PointCloudDocumentTest, BinLabelsRoundTripAndMixedUndo) {
    EXPECT_EQ(frame.points[1].z(), 6);
    EXPECT_EQ(frame.labels, (QVector<quint32>{0, 0}));
    PointCloudDocument document;
    document.setFrame(frame);
    ASSERT_TRUE(document.assign({0, 1}, 12, 7));
    EXPECT_TRUE(document.dirty());
    EXPECT_EQ(document.frame().labels,
              (QVector<quint32>{0x0007000c, 0x0007000c}));
    ASSERT_TRUE(document.undo());
    EXPECT_FALSE(document.dirty());
    ASSERT_TRUE(document.redo());
    ASSERT_TRUE(savePointCloudLabels(document.frame(), &error));
    document.markSaved();
    EXPECT_FALSE(document.dirty());
    ASSERT_TRUE(loadPointCloudFrame(binary, &frame, &error));
    EXPECT_EQ(frame.labels, (QVector<quint32>{0x0007000c, 0x0007000c}));
    EXPECT_FALSE(document.assign({2}, 1, 0));
    ASSERT_TRUE(document.assign({0}, 3, 0));
    ASSERT_TRUE(document.undo());
    EXPECT_FALSE(document.dirty());
    EXPECT_FALSE(savePointCloudLabels(frame, &error, binary));
    EXPECT_FALSE(error.isEmpty());
}

TEST_F(PointCloudDocumentTest, LockedClassesAndInstancesRejectEdits) {
    PointCloudDocument document;
    document.setFrame(frame);
    document.lockedClasses().insert(12);
    QString message;
    // Upstream _commit: the old or the new label may not be locked.
    EXPECT_FALSE(document.operate(
            {0}, 12, 0, PointCloudDocument::AssignSemantic, &message));
    EXPECT_EQ(message.toStdString(),
              "Unlock the class or instance before editing its points.");
    EXPECT_FALSE(document.assign({0}, 12, 0));
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{0, 0}));
    EXPECT_FALSE(document.dirty());
    // Edits that touch neither side of a locked label stay available.
    EXPECT_TRUE(
            document.operate({0}, 5, 0, PointCloudDocument::AssignSemantic));
    EXPECT_TRUE(
            document.operate({0}, 5, 0, PointCloudDocument::CreateInstance));
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{0x00010005, 0}));
    document.lockedInstances().insert(0x00010005);
    EXPECT_TRUE(document.instanceLocked(0x00010005));
    EXPECT_FALSE(document.instanceLocked(0x00020005));
    message.clear();
    EXPECT_FALSE(document.operate({0}, 9, 0, PointCloudDocument::AssignSemantic,
                                  &message));
    EXPECT_FALSE(message.isEmpty());
    EXPECT_FALSE(document.operate({0}, 5, 0,
                                  PointCloudDocument::RemoveFromInstance));
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{0x00010005, 0}));
    EXPECT_TRUE(
            document.operate({1}, 7, 0, PointCloudDocument::AssignSemantic));
    // Upstream _apply_edit: an instance lock ends when the instance is gone.
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.lockedInstances().isEmpty());
    EXPECT_FALSE(document.instanceLocked(0x00010005));
    // A locked class also locks each of its instances.
    document.lockedClasses().remove(12);
    document.lockedClasses().insert(5);
    EXPECT_TRUE(document.instanceLocked(0x00010005));
    EXPECT_FALSE(document.instanceLocked(0x00010007));
}

TEST_F(PointCloudDocumentTest, CancelledBinLoadPreservesExistingFrame) {
    const auto preserved = frame;
    EXPECT_FALSE(loadPointCloudFrame(binary, &frame, &error, {},
                                     [] { return true; }));
    EXPECT_TRUE(error.contains("cancelled"));
    EXPECT_EQ(frame.points, preserved.points);
    EXPECT_EQ(frame.labels, preserved.labels);
    EXPECT_EQ(frame.path, preserved.path);
    const auto large = temporary.filePath("large.bin");
    QByteArray many;
    for (int i = 0; i < 8193; ++i) many.append(points.left(16));
    ASSERT_TRUE(writeFile(large, many));
    int checks = 0;
    EXPECT_FALSE(loadPointCloudFrame(large, &frame, &error, {},
                                     [&] { return ++checks == 3; }));
    EXPECT_EQ(checks, 3);
    EXPECT_TRUE(error.contains("cancelled"));
    EXPECT_EQ(frame.path, preserved.path);
    EXPECT_EQ(frame.points, preserved.points);
}

TEST_F(PointCloudDocumentTest, SemanticAndInstanceOperationsRetainExactLabels) {
    PointCloudDocument document;
    document.setFrame(frame);
    ASSERT_TRUE(document.operate({0, 1}, 12, 0,
                                 PointCloudDocument::AssignSemantic, &error));
    ASSERT_TRUE(document.operate({0, 1}, 12, 0,
                                 PointCloudDocument::CreateInstance, &error));
    EXPECT_EQ(document.frame().labels,
              (QVector<quint32>{0x0001000c, 0x0001000c}));
    ASSERT_TRUE(document.operate(
            {0}, 12, 1, PointCloudDocument::RemoveFromInstance, &error));
    EXPECT_EQ(document.frame().labels[0], 12u);
    ASSERT_TRUE(document.operate({0}, 12, 1, PointCloudDocument::AddToInstance,
                                 &error));
    EXPECT_EQ(document.frame().labels[0], 0x0001000cu);
    ASSERT_TRUE(document.operate({0}, 12, 1, PointCloudDocument::SplitInstance,
                                 &error));
    EXPECT_EQ(document.frame().labels[0], 0x0002000cu);
}

TEST_F(PointCloudDocumentTest, PlyLoadCancellationAndLabelSizeValidation) {
    const auto ascii = temporary.filePath("frame.ply");
    const QByteArray ply =
            "ply\nformat ascii 1.0\nelement vertex 2\nproperty float "
            "x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar "
            "green\nproperty uchar blue\n"
            "element face 1\nproperty list uchar int "
            "vertex_indices\nend_header\n"
            "1 2 3 255 0 0\n4 5 6 0 255 0\n3 0 1 1\n";
    ASSERT_TRUE(writeFile(ascii, ply));
    ASSERT_TRUE(loadPointCloudFrame(ascii, &frame, &error))
            << error.toStdString();
    ASSERT_EQ(frame.points.size(), 2);
    EXPECT_FALSE(frame.hasIntensity);
    ASSERT_EQ(frame.rgb.size(), 2);
    EXPECT_EQ(frame.rgb[0], QColor(255, 0, 0));
    const auto preserved = frame;
    int checks = 0;
    EXPECT_FALSE(loadPointCloudFrame(ascii, &frame, &error, {},
                                     [&] { return ++checks == 5; }));
    EXPECT_EQ(checks, 5);
    EXPECT_TRUE(error.contains("cancelled"));
    EXPECT_EQ(frame.points, preserved.points);
    EXPECT_EQ(frame.rgb, preserved.rgb);
    ASSERT_TRUE(
            writeFile(temporary.filePath("frame.label"), QByteArray(4, '\0')));
    EXPECT_FALSE(loadPointCloudFrame(ascii, &frame, &error));
    EXPECT_FALSE(error.isEmpty());
}

TEST_F(PointCloudDocumentTest, PcdAsciiBinaryAndCompressedLoadsFollowUpstream) {
    // ASCII: comments, a blank row, a packed float rgb and no COUNT line.
    const auto ascii = temporary.filePath("frame_ascii.pcd");
    ASSERT_TRUE(writeFile(
            ascii,
            "# .PCD v0.5 - Point Cloud Data file format\nVERSION 0.5\n"
            "FIELDS x y z intensity rgb\nSIZE 4 4 4 4 4\nTYPE F F F F F\n"
            "WIDTH 2\nHEIGHT 1\nPOINTS 2\nVIEWPOINT 0 0 0 1 0 0 0\n"
            "DATA ascii\n1 2 3 0.5 16711680\n\n4 5 6 0.8 65280\n"));
    ASSERT_TRUE(loadPointCloudFrame(ascii, &frame, &error))
            << error.toStdString();
    ASSERT_EQ(frame.points.size(), 2);
    EXPECT_TRUE(frame.hasIntensity);
    EXPECT_TRUE(frame.points[1] == QVector4D(4, 5, 6, 0.8f));
    // Upstream views a float rgb as its float32 bits: 16711680.0f is
    // 0x4B7F0000 and 65280.0f is 0x477F0000, both (127, 0, 0).
    ASSERT_EQ(frame.rgb.size(), 2);
    EXPECT_EQ(frame.rgb[0], QColor(127, 0, 0));
    EXPECT_EQ(frame.rgb[1], QColor(127, 0, 0));

    // Binary: an unused field, a packed uint32 rgb and a double intensity.
    const auto binaryPcd = temporary.filePath("frame_binary.pcd");
    QByteArray bytes;
    const auto scalar = [&](quint64 bits, int size) {
        char raw[8];
        qToLittleEndian<quint64>(bits, reinterpret_cast<uchar*>(raw));
        bytes.append(raw, size);
    };
    const auto single = [](float value) {
        quint32 bits;
        std::memcpy(&bits, &value, 4);
        return bits;
    };
    const auto record = [&](float x, float y, float z, double intensity) {
        scalar(single(x), 4);
        scalar(single(y), 4);
        scalar(single(z), 4);
        scalar(0x1234, 2);
        scalar(0x0000ff00u, 4);
        quint64 bits;
        std::memcpy(&bits, &intensity, 8);
        scalar(bits, 8);
    };
    record(1.5f, -2.5f, 3.25f, 0.25);
    record(4, 5, 6, 0.75);
    ASSERT_TRUE(
            writeFile(binaryPcd,
                      "# comment\nFIELDS x y z pad rgb intensity\n"
                      "SIZE 4 4 4 2 4 8\nTYPE F F F U U F\nWIDTH 1\nHEIGHT 2\n"
                      "POINTS 2\nDATA binary\n" +
                              bytes));
    ASSERT_TRUE(loadPointCloudFrame(binaryPcd, &frame, &error))
            << error.toStdString();
    ASSERT_EQ(frame.points.size(), 2);
    EXPECT_TRUE(frame.hasIntensity);
    EXPECT_TRUE(frame.points[0] == QVector4D(1.5f, -2.5f, 3.25f, 0.25f));
    EXPECT_TRUE(frame.points[1] == QVector4D(4, 5, 6, 0.75f));
    ASSERT_EQ(frame.rgb.size(), 2);
    EXPECT_EQ(frame.rgb[1], QColor(0, 255, 0));

    // binary_compressed: the uncompressed buffer is field-major. A literal
    // x entry, a back reference duplicating it, then the y and z columns.
    const auto compressedPcd = temporary.filePath("frame_compressed.pcd");
    QByteArray stream;
    stream += char(3);
    stream.append(bytes.left(4), 4);
    stream += char(0x40);
    stream += char(3);
    stream += char(3);
    stream += char(7);
    stream += char(8);
    stream += char(9);
    stream += char(10);
    ASSERT_EQ(stream.size(), 12);
    ASSERT_TRUE(writeFile(
            compressedPcd,
            "FIELDS x y z\nSIZE 4 1 1\nTYPE F U U\nWIDTH 2\nHEIGHT 1\n"
            "POINTS 2\nDATA binary_compressed\n" +
                    QByteArray::fromHex("0c0000000c000000") + stream +
                    QByteArray(2, '\0')));
    ASSERT_TRUE(loadPointCloudFrame(compressedPcd, &frame, &error))
            << error.toStdString();
    ASSERT_EQ(frame.points.size(), 2);
    EXPECT_FALSE(frame.hasIntensity);
    EXPECT_TRUE(frame.rgb.isEmpty());
    EXPECT_TRUE(frame.points[0] == QVector4D(1.5f, 7, 9, 0));
    EXPECT_TRUE(frame.points[1] == QVector4D(1.5f, 8, 10, 0));
}

TEST_F(PointCloudDocumentTest, PcdRejectsBrokenHeadersAndTruncatedData) {
    const auto load = [&](const QByteArray& data) {
        const QString path = temporary.filePath("broken.pcd");
        EXPECT_TRUE(writeFile(path, data));
        PointCloudFrame broken;
        QString message;
        loadPointCloudFrame(path, &broken, &message);
        // Upstream prefixes every parser error with the point cloud path.
        if (message.isEmpty()) return message;
        EXPECT_TRUE(message.startsWith(path + ": ")) << message.toStdString();
        return message.mid(path.size() + 2);
    };
    // The data section is validated before x, y, and z are required, so the
    // broken-data cases below reuse a header that only declares x.
    const QByteArray layout =
            "FIELDS x\nSIZE 4\nTYPE F\nWIDTH 1\nHEIGHT "
            "1\nPOINTS 1\n";
    const QByteArray record(4, '\0');
    EXPECT_TRUE(load("FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 1\nHEIGHT "
                     "1\nPOINTS 1\nDATA ascii\n1 2 3\n")
                        .isEmpty());
    EXPECT_EQ(load("FIELDS x\nFIELDS y\n").toStdString(),
              "Duplicate PCD header field: FIELDS.");
    EXPECT_EQ(load("FIELDS x\nSIZE 2\nTYPE F\nWIDTH 1\nHEIGHT 1\nPOINTS "
                   "1\nDATA ascii\n1\n")
                      .toStdString(),
              "Invalid PCD point layout.");
    EXPECT_EQ(load("FIELDS x\nTYPE F\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA "
                   "ascii\n1\n")
                      .toStdString(),
              "Invalid PCD header fields.");
    EXPECT_EQ(load("FIELDS x\nSIZE 4 x\nTYPE F\nWIDTH 1\nHEIGHT 1\nPOINTS "
                   "1\nDATA ascii\n1\n")
                      .toStdString(),
              "Invalid PCD header fields.");
    EXPECT_EQ(load("FIELDS x\nSIZE 4\nTYPE F\nWIDTH 2\nHEIGHT 1\nPOINTS "
                   "3\nDATA ascii\n1 2 3\n")
                      .toStdString(),
              "Invalid PCD point layout.");
    EXPECT_EQ(load("FIELDS x\nSIZE 4\nTYPE F\nWIDTH 1\nHEIGHT 1\nPOINTS 1\n")
                      .toStdString(),
              "Incomplete PCD header.");
    EXPECT_EQ(load(layout + "DATA text\n").toStdString(),
              "Unsupported or missing PCD data encoding.");
    EXPECT_EQ(load("FIELDS y z\nSIZE 4 4\nTYPE F F\nWIDTH 1\nHEIGHT 1\n"
                   "POINTS 1\nDATA ascii\n1 2\n")
                      .toStdString(),
              "PCD points require scalar x, y, and z fields.");
    EXPECT_EQ(load("FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT "
                   "1 1 1 2\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 "
                   "2 3 4 5\n")
                      .toStdString(),
              "PCD intensity must be a scalar field.");
    EXPECT_EQ(load(layout + "DATA ascii\n1 2\n").toStdString(),
              "PCD point count or field count mismatch.");
    EXPECT_EQ(load("FIELDS x y\nSIZE 4 4\nTYPE F F\nWIDTH 1\nHEIGHT 1\n"
                   "POINTS 1\nDATA ascii\n1 x\n")
                      .toStdString(),
              "could not convert string 'x' to float64 at row 0, column 1.");
    EXPECT_EQ(load(layout + "DATA ascii\n1\nextra\n").toStdString(),
              "Unexpected data after declared PCD points.");
    EXPECT_EQ(load(layout + "DATA binary\n" + record.left(3)).toStdString(),
              "Truncated PCD binary points.");
    EXPECT_EQ(load(layout + "DATA binary\n" + record + char(1)).toStdString(),
              "Unexpected data after declared PCD points.");
    EXPECT_EQ(load(layout + "DATA binary_compressed\n" + record).toStdString(),
              "Truncated PCD compressed data header.");
    const QByteArray sizes = QByteArray::fromHex("040000000b000000");
    EXPECT_EQ(load(layout + "DATA binary_compressed\n" + sizes + record)
                      .toStdString(),
              "PCD uncompressed data size does not match its header.");
    // One literal byte cannot fill the announced four-byte record.
    const QByteArray shortSizes = QByteArray::fromHex("0200000004000000");
    EXPECT_EQ(load(layout + "DATA binary_compressed\n" + shortSizes +
                   QByteArray::fromHex("007f"))
                      .toStdString(),
              "PCD LZF data size does not match its header.");
    // A back reference into the empty output is refused.
    const QByteArray sizes4 = QByteArray::fromHex("0200000004000000");
    EXPECT_EQ(load(layout + "DATA binary_compressed\n" + sizes4 +
                   QByteArray::fromHex("2005"))
                      .toStdString(),
              "Invalid PCD LZF back reference.");
    const auto text = temporary.filePath("cloud.txt");
    ASSERT_TRUE(writeFile(text, "x"));
    EXPECT_FALSE(loadPointCloudFrame(text, &frame, &error));
    EXPECT_EQ(error.toStdString(),
              text.toStdString() +
                      ": supported point cloud formats are BIN, PLY, and PCD.");
}

// ---- Upstream tests/test_pointcloud/test_io.py ----

TEST_F(PointCloudDocumentTest, IncompleteBinRejectedWithFileName) {
    const auto broken = temporary.filePath("broken.bin");
    for (const QByteArray& payload :
         {QByteArray(), QByteArray("\0", 1), QByteArray(15, '\0'),
          QByteArray(17, '\0')}) {
        ASSERT_TRUE(writeFile(broken, payload));
        PointCloudFrame loaded;
        QString message;
        EXPECT_FALSE(loadPointCloudFrame(broken, &loaded, &message));
        EXPECT_TRUE(message.startsWith(broken + ": ")) << message.toStdString();
        EXPECT_EQ(message.toStdString(),
                  broken.toStdString() +
                          ": BIN must contain nonempty 16-byte XYZI records.");
    }
}

TEST_F(PointCloudDocumentTest, InvalidCoordinatesReportCountAndIndices) {
    int row = 0;
    for (float coordinate :
         {std::nanf(""), std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity()}) {
        const auto source =
                temporary.filePath(QString("scan%1.bin").arg(row++));
        QByteArray data;
        appendFloat(&data, coordinate);
        for (float value : {0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f})
            appendFloat(&data, value);
        ASSERT_TRUE(writeFile(source, data));
        PointCloudFrame loaded;
        QString message;
        EXPECT_FALSE(loadPointCloudFrame(source, &loaded, &message));
        EXPECT_EQ(message.toStdString(),
                  source.toStdString() +
                          ": 1 points have invalid coordinates; first point "
                          "indices: [0].");
    }
    // Twelve bad points list the first ten indices.
    const auto source = temporary.filePath("many.bin");
    QByteArray data;
    for (int i = 0; i < 12; ++i)
        for (float value : {std::nanf(""), 0.0f, 0.0f, 0.0f})
            appendFloat(&data, value);
    ASSERT_TRUE(writeFile(source, data));
    PointCloudFrame loaded;
    QString message;
    EXPECT_FALSE(loadPointCloudFrame(source, &loaded, &message));
    EXPECT_EQ(message.toStdString(),
              source.toStdString() +
                      ": 12 points have invalid coordinates; first point "
                      "indices: "
                      "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].");
}

TEST_F(PointCloudDocumentTest, NonfiniteIntensityAndInstanceWarnings) {
    const auto source = temporary.filePath("scan.bin");
    QByteArray data;
    // Point 0 keeps a nonfinite intensity, point 1 an instance ID on an
    // unlabeled class (upstream io.load_frame keeps both and warns).
    for (float value :
         {1.0f, 2.0f, 3.0f, std::nanf(""), 4.0f, 5.0f, 6.0f, 0.5f})
        appendFloat(&data, value);
    ASSERT_TRUE(writeFile(source, data));
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(loadPointCloudFrame(source, &loaded, &message))
            << message.toStdString();
    EXPECT_EQ(loaded.points.size(), 2);
    EXPECT_TRUE(std::isnan(loaded.points[0].w()));
    EXPECT_EQ(loaded.warnings.join(QLatin1Char('|')).toStdString(),
              "1 points have nonfinite intensity; only display colors use a "
              "fallback.");
    loaded.labels = {0xFFFFEA60, 0x00070000};
    ASSERT_TRUE(savePointCloudLabels(loaded, &message))
            << message.toStdString();
    ASSERT_TRUE(loadPointCloudFrame(source, &loaded, &message));
    EXPECT_EQ(loaded.labels, (QVector<quint32>{0xFFFFEA60, 0x00070000}));
    EXPECT_EQ(loaded.warnings.join(QLatin1Char('|')).toStdString(),
              "1 points have nonfinite intensity; only display colors use a "
              "fallback.|1 unlabeled points have nonzero instance IDs; "
              "original labels are preserved.");
}

TEST_F(PointCloudDocumentTest, CorruptLabelsNeverTreatedAsMissing) {
    for (const int size : {0, 1, 4, 12}) {
        const auto label =
                temporary.filePath(QString("scan%1.label").arg(size));
        ASSERT_TRUE(writeFile(label, QByteArray(size, '\0')));
        PointCloudFrame loaded;
        QString message;
        EXPECT_FALSE(loadPointCloudFrame(binary, &loaded, &message, label));
        EXPECT_EQ(message.toStdString(),
                  binary.toStdString() + ": " + label.toStdString() +
                          ": expected 2 labels (8 bytes), found " +
                          std::to_string(size) + " bytes.");
    }
}

TEST_F(PointCloudDocumentTest, MissingExplicitLabelDirectoryStaysIsolated) {
    ASSERT_TRUE(
            writeFile(temporary.filePath("00001.label"), labelBytes({10, 30})));
    ASSERT_TRUE(QDir().mkpath(temporary.filePath("labels")));
    ASSERT_TRUE(writeFile(temporary.filePath("labels/00001.label"),
                          labelBytes({40, 70})));
    const auto target = temporary.filePath("explicit/00001.label");
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, target));
    EXPECT_FALSE(loaded.labelExists);
    EXPECT_EQ(loaded.labelPath, target);
    EXPECT_EQ(loaded.labels, (QVector<quint32>{0, 0}));
    EXPECT_FALSE(QFileInfo(target).dir().exists());
    // Upstream _atomic_write creates the destination directory on save.
    ASSERT_TRUE(savePointCloudLabels(loaded, &message))
            << message.toStdString();
    QFile saved(target);
    ASSERT_TRUE(saved.open(QIODevice::ReadOnly));
    EXPECT_EQ(saved.readAll(), QByteArray(8, '\0'));
}

TEST_F(PointCloudDocumentTest, LegacyAndAdjacentLabelCandidates) {
    // A labels folder beside or above the point cloud is read in place and
    // saving never creates an adjacent default label file.
    for (const char* directory : {"clouds", "velodyne"}) {
        for (const char* extension : {"bin", "ply"}) {
            const auto pointDir = temporary.filePath(directory);
            ASSERT_TRUE(QDir().mkpath(pointDir));
            // A QString, not a dangling QStringBuilder temporary.
            const QString source = pointDir + "/scan." + extension;
            if (!std::strcmp(extension, "bin"))
                ASSERT_TRUE(writeFile(source, points));
            else
                ASSERT_TRUE(writePlyFile(source, "ascii", true, false));
            const auto legacyDir = !std::strcmp(directory, "velodyne")
                                           ? temporary.path()
                                           : pointDir;
            const QString legacy = legacyDir + "/labels/scan.label";
            ASSERT_TRUE(QDir().mkpath(legacyDir + "/labels"));
            const QVector<quint32> labels{0x0007000A, 0xFFFFEA60};
            ASSERT_TRUE(writeFile(legacy, labelBytes(labels)));
            PointCloudFrame loaded;
            QString message;
            ASSERT_TRUE(loadPointCloudFrame(source, &loaded, &message))
                    << message.toStdString();
            EXPECT_TRUE(loaded.labelExists);
            EXPECT_EQ(loaded.labelPath.toStdString(), legacy.toStdString());
            EXPECT_EQ(loaded.labels, labels);
            ASSERT_TRUE(savePointCloudLabels(loaded, &message));
            EXPECT_FALSE(QFileInfo(source).dir().exists(
                    QFileInfo(source).completeBaseName() + ".label"));
        }
    }
    // The adjacent file wins; an explicit path stays isolated from it.
    ASSERT_TRUE(
            writeFile(temporary.filePath("00001.label"), labelBytes({10, 30})));
    const auto legacy = temporary.filePath("labels/00001.label");
    ASSERT_TRUE(QDir().mkpath(temporary.filePath("labels")));
    ASSERT_TRUE(writeFile(legacy, labelBytes({40, 70})));
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message))
            << message.toStdString();
    EXPECT_EQ(loaded.labelPath.toStdString(),
              temporary.filePath("00001.label").toStdString());
    EXPECT_EQ(loaded.labels, (QVector<quint32>{10, 30}));
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, legacy))
            << message.toStdString();
    EXPECT_EQ(loaded.labelPath.toStdString(), legacy.toStdString());
    EXPECT_EQ(loaded.labels, (QVector<quint32>{40, 70}));
}

TEST_F(PointCloudDocumentTest, LabelSymlinksAreNotSkipped) {
    const auto adjacent = temporary.filePath("00001.label");
    ASSERT_TRUE(writeFile(adjacent, labelBytes({10, 30})));
    ASSERT_TRUE(QDir().mkpath(temporary.filePath("labels")));
    // Upstream test_legacy_alias_does_not_duplicate_adjacent_candidate: a
    // legacy link to the adjacent file is not a second candidate.
    const auto legacy = temporary.filePath("labels/00001.label");
    ASSERT_TRUE(QFile::link(adjacent, legacy));
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message))
            << message.toStdString();
    EXPECT_EQ(loaded.labelPath.toStdString(), adjacent.toStdString());
    EXPECT_EQ(loaded.labels, (QVector<quint32>{10, 30}));
    // Upstream test_broken_label_symlink_reports_missing_file: a dangling
    // link exists, so it is reported instead of treated as missing.
    const auto gone = temporary.filePath("gone.label");
    ASSERT_TRUE(QFile::remove(adjacent));
    ASSERT_TRUE(QFile::link(gone, adjacent));
    EXPECT_FALSE(loadPointCloudFrame(binary, &loaded, &message, adjacent));
    EXPECT_TRUE(message.startsWith(adjacent + ": ")) << message.toStdString();
    message.clear();
    EXPECT_FALSE(loadPointCloudFrame(binary, &loaded, &message));
    EXPECT_TRUE(message.startsWith(adjacent + ": ")) << message.toStdString();
}

TEST_F(PointCloudDocumentTest, SaveRejectsSourceAliasAndCountMismatch) {
    const auto alias = temporary.filePath("alias.label");
    std::error_code failure;
    std::filesystem::create_hard_link(binary.toStdString(), alias.toStdString(),
                                      failure);
    ASSERT_FALSE(failure) << failure.message();
    const auto original = points;
    QString message;
    EXPECT_FALSE(savePointCloudLabels(frame, &message, binary));
    EXPECT_EQ(message.toStdString(),
              binary.toStdString() +
                      ": label output must use the .label extension.");
    EXPECT_FALSE(savePointCloudLabels(frame, &message, alias));
    EXPECT_EQ(message.toStdString(),
              alias.toStdString() +
                      ": labels cannot overwrite the source point cloud.");
    EXPECT_EQ(readFile(binary), original);
    PointCloudFrame shortFrame = frame;
    shortFrame.labels = {0};
    const auto bad = temporary.filePath("bad.label");
    EXPECT_FALSE(savePointCloudLabels(shortFrame, &message, bad));
    EXPECT_EQ(message.toStdString(),
              bad.toStdString() + ": 1 labels do not match 2 points.");
    EXPECT_FALSE(QFileInfo::exists(bad));
    const auto text = temporary.filePath("bad.txt");
    EXPECT_FALSE(savePointCloudLabels(frame, &message, text));
    EXPECT_EQ(message.toStdString(),
              text.toStdString() +
                      ": label output must use the .label extension.");
    EXPECT_FALSE(QFileInfo::exists(text));
}

TEST_F(PointCloudDocumentTest, NaturalDiscoverySupportsVelodyneSequences) {
    const auto pointDir = temporary.filePath("velodyne");
    ASSERT_TRUE(QDir().mkpath(pointDir));
    for (const char* name :
         {"10.bin", "2.bin", "02.bin", "1.PLY", "3.pCd", "notes.txt"})
        ASSERT_TRUE(writeFile(pointDir + "/" + name, QByteArray()));
    ASSERT_TRUE(QDir().mkpath(pointDir + "/nested"));
    ASSERT_TRUE(writeFile(pointDir + "/nested/0.bin", QByteArray()));
    const QStringList expected{"1.PLY", "02.bin", "2.bin", "3.pCd", "10.bin"};
    QString message;
    EXPECT_EQ(fileNames(pointCloudDiscoverFrames(temporary.path(), &message)),
              expected);
    EXPECT_TRUE(message.isEmpty());
    EXPECT_EQ(fileNames(pointCloudDiscoverFrames(pointDir, &message)),
              expected);
    EXPECT_TRUE(pointCloudDiscoverFrames(temporary.filePath("absent"), &message)
                        .isEmpty());
    EXPECT_EQ(message.toStdString(),
              temporary.filePath("absent").toStdString() +
                      ": select a point cloud directory.");
    ASSERT_TRUE(QDir().mkpath(temporary.filePath("empty")));
    EXPECT_TRUE(pointCloudDiscoverFrames(temporary.filePath("empty"), &message)
                        .isEmpty());
    EXPECT_EQ(message.toStdString(),
              temporary.filePath("empty").toStdString() +
                      ": no BIN, PLY, or PCD point cloud files found.");
}

TEST_F(PointCloudDocumentTest, PlyEncodingsPreserveOrderAndOptionalAttributes) {
    int index = 0;
    for (const char* encoding :
         {"ascii", "binary_little_endian", "binary_big_endian"})
        for (bool intensity : {false, true})
            for (bool mesh : {false, true}) {
                const auto source =
                        temporary.filePath(QString("scan%1.ply").arg(index++));
                ASSERT_TRUE(writePlyFile(source, encoding, intensity, mesh));
                const auto original = readFile(source);
                PointCloudFrame loaded;
                QString message;
                ASSERT_TRUE(loadPointCloudFrame(source, &loaded, &message))
                        << message.toStdString();
                EXPECT_EQ(
                        loaded.labelPath.toStdString(),
                        temporary
                                .filePath(QFileInfo(source).completeBaseName() +
                                          ".label")
                                .toStdString());
                ASSERT_EQ(loaded.points.size(), 2);
                // Upstream keeps the point order and a zero intensity column
                // when the file has none.
                EXPECT_TRUE(loaded.points[0] ==
                            QVector4D(1, 2, 3, intensity ? 0.5f : 0.0f));
                EXPECT_TRUE(loaded.points[1] ==
                            QVector4D(4, 5, 6, intensity ? 0.8f : 0.0f));
                EXPECT_EQ(loaded.hasIntensity, intensity);
                EXPECT_EQ(loaded.warnings.size(), intensity ? 0 : 1);
                if (!intensity)
                    EXPECT_EQ(loaded.warnings.first().toStdString(),
                              "PLY has no intensity; intensity coloring is "
                              "unavailable.");
                loaded.labels = {0x0007000A, 0x0007001E};
                ASSERT_TRUE(savePointCloudLabels(loaded, &message))
                        << message.toStdString();
                ASSERT_TRUE(loadPointCloudFrame(source, &loaded, &message))
                        << message.toStdString();
                EXPECT_EQ(loaded.labels,
                          (QVector<quint32>{0x0007000A, 0x0007001E}));
                EXPECT_EQ(readFile(source), original);
            }
}

TEST_F(PointCloudDocumentTest, TruncatedPlyAndExtraRecordsRejected) {
    int index = 0;
    for (const char* encoding :
         {"ascii", "binary_little_endian", "binary_big_endian"}) {
        const auto source =
                temporary.filePath(QString("mesh%1.ply").arg(index++));
        ASSERT_TRUE(writePlyFile(source, encoding, true, true));
        const auto original = readFile(source);
        PointCloudFrame loaded;
        QString message;
        ASSERT_TRUE(writeFile(source, original.left(original.size() - 3)));
        EXPECT_FALSE(loadPointCloudFrame(source, &loaded, &message));
        EXPECT_TRUE(message.startsWith(source + ": ")) << message.toStdString();
        ASSERT_TRUE(writeFile(source, original + "unexpected"));
        EXPECT_FALSE(loadPointCloudFrame(source, &loaded, &message));
        EXPECT_EQ(message.toStdString(),
                  source.toStdString() +
                          ": Unexpected data after declared PLY elements.");
    }
}

TEST_F(PointCloudDocumentTest, InvalidPlyHeadersAndValuesReportPath) {
    const auto source = temporary.filePath("broken.ply");
    const auto load = [&](const QByteArray& data) {
        EXPECT_TRUE(writeFile(source, data));
        PointCloudFrame loaded;
        QString message;
        loadPointCloudFrame(source, &loaded, &message);
        if (!message.startsWith(source + ": ")) return QString();
        return message.mid(source.size() + 2);
    };
    for (const QByteArray& header :
         {QByteArray("ply\nformat ascii 1.0\nelement vertex 0\nproperty float "
                     "x\nend_header\n"),
          QByteArray("ply\nformat ascii 1.0\nelement vertex 1\nproperty float "
                     "x\nproperty float y\nend_header\n1 2\n"),
          QByteArray("ply\nformat ascii 1.0\nelement vertex 1\nproperty float "
                     "x\nproperty float x\nend_header\n1 2\n"),
          QByteArray("ply\nformat ascii 2.0\nend_header\n"),
          QByteArray("not a ply file\n"),
          QByteArray("ply\nformat ascii 1.0\n")})
        EXPECT_FALSE(load(header).isEmpty()) << header.constData();
    const QByteArray vertex =
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float "
            "x\nproperty float y\nproperty float z\n";
    EXPECT_EQ(load(vertex + "end_header\n1 2\n").toStdString(),
              "PLY vertex count or property count mismatch.");
    EXPECT_EQ(load(vertex + "end_header\n1 2 3 4\n").toStdString(),
              "PLY vertex count or property count mismatch.");
    // np.loadtxt skips blank rows, including one inside the header.
    EXPECT_TRUE(load("ply\n\nformat ascii 1.0\nelement vertex 1\nproperty "
                     "float x\nproperty float y\nproperty float "
                     "z\n\nend_header\n\n1 2 3\n\n")
                        .isEmpty());
    EXPECT_EQ(load("ply\nformat ascii 1.0\nelement vertex 1\nelement vertex 1\n"
                   "property float x\nend_header\n1\n")
                      .toStdString(),
              "Invalid or duplicate PLY element.");
    EXPECT_EQ(
            load("ply\nformat ascii 1.0\nelement vertex 1\nproperty list uchar "
                 "int x\nproperty float y\nproperty float z\nend_header\n"
                 "1 1 2 3\n")
                    .toStdString(),
            "List properties on PLY vertices are not supported.");
    EXPECT_EQ(load("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                   "property float y\nproperty float z\nelement face 1\n"
                   "end_header\n1 2 3\n")
                      .toStdString(),
              "PLY elements with records require properties.");
    EXPECT_EQ(
            load("ply\nformat ascii 1.0\nelement vertex 1\nproperty list float "
                 "int x\nend_header\n")
                    .toStdString(),
            "Unsupported PLY property declaration.");
    // A face list with an out-of-range uchar count, then a vertex overflow.
    EXPECT_EQ(load(vertex + "element face 1\nproperty list uchar int "
                            "vertex_indices\nend_header\n1 2 3\n256 0 1 0\n")
                      .toStdString(),
              "PLY integer value exceeds its declared type.");
    EXPECT_EQ(load(vertex + "end_header\n1 2 x\n").toStdString(),
              "could not convert string 'x' to float64 at row 0, column 2.");
    EXPECT_EQ(load(vertex +
                   "property uchar red\nproperty uchar green\nproperty uchar "
                   "blue\nproperty float intensity\nend_header\n1 2 3 256 0 "
                   "17 0.5\n")
                      .toStdString(),
              "Invalid integer in PLY vertex property.");
    PointCloudFrame loaded;
    QString message;
    // The PLY fixture of upstream test_ply_invalid_integer_attribute_rejected.
    const auto scan = temporary.filePath("scan.ply");
    ASSERT_TRUE(writePlyFile(scan, "ascii", true, false));
    QFile file(scan);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    QByteArray data = file.readAll();
    file.close();
    EXPECT_EQ(data.count("255"), 1);
    ASSERT_TRUE(writeFile(scan, data.replace("255", "256")));
    EXPECT_FALSE(loadPointCloudFrame(scan, &loaded, &message));
    EXPECT_EQ(message.toStdString(),
              scan.toStdString() + ": Invalid integer in PLY vertex property.");
}

TEST_F(PointCloudDocumentTest,
       PlyRgbPreservesColorsAndReportsMissingIntensity) {
    int index = 0;
    for (const char* encoding :
         {"ascii", "binary_little_endian", "binary_big_endian"}) {
        const auto source =
                temporary.filePath(QString("rgb%1.ply").arg(index++));
        const bool ascii = !std::strcmp(encoding, "ascii");
        const bool little = !std::strcmp(encoding, "binary_little_endian");
        QByteArray data =
                QByteArray("ply\nformat ") + encoding +
                " 1.0\nelement vertex 2\nproperty float x\nproperty float "
                "y\nproperty float z\nproperty uchar red\nproperty uchar "
                "green\nproperty uchar blue\nend_header\n";
        for (const auto& row : {QVector<int>{1, 2, 3, 255, 0, 17},
                                QVector<int>{4, 5, 6, 0, 128, 255}}) {
            if (ascii) {
                QStringList tokens;
                for (int value : row) tokens << QString::number(value);
                data += tokens.join(QLatin1Char(' ')).toLatin1() + '\n';
            } else
                for (int i = 0; i < row.size(); ++i)
                    appendScalar(&data, little, i < 3 ? 'f' : 'B', row[i]);
        }
        ASSERT_TRUE(writeFile(source, data));
        PointCloudFrame loaded;
        QString message;
        ASSERT_TRUE(loadPointCloudFrame(source, &loaded, &message))
                << message.toStdString();
        EXPECT_FALSE(loaded.hasIntensity);
        EXPECT_TRUE(loaded.points[1] == QVector4D(4, 5, 6, 0));
        ASSERT_EQ(loaded.rgb.size(), 2);
        EXPECT_EQ(loaded.rgb[0], QColor(255, 0, 17));
        EXPECT_EQ(loaded.rgb[1], QColor(0, 128, 255));
        EXPECT_EQ(loaded.warnings.join(QLatin1Char('|')).toStdString(),
                  "PLY has no intensity; intensity coloring is unavailable.");
    }
    // Colors are read only from uchar red, green and blue properties.
    ASSERT_TRUE(writeFile(temporary.filePath("float_rgb.ply"),
                          "ply\nformat ascii 1.0\nelement vertex 1\nproperty "
                          "float x\nproperty float y\nproperty float "
                          "z\nproperty float red\nproperty float "
                          "green\nproperty float blue\nproperty float "
                          "intensity\nend_header\n1 2 3 1 0 0 0.5\n"));
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(loadPointCloudFrame(temporary.filePath("float_rgb.ply"),
                                    &loaded, &message));
    EXPECT_TRUE(loaded.rgb.isEmpty());
    EXPECT_TRUE(loaded.warnings.isEmpty());
}

// ---- Upstream tests/test_pointcloud/test_io.py: read consistency guard ----

TEST_F(PointCloudDocumentTest, SourceChangedDuringReadIsRejected) {
    // test_source_changed_during_read_is_rejected and
    // test_file_replaced_during_read_is_rejected: a file that was appended to
    // or replaced after its points or labels were read is not accepted. The
    // cancelled callback runs between the end of a read and the check.
    const QString label = temporary.filePath("00001.label");
    const QByteArray labels = labelBytes({10, 30});
    QFile opened(binary);
    ASSERT_TRUE(opened.open(QIODevice::ReadOnly));
    const QDateTime modified =
            opened.fileTime(QFileDevice::FileModificationTime);
    opened.close();
    const QString replacement = temporary.filePath("replacement");
    const auto stage = [&](const QByteArray& data) {
        ASSERT_TRUE(writeFile(replacement, data));
        QFile stamp(replacement);
        ASSERT_TRUE(stamp.open(QIODevice::ReadWrite));
        // os.utime(replacement, ns=(st_atime_ns, st_mtime_ns)): the same size
        // and modification time leave only the identity of the file.
        ASSERT_TRUE(
                stamp.setFileTime(modified, QFileDevice::FileModificationTime));
        stamp.close();
    };
    // Callback 3 runs after the points of the BIN block were read, 6 after
    // the labels were read.
    const int afterRead[2] = {3, 6};
    for (int which = 0; which < 2; ++which) {
        for (bool replace : {false, true}) {
#ifdef Q_OS_WIN
            // An open file cannot be replaced on Windows.
            if (replace) continue;
#endif
            const QString target = which ? label : binary;
            const QByteArray content = which ? labels : points;
            ASSERT_TRUE(writeFile(binary, points));
            ASSERT_TRUE(writeFile(label, labels));
            if (replace) stage(content);
            int checks = 0;
            QString message;
            PointCloudFrame loaded;
            EXPECT_FALSE(loadPointCloudFrame(
                    binary, &loaded, &message, {},
                    [&] {
                        if (++checks != afterRead[which]) return false;
                        if (replace) {
                            std::error_code failure;
                            std::filesystem::rename(replacement.toStdString(),
                                                    target.toStdString(),
                                                    failure);
                            EXPECT_FALSE(failure) << failure.message();
                        } else {
                            QFile file(target);
                            EXPECT_TRUE(file.open(QIODevice::Append));
                            EXPECT_EQ(file.write("changed"), 7);
                        }
                        return false;
                    }))
                    << message.toStdString();
            EXPECT_EQ(checks, afterRead[which]);
            const QString changed =
                    "file changed during loading; retry loading.";
            // A label error names the point cloud file and the label file.
            QString expected = binary + ": ";
            if (which) expected += label + ": ";
            expected += changed;
            EXPECT_EQ(message.toStdString(), expected.toStdString());
            // A replacement with the same bytes is read by the next load; an
            // appended file fails its own size check.
            message.clear();
            EXPECT_EQ(loadPointCloudFrame(binary, &loaded, &message, label),
                      replace)
                    << message.toStdString();
            if (replace) {
                EXPECT_TRUE(message.isEmpty());
                EXPECT_EQ(loaded.labels, (QVector<quint32>{10, 30}));
            } else {
                // The appended file fails its own size check.
                EXPECT_TRUE(message.contains(which ? "expected 2 labels"
                                                   : "16-byte"))
                        << message.toStdString();
            }
        }
    }
}

TEST_F(PointCloudDocumentTest, LabelPermissionFailureIsNotTreatedAsMissing) {
#ifdef Q_OS_UNIX
    if (::geteuid() == 0) GTEST_SKIP() << "root ignores permissions";
    // test_label_permission_failure_is_not_treated_as_missing: lstat of the
    // label path raises PermissionError, which is reported instead of loading
    // the frame without its labels. A directory without search permission
    // fails the stat the same way.
    const QString locked = temporary.filePath("locked");
    const QString label = locked + "/00001.label";
    ASSERT_TRUE(QDir().mkpath(locked));
    ASSERT_TRUE(writeFile(label, labelBytes({10, 30})));
    const auto mode = [&](const QString& path, int permissions) {
        return ::chmod(QFile::encodeName(path).constData(), permissions) == 0;
    };
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(mode(locked, 0000));
    EXPECT_FALSE(loadPointCloudFrame(binary, &loaded, &message, label));
    EXPECT_TRUE(message.startsWith(label + ": ")) << message.toStdString();
    EXPECT_FALSE(message.contains("expected"));
    // The candidates of a frame are found through the same check: a labels
    // folder that cannot be searched is reported, not skipped.
    const QString legacy = temporary.filePath("labels");
    ASSERT_TRUE(QDir().mkpath(legacy));
    ASSERT_TRUE(mode(legacy, 0000));
    message.clear();
    EXPECT_FALSE(loadPointCloudFrame(binary, &loaded, &message));
    EXPECT_TRUE(message.startsWith(legacy + "/00001.label: "))
            << message.toStdString();
    ASSERT_TRUE(mode(legacy, 0755));
    // A label file without read permission exists and fails to open.
    ASSERT_TRUE(mode(locked, 0755));
    ASSERT_TRUE(mode(label, 0000));
    message.clear();
    EXPECT_FALSE(loadPointCloudFrame(binary, &loaded, &message, label));
    EXPECT_TRUE(message.startsWith(label + ": ")) << message.toStdString();
    EXPECT_FALSE(message.contains("expected"));
    ASSERT_TRUE(mode(label, 0644));
    // With the permission back the labels are read.
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, label));
    EXPECT_EQ(loaded.labels, (QVector<quint32>{10, 30}));
#endif
}

TEST_F(PointCloudDocumentTest, AtomicSaveFailureKeepsTargetAndDirtyState) {
    // test_atomic_save_failure_preserves_previous_result_and_dirty_state:
    // when the final replace fails the previous result is intact and the
    // document stays dirty. A directory at the target path fails the replace
    // of QSaveFile after the labels were written.
    PointCloudDocument document;
    document.setFrame(frame);
    ASSERT_TRUE(document.assign({0, 1}, 10, 0));
    const QString target = temporary.filePath("target.label");
    ASSERT_TRUE(QDir().mkpath(target));
    EXPECT_FALSE(savePointCloudLabels(document.frame(), &error, target));
    EXPECT_FALSE(error.isEmpty());
    EXPECT_TRUE(QFileInfo(target).isDir());
    EXPECT_TRUE(document.dirty());
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{10, 10}));
    // No temporary file of the failed write is left beside the target.
    const QStringList leftovers =
            QDir(temporary.path())
                    .entryList(QDir::Files | QDir::Hidden | QDir::System |
                               QDir::NoDotAndDotDot);
    for (const QString& name : leftovers)
        EXPECT_FALSE(name.startsWith(".target.label.")) << name.toStdString();
#ifdef Q_OS_UNIX
    // test_atomic_fsync_failure_leaves_existing_target_complete: a write that
    // fails after a previous result exists keeps that result. The temporary
    // file of a read-only directory cannot be created.
    if (::geteuid() != 0) {
        const QString previous = temporary.filePath("previous.label");
        ASSERT_TRUE(writeFile(previous, labelBytes({30, 40})));
        ASSERT_TRUE(::chmod(QFile::encodeName(temporary.path()).constData(),
                            0555) == 0);
        EXPECT_FALSE(savePointCloudLabels(document.frame(), &error, previous));
        EXPECT_FALSE(error.isEmpty());
        ASSERT_TRUE(::chmod(QFile::encodeName(temporary.path()).constData(),
                            0755) == 0);
        EXPECT_EQ(readFile(previous), labelBytes({30, 40}));
        EXPECT_FALSE(QFileInfo::exists(temporary.filePath(".previous.label")));
        EXPECT_TRUE(document.dirty());
    }
#endif
    // The pending labels are saved once the target can be written.
    EXPECT_TRUE(QDir(target).rmdir(target));
    ASSERT_TRUE(savePointCloudLabels(document.frame(), &error, target))
            << error.toStdString();
    EXPECT_EQ(readFile(target), labelBytes({10, 10}));
}

TEST_F(PointCloudDocumentTest, SavedLabelCountComesFromTheSourceHeader) {
    // test_pcd_labels_use_header_point_count: save_labels takes the count
    // from the PCD header POINTS field.
    const QString scan = temporary.filePath("scan.pcd");
    const QByteArray header =
            "FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n";
    ASSERT_TRUE(writeFile(scan, QByteArray(header) +
                                        "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA "
                                        "ascii\n1 2 3 0.2\n4 5 6 0.8\n"));
    PointCloudFrame loaded;
    QString message;
    ASSERT_TRUE(loadPointCloudFrame(scan, &loaded, &message))
            << message.toStdString();
    loaded.labels = {10, 20};
    const QString target = temporary.filePath("header.label");
    ASSERT_TRUE(savePointCloudLabels(loaded, &message, target))
            << message.toStdString();
    ASSERT_TRUE(loadPointCloudFrame(scan, &loaded, &message, target));
    EXPECT_EQ(loaded.labels, (QVector<quint32>{10, 20}));

    // The count is read from the source again at save time, so labels are
    // never stored for a point cloud that changed since it was loaded.
    const QString cloud = temporary.filePath("cloud.ply");
    const auto rejectedAfterRewrite = [&](const QString& source,
                                          const QByteArray& onePoint) {
        PointCloudFrame current;
        QString message;
        ASSERT_TRUE(loadPointCloudFrame(source, &current, &message))
                << message.toStdString();
        current.labels = {10, 20};
        const QString target = temporary.filePath("count.label");
        ASSERT_TRUE(writeFile(target, labelBytes({1, 2})));
        ASSERT_TRUE(savePointCloudLabels(current, &message, target))
                << message.toStdString();
        ASSERT_TRUE(writeFile(source, onePoint));
        EXPECT_FALSE(savePointCloudLabels(current, &message, target));
        EXPECT_EQ(message.toStdString(),
                  target.toStdString() + ": 2 labels do not match 1 points.");
        EXPECT_EQ(readFile(target), labelBytes({10, 20}));
        // A source that cannot be read at all is reported with its path.
        ASSERT_TRUE(QFile::remove(source));
        EXPECT_FALSE(savePointCloudLabels(current, &message, target));
        EXPECT_TRUE(message.startsWith(source + ": ")) << message.toStdString();
    };
    rejectedAfterRewrite(binary, points.left(16));
    ASSERT_TRUE(writeFile(binary, points));
    ASSERT_TRUE(writePlyFile(cloud, "ascii", true, false));
    rejectedAfterRewrite(cloud,
                         "ply\nformat ascii 1.0\nelement vertex 1\nproperty "
                         "float x\nproperty float y\nproperty float z\n"
                         "property float intensity\nend_header\n1 2 3 "
                         "0.2\n");
    rejectedAfterRewrite(
            scan, QByteArray(header) +
                          "WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3 "
                          "0.2\n");
}

TEST_F(PointCloudDocumentTest, InvalidClassEntriesReportPath) {
    // test_invalid_class_entries_report_path: every invalid class entry is
    // reported with the path of the file.
    const QString path = temporary.filePath("invalid.json");
    // The arguments are the array contents of the task sections.
    const auto reject = [&](const QByteArray& detection,
                            const QByteArray& segmentation) {
        QByteArray text = "{\"version\":1";
        if (!detection.isEmpty())
            text += ",\"detection\":{\"classes\":[" + detection + "]}";
        if (!segmentation.isEmpty())
            text += ",\"segmentation\":{\"classes\":[" + segmentation + "]}";
        EXPECT_TRUE(writeFile(path, text + "}"));
        QVector<PointCloudTaskClass> classes;
        QString message;
        EXPECT_EQ(readPointCloudClassConfig(path, true, &classes, &message),
                  PointCloudClassRead::Failed)
                << message.toStdString();
        EXPECT_TRUE(message.startsWith(path + ": ")) << message.toStdString();
        EXPECT_TRUE(classes.isEmpty());
        return message.mid(path.size() + 2);
    };
    const QByteArray object = R"({"id":1,"name":"Object","color":"#112233"})";
    EXPECT_EQ(
            reject(R"({"id":1,"name":"","color":"#112233"})", "").toStdString(),
            "Class 1: name must not be empty.");
    EXPECT_EQ(reject(R"({"id":1,"name":"Object","color":"blue"})", "")
                      .toStdString(),
              "Class 1: color must be #RRGGBB.");
    EXPECT_EQ(reject(R"({"id":65536,"name":"Object","color":"#112233"})", "")
                      .toStdString(),
              "ID is outside the supported 16-bit range.");
    EXPECT_EQ(reject(R"({"id":0.0,"name":"Unlabeled","color":"#808080"})", "")
                      .toStdString(),
              "IDs must be integers.");
    EXPECT_EQ(reject(R"({"id":1,"name":"Object"})", "").toStdString(),
              "Class entries require id, name and color fields.");
    const QString duplicate =
            QString::fromLatin1("%1,%1").arg(QString::fromUtf8(object));
    EXPECT_EQ(reject(duplicate.toLatin1(), "").toStdString(),
              "Duplicate class ID: 1.");
    // QJson reads every number as a double; an id that is not an integer
    // literal is rejected all the same.
    EXPECT_EQ(reject(R"({"id":"1","name":"Object","color":"#112233"})", "")
                      .toStdString(),
              "IDs must be integers.");
    EXPECT_EQ(reject(R"({"id":1e2,"name":"Object","color":"#112233"})", "")
                      .toStdString(),
              "IDs must be integers.");
    EXPECT_EQ(reject(R"({"id":1.5,"name":"Object","color":"#112233"})", "")
                      .toStdString(),
              "IDs must be integers.");
    EXPECT_EQ(reject(R"({"id":0,"name":"Object","color":"#112233"})", "")
                      .toStdString(),
              "Detection class IDs must be in 1-65535.");
    // The other task section of the file is validated as well.
    EXPECT_EQ(reject(object, R"({"id":3,"name":"Road","color":"#00ff00"})")
                      .toStdString(),
              "Class configuration must include ID 0 (unlabeled).");
    EXPECT_EQ(
            reject(object,
                   R"({"id":3,"name":"Road","color":"#00ff00"},{"id":3,"name":"Sky","color":"#0000ff"})")
                    .toStdString(),
            "Duplicate class ID: 3.");
    // A section that is not an object with a classes array.
    const auto rejectFile = [&](const QByteArray& sections,
                                const char* expected) {
        ASSERT_TRUE(
                writeFile(path, QByteArray("{\"version\":1") + sections + "}"));
        QVector<PointCloudTaskClass> classes;
        QString message;
        EXPECT_EQ(readPointCloudClassConfig(path, true, &classes, &message),
                  PointCloudClassRead::Failed)
                << message.toStdString();
        EXPECT_TRUE(message.startsWith(path + ": ")) << message.toStdString();
        EXPECT_EQ(message.mid(path.size() + 2).toStdString(), expected);
    };
    rejectFile(",\"detection\":[]", "detection requires a classes array.");
    rejectFile(",\"detection\":{\"classes\":{\"id\":1}}",
               "detection requires a classes array.");
    rejectFile(",\"detection\":{\"classes\":[" + object +
                       R"(]},"segmentation":{"classes":{"id":3}})",
               "segmentation requires a classes array.");
    // Upstream does not require unique class names.
    QVector<PointCloudTaskClass> classes;
    QString message;
    ASSERT_TRUE(writeFile(
            path, QByteArray("{\"version\":1,\"detection\":{\"classes\":[") +
                          object +
                          R"(,{"id":2,"name":"Object","color":"#445566"}]}})"));
    ASSERT_TRUE(readPointCloudClassConfig(path, true, &classes, &message) ==
                PointCloudClassRead::Loaded)
            << message.toStdString();
    EXPECT_TRUE(classes.size() == 2 && classes[1].id == 2 &&
                classes[1].name == "Object");
    ASSERT_TRUE(savePointCloudClassConfig(temporary.filePath("same-name.json"),
                                          true,
                                          {{1, "Object", QColor("#112233")},
                                           {2, "Object", QColor("#445566")}},
                                          &message))
            << message.toStdString();
}

// ---- Upstream tests/test_pointcloud/test_model.py ----

// Upstream test_model.py document(): a frame built from its labels; the point
// coordinates play no role in the document model.
static PointCloudFrame modelFrame(const QVector<quint32>& labels) {
    PointCloudFrame frame;
    frame.path = QStringLiteral("frame.bin");
    frame.labels = labels;
    return frame;
}

static quint32 packedLabel(quint32 semantic, quint32 instance) {
    return (instance << 16) | semantic;
}

TEST_F(PointCloudDocumentTest, InvalidInstanceOperationsAreAtomic) {
    PointCloudDocument document;
    const QVector<quint32> original{packedLabel(10, 1), packedLabel(10, 1),
                                    packedLabel(30, 1), 0};
    document.setFrame(modelFrame(original));
    const auto rejected = [&](const std::function<bool(QString&)>& operation,
                              const char* expected) {
        QString message;
        EXPECT_FALSE(operation(message));
        EXPECT_EQ(message.toStdString(), expected);
        EXPECT_TRUE(document.frame().labels == original);
        EXPECT_FALSE(document.dirty());
        EXPECT_FALSE(document.canUndo());
    };
    using Operation = PointCloudDocument::Operation;
    const auto create = [&](QVector<int> indices, quint16 semantic) {
        return [&document, indices, semantic](QString& error) {
            return document.operate(indices, semantic, 0,
                                    Operation::CreateInstance, &error);
        };
    };
    const auto keyed = [&](Operation operation, QVector<int> indices,
                           quint16 semantic, quint16 instance) {
        return [&document, operation, indices, semantic,
                instance](QString& error) {
            return document.operate(indices, semantic, instance, operation,
                                    &error);
        };
    };
    rejected(create({}, 10), "Select at least one point of the target class.");
    rejected(create({3}, 0), "ID is outside the supported 16-bit range.");
    rejected(create({2}, 10), "Select at least one point of the target class.");
    rejected(keyed(Operation::SplitInstance, {}, 10, 1),
             "Split requires a nonempty proper subset of an instance.");
    rejected(keyed(Operation::SplitInstance, {0, 1}, 10, 1),
             "Split requires a nonempty proper subset of an instance.");
    rejected(keyed(Operation::AddToInstance, {0}, 10, 3),
             "The selected instance no longer exists.");
    const auto merge = [&](quint16 semantic, quint16 instance,
                           QVector<QPair<quint16, quint16>> sources) {
        return [&document, semantic, instance, sources](QString& error) {
            return document.mergeInstances(semantic, instance, sources, &error);
        };
    };
    const quint16 ten = 10, one = 1, two = 2, thirty = 30;
    rejected(merge(ten, one, {{thirty, one}}),
             "Only instances of the same class can be merged.");
    rejected(merge(ten, one, {{ten, one}}),
             "Select at least two distinct instances to merge.");
    rejected(merge(ten, one, {{ten, two}}),
             "The selected instance no longer exists.");
    rejected(keyed(Operation::RemoveFromInstance, {0}, 10, 0),
             "ID is outside the supported 16-bit range.");
    rejected(keyed(Operation::RemoveFromInstance, {4}, 10, 1),
             "Point index is outside the current frame.");
}

TEST_F(PointCloudDocumentTest,
       SpecialZeroSemanticInstanceIsPreservedUntilExplicitEdit) {
    PointCloudDocument document;
    const QVector<quint32> original{packedLabel(0, 7), packedLabel(0, 7)};
    document.setFrame(modelFrame(original));
    QString message;
    EXPECT_FALSE(document.operate({1}, 0, 7, PointCloudDocument::AddToInstance,
                                  &message));
    EXPECT_EQ(message.toStdString(),
              "Unlabeled points cannot acquire an instance.");
    EXPECT_TRUE(document.frame().labels == original);
    EXPECT_TRUE(document.operate({0}, 0, 7,
                                 PointCloudDocument::RemoveFromInstance));
    EXPECT_TRUE(document.frame().labels ==
                (QVector<quint32>{0, packedLabel(0, 7)}));
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.frame().labels == original);
    // remove_from_instance([0], (0, 7)) == 1, then delete_instance((0, 7))
    // == 1.
    EXPECT_TRUE(document.operate({0}, 0, 7,
                                 PointCloudDocument::RemoveFromInstance));
    EXPECT_TRUE(document.deleteInstance(0, 7));
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{0, 0}));
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.frame().labels == original);
}

TEST_F(PointCloudDocumentTest, IdExhaustionAndMaximumIdNeverWrapAround) {
    PointCloudDocument document;
    QVector<quint32> labels;
    for (quint32 id = 1; id <= 65535; ++id)
        labels.append(packedLabel(65535, id));
    labels.append(65535);
    document.setFrame(modelFrame(labels));
    QString message;
    EXPECT_FALSE(document.operate(
            {65535}, 65535, 0, PointCloudDocument::CreateInstance, &message));
    EXPECT_EQ(message.toStdString(),
              "No instance IDs remain for this class (range 1-65535).");
    EXPECT_TRUE(document.frame().labels == labels);
    EXPECT_FALSE(document.dirty());
    // The highest ID is released and used again without a wraparound.
    EXPECT_TRUE(document.deleteInstance(65535, 65535));
    EXPECT_TRUE(document.operate({65535}, 65535, 0,
                                 PointCloudDocument::CreateInstance));
    EXPECT_EQ(document.frame().labels.last(), 0xFFFFFFFFu);
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.frame().labels == labels);
}

TEST_F(PointCloudDocumentTest, MergeAndDeleteAreSingleUndoSteps) {
    PointCloudDocument document;
    const QVector<quint32> original{packedLabel(10, 1), packedLabel(10, 1),
                                    packedLabel(10, 2), packedLabel(10, 2),
                                    packedLabel(10, 3), 0};
    document.setFrame(modelFrame(original));
    // A locked source rejects the whole merge before any point changes.
    document.lockedInstances().insert(packedLabel(10, 3));
    QString message;
    EXPECT_FALSE(document.mergeInstances(10, 1, {{10, 2}, {10, 3}}, &message));
    EXPECT_EQ(message.toStdString(),
              "Unlock the class or instance before editing its points.");
    EXPECT_TRUE(document.frame().labels == original);
    EXPECT_FALSE(document.dirty());
    EXPECT_FALSE(document.canUndo());
    document.lockedInstances().clear();
    // merge_instances((10, 1), [(10, 2), (10, 3), (10, 1)]) == 3: the target
    // itself is not a source.
    ASSERT_TRUE(document.mergeInstances(10, 1, {{10, 2}, {10, 3}, {10, 1}}));
    const QVector<quint32> merged{packedLabel(10, 1), packedLabel(10, 1),
                                  packedLabel(10, 1), packedLabel(10, 1),
                                  packedLabel(10, 1), 0};
    EXPECT_TRUE(document.frame().labels == merged);
    // One edit: one undo step restores every source instance.
    EXPECT_TRUE(document.undo());
    EXPECT_FALSE(document.canUndo());
    EXPECT_TRUE(document.frame().labels == original);
    EXPECT_TRUE(document.redo());
    EXPECT_TRUE(document.frame().labels == merged);
    // delete_instance((10, 1)) == 5.
    EXPECT_TRUE(document.deleteInstance(10, 1));
    EXPECT_TRUE(document.frame().labels ==
                (QVector<quint32>{10, 10, 10, 10, 10, 0}));
    EXPECT_TRUE(document.undo());
    EXPECT_TRUE(document.frame().labels == merged);
}

TEST_F(PointCloudDocumentTest, DirtyIsContentBasedBeyondHistoryLimit) {
    // Upstream AnnotationDocument(history_limit=20). The local history keeps
    // the upstream default of 50 operations, so 70 edits leave it.
    PointCloudDocument document;
    document.setFrame(modelFrame({0}));
    for (int classId = 1; classId <= 70; ++classId)
        ASSERT_TRUE(document.operate({0}, quint16(classId), 0,
                                     PointCloudDocument::AssignSemantic));
    for (int i = 0; i < 50; ++i) ASSERT_TRUE(document.undo());
    EXPECT_FALSE(document.canUndo());
    EXPECT_TRUE(document.dirty());
    EXPECT_EQ(document.frame().labels, (QVector<quint32>{20}));
    // The labels equal the saved baseline again without an undo entry for it.
    EXPECT_TRUE(
            document.operate({0}, 0, 0, PointCloudDocument::AssignSemantic));
    EXPECT_FALSE(document.dirty());
    EXPECT_FALSE(document.redo());
    EXPECT_FALSE(document.dirty());
    document.markSaved();
    EXPECT_TRUE(
            document.operate({0}, 10, 0, PointCloudDocument::AssignSemantic));
    EXPECT_TRUE(document.dirty());
    EXPECT_TRUE(
            document.operate({0}, 0, 0, PointCloudDocument::AssignSemantic));
    EXPECT_FALSE(document.dirty());
}

TEST_F(PointCloudDocumentTest, SelectionDuplicatesAreIgnored) {
    PointCloudDocument document;
    document.setFrame(modelFrame({0, 0, 0}));
    // assign_semantic([0, 0, 2], 10) == 2.
    EXPECT_TRUE(document.operate({0, 0, 2}, 10, 0,
                                 PointCloudDocument::AssignSemantic));
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{10, 0, 10}));
    // A repeated index is edited once. Upstream's boolean mask form of a
    // selection has no counterpart: the brush always passes point indices.
    EXPECT_TRUE(document.operate({1, 1, 1}, 10, 0,
                                 PointCloudDocument::AssignSemantic));
    EXPECT_TRUE(document.frame().labels == (QVector<quint32>{10, 10, 10}));
}

TEST_F(PointCloudDocumentTest,
       EditRevisionsTrackActualChangesAndPreserveHistory) {
    PointCloudDocument document;
    document.setFrame(modelFrame({0, 10, 0}));
    EXPECT_EQ(document.revision(), 0u);
    EXPECT_TRUE(document.lastChangedIndices().isEmpty());
    ASSERT_TRUE(document.operate({2, 0, 0, 1}, 10, 0,
                                 PointCloudDocument::AssignSemantic));
    EXPECT_EQ(document.revision(), 1u);
    const auto changed = document.lastChangedIndices();
    EXPECT_EQ(changed, (QVector<int>{0, 2}));
    document.operate({1}, 10, 0, PointCloudDocument::AssignSemantic);
    EXPECT_EQ(document.revision(), 1u);
    document.markSaved();
    EXPECT_EQ(document.revision(), 1u);
    ASSERT_TRUE(document.undo());
    EXPECT_EQ(document.revision(), 2u);
    EXPECT_EQ(document.lastChangedIndices(), changed);
    document.operate({0, 2}, 0, 0, PointCloudDocument::AssignSemantic);
    EXPECT_EQ(document.revision(), 2u);
    EXPECT_TRUE(document.canRedo());
    ASSERT_TRUE(document.redo());
    EXPECT_EQ(document.revision(), 3u);
    EXPECT_FALSE(document.redo());
    EXPECT_EQ(document.revision(), 3u);
    ASSERT_TRUE(
            document.operate({1}, 0, 0, PointCloudDocument::AssignSemantic));
    EXPECT_EQ(document.revision(), 4u);
    EXPECT_EQ(document.lastChangedIndices(), (QVector<int>{1}));
    EXPECT_EQ(changed, (QVector<int>{0, 2}));
    PointCloudCuboid box;
    box.id = 1;
    box.classId = 10;
    box.size = {{1, 2, 3}};
    ASSERT_TRUE(document.setCuboid(box));
    ASSERT_TRUE(document.undo());
    EXPECT_EQ(document.revision(), 4u);
    ASSERT_TRUE(document.assign({2, 0, 2}, 30, 0));
    EXPECT_EQ(document.revision(), 5u);
    EXPECT_EQ(document.lastChangedIndices(), (QVector<int>{0, 2}));
    document.setFrame(modelFrame({0}));
    EXPECT_EQ(document.revision(), 0u);
    EXPECT_TRUE(document.lastChangedIndices().isEmpty());
    EXPECT_FALSE(document.canUndo());
    EXPECT_FALSE(document.canRedo());
}

// Upstream test_cuboid_paths_match_loader_and_export_handles_unknown_classes,
// loader half: the cuboids are read from the label's folder first and from
// the point cloud's folder only until that file exists.
TEST_F(PointCloudDocumentTest, CuboidPathFollowsTheLabelThenTheSource) {
    PointCloudCuboid box;
    box.id = 1;
    box.classId = 10;
    box.center = {{5.0, 6.0, 7.0}};
    box.size = {{2.0, 3.0, 4.0}};
    const QString beside =
            temporary.filePath(QStringLiteral("00001.cuboids.json"));
    QString message;
    ASSERT_TRUE(savePointCloudCuboids(beside, binary, {box}, &message))
            << message.toStdString();
    const QString output = temporary.filePath(QStringLiteral("output"));
    ASSERT_TRUE(QDir().mkpath(output));
    const QString label = QDir(output).filePath(QStringLiteral("00001.label"));
    PointCloudFrame loaded;
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, label))
            << message.toStdString();
    const QString preferred =
            QDir(output).filePath(QStringLiteral("00001.cuboids.json"));
    EXPECT_EQ(loaded.cuboidPath, preferred);
    EXPECT_FALSE(loaded.cuboidExists);
    ASSERT_EQ(loaded.cuboids.size(), 1);
    EXPECT_TRUE(loaded.cuboids.at(0) == box);
    // save_cuboids(preferred, (), source): the file next to the label wins.
    ASSERT_TRUE(savePointCloudCuboids(preferred, binary, {}, &message))
            << message.toStdString();
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, label))
            << message.toStdString();
    EXPECT_TRUE(loaded.cuboidExists);
    EXPECT_TRUE(loaded.cuboids.isEmpty());
}

// Upstream test_destination_cuboids_override_source_even_without_destination_
// labels: an unreadable file next to the source does not hide the valid
// cuboids of the output folder, which then become the loaded location.
TEST_F(PointCloudDocumentTest, DestinationCuboidsOverrideUnreadableSource) {
    PointCloudCuboid box;
    box.id = 1;
    box.classId = 10;
    box.center = {{5.0, 6.0, 7.0}};
    box.size = {{2.0, 3.0, 4.0}};
    const QString beside =
            temporary.filePath(QStringLiteral("00001.cuboids.json"));
    writeFile(beside, "invalid json");
    const QString output = temporary.filePath(QStringLiteral("output"));
    ASSERT_TRUE(QDir().mkpath(output));
    const QString label = QDir(output).filePath(QStringLiteral("00001.label"));
    const QString target =
            QDir(output).filePath(QStringLiteral("00001.cuboids.json"));
    QString message;
    ASSERT_TRUE(savePointCloudCuboids(target, binary, {box}, &message))
            << message.toStdString();
    PointCloudFrame loaded;
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, label))
            << message.toStdString();
    ASSERT_EQ(loaded.cuboids.size(), 1);
    EXPECT_TRUE(loaded.cuboids.at(0) == box);
    EXPECT_TRUE(loaded.cuboidExists);
    EXPECT_FALSE(loaded.labelExists);
    EXPECT_EQ(loaded.cuboidPath, target);
    ASSERT_TRUE(savePointCloudCuboids(target, binary, {}, &message))
            << message.toStdString();
    ASSERT_TRUE(loadPointCloudFrame(binary, &loaded, &message, label))
            << message.toStdString();
    EXPECT_TRUE(loaded.cuboids.isEmpty());
    EXPECT_TRUE(readFile(beside) == "invalid json");
}

int main(int argc, char** argv) {
    if (argc == 4 && QString::fromLocal8Bit(argv[1]) == "--colors-probe")
        return runColorsProbe(argc, argv);
    QCoreApplication application(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
