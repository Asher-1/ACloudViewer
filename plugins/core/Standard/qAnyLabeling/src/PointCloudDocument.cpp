// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PointCloudDocument.h"

#include <sys/stat.h>

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QMap>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSet>
#include <QtEndian>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>

namespace {
bool pointCloudClassFailure(QString* error, const QString& message) {
    if (error) *error = message;
    return false;
}

struct Property {
    QByteArray name;
    QByteArray type;
    QByteArray countType;
};
struct Element {
    QByteArray name;
    qint64 count = 0;
    QVector<Property> properties;
};

int scalarSize(const QByteArray& type) {
    if (type == "char" || type == "int8" || type == "uchar" || type == "uint8")
        return 1;
    if (type == "short" || type == "int16" || type == "ushort" ||
        type == "uint16")
        return 2;
    if (type == "int" || type == "int32" || type == "uint" ||
        type == "uint32" || type == "float" || type == "float32")
        return 4;
    if (type == "double" || type == "float64") return 8;
    return 0;
}

bool scalar(QFile& file, const QByteArray& type, bool little, double* value) {
    const int size = scalarSize(type);
    char bytes[8] = {};
    if (!size || file.read(bytes, size) != size) return false;
    quint64 bits = 0;
    for (int i = 0; i < size; ++i) {
        const int shift = little ? 8 * i : 8 * (size - i - 1);
        bits |= quint64(quint8(bytes[i])) << shift;
    }
    if (type == "float" || type == "float32") {
        const quint32 raw = quint32(bits);
        float number;
        std::memcpy(&number, &raw, sizeof(number));
        *value = number;
    } else if (type == "double" || type == "float64") {
        std::memcpy(value, &bits, sizeof(bits));
    } else if (type == "char" || type == "int8")
        *value = qint8(bits);
    else if (type == "short" || type == "int16")
        *value = qint16(bits);
    else if (type == "int" || type == "int32")
        *value = qint32(bits);
    else
        *value = double(bits);
    return true;
}

bool loadCancelled(const std::function<bool()>& cancelled, QString* error) {
    if (!cancelled || !cancelled()) return false;
    *error = QStringLiteral("Point-cloud loading cancelled");
    return true;
}

// Upstream _path_present: a dangling symbolic link exists and then fails to
// open instead of counting as a missing annotation file.
bool pointCloudPathPresent(const QString& path) {
    const QFileInfo info(path);
    return info.exists() || info.isSymLink();
}

#ifdef Q_OS_WIN
typedef struct ::_stat64 NativeStat;
#else
using NativeStat = struct stat;
#endif

int nativeStat(const QString& path, NativeStat* info) {
#ifdef Q_OS_WIN
    return ::_wstat64(reinterpret_cast<const wchar_t*>(path.utf16()), info);
#else
    const QByteArray native = QFile::encodeName(path);
    return ::stat(native.constData(), info);
#endif
}

int nativeFstat(int descriptor, NativeStat* info) {
#ifdef Q_OS_WIN
    return ::_fstat64(descriptor, info);
#else
    return ::fstat(descriptor, info);
#endif
}

QString nativeError() { return QString::fromLocal8Bit(std::strerror(errno)); }

// Upstream _path_present on a label path: lstat raises every error but a
// missing file, so a permission failure is reported instead of loading the
// frame without its labels.
bool pointCloudLabelPresent(const QString& path,
                            bool* present,
                            QString* error) {
    NativeStat info;
    if (nativeStat(path, &info) == 0)
        *present = true;
    else if (errno == ENOENT || errno == ENOTDIR)
        // A dangling symbolic link is present and fails when opened.
        *present = QFileInfo(path).isSymLink();
    else
        return pointCloudClassFailure(error, path + ": " + nativeError());
    return true;
}

// Upstream io.py _signature: the identity of a file. The descriptor and the
// path are each compared with their own earlier value after a read.
struct PointCloudFileSignature {
    quint64 device = 0, inode = 0, size = 0, modified = 0, changed = 0;
};

bool operator==(const PointCloudFileSignature& left,
                const PointCloudFileSignature& right) {
    return left.device == right.device && left.inode == right.inode &&
           left.size == right.size && left.modified == right.modified &&
           left.changed == right.changed;
}

void nativeSignature(const NativeStat& info,
                     PointCloudFileSignature* signature) {
    signature->device = info.st_dev;
    signature->inode = info.st_ino;
    signature->size = quint64(info.st_size);
#ifdef Q_OS_WIN
    signature->modified = quint64(info.st_mtime) * 1000000000ull;
    signature->changed = quint64(info.st_ctime) * 1000000000ull;
#elif defined(__APPLE__) || defined(__FreeBSD__)
    signature->modified = quint64(info.st_mtimespec.tv_sec) * 1000000000ull +
                          quint64(info.st_mtimespec.tv_nsec);
    signature->changed = quint64(info.st_ctimespec.tv_sec) * 1000000000ull +
                         quint64(info.st_ctimespec.tv_nsec);
#else
    signature->modified = quint64(info.st_mtim.tv_sec) * 1000000000ull +
                          quint64(info.st_mtim.tv_nsec);
    signature->changed = quint64(info.st_ctim.tv_sec) * 1000000000ull +
                         quint64(info.st_ctim.tv_nsec);
#endif
}

struct PointCloudFileSnapshot {
    QString path;
    PointCloudFileSignature named, handle;
};

// Opens the file for reading and records both signatures, the path one first
// as upstream load_frame does. The error carries no path.
bool openPointCloudFile(const QString& path,
                        QFile* file,
                        PointCloudFileSnapshot* snapshot,
                        QString* error) {
    NativeStat info;
    snapshot->path = path;
    if (nativeStat(path, &info) != 0)
        return pointCloudClassFailure(error, nativeError());
    nativeSignature(info, &snapshot->named);
    if (!file->open(QIODevice::ReadOnly))
        return pointCloudClassFailure(error, file->errorString());
    if (nativeFstat(file->handle(), &info) != 0)
        return pointCloudClassFailure(error, nativeError());
    nativeSignature(info, &snapshot->handle);
    return true;
}

// Upstream _check_unchanged: a file that was modified or replaced while it
// was read is not accepted.
bool pointCloudFileChanged(QFile& file,
                           const PointCloudFileSnapshot& snapshot) {
    NativeStat info;
    PointCloudFileSignature current;
    if (nativeFstat(file.handle(), &info) != 0) return true;
    nativeSignature(info, &current);
    if (!(current == snapshot.handle)) return true;
    if (nativeStat(snapshot.path, &info) != 0) return true;
    nativeSignature(info, &current);
    return !(current == snapshot.named);
}

bool plyFailure(QString* error, const QString& message) {
    *error = message;
    return false;
}

// The PLY scalar types that upstream io.py stores as integers.
bool scalarInteger(const QByteArray& type) {
    return scalarSize(type) && type != "float" && type != "float32" &&
           type != "double" && type != "float64";
}

enum class PlyToken { Value, Invalid, Range };

// Upstream _ascii_scalar: an integer token is an exact integer within its
// declared type.
PlyToken plyAsciiScalar(const QByteArray& token,
                        const QByteArray& type,
                        double* value) {
    bool ok = false;
    const double number = token.toDouble(&ok);
    if (!ok) return PlyToken::Invalid;
    if (scalarInteger(type)) {
        const bool signedType = type[0] != 'u';
        const double limit =
                std::ldexp(1.0, scalarSize(type) * 8 - (signedType ? 1 : 0));
        if (!std::isfinite(number) || std::floor(number) != number ||
            number < (signedType ? -limit : 0) || number > limit - 1)
            return PlyToken::Range;
    }
    *value = number;
    return PlyToken::Value;
}

// The message of float() / int() / np.loadtxt for a token that is not a
// number.
QString plyTokenError(const QByteArray& token,
                      const QByteArray& type,
                      bool vertex,
                      qint64 row,
                      int column) {
    const QString text = QString::fromLatin1(token);
    if (vertex)
        return QString("could not convert string '%1' to float64 at row %2, "
                       "column %3.")
                .arg(text)
                .arg(row)
                .arg(column);
    return scalarInteger(type)
                   ? QString("invalid literal for int() with base 10: '%1'.")
                             .arg(text)
                   : QString("could not convert string to float.");
}

const Property* plyProperty(const Element& element, const QByteArray& name) {
    for (const Property& property : element.properties)
        if (property.name == name) return &property;
    return nullptr;
}

const Element* plyElement(const QVector<Element>& elements,
                          const QByteArray& name) {
    for (const Element& element : elements)
        if (element.name == name) return &element;
    return nullptr;
}

// Upstream _ply_header. The validated encoding and elements are returned for
// reading and for counting the points at save time.
bool readPlyHeader(QFile& file,
                   QByteArray* headerEncoding,
                   QVector<Element>* headerElements,
                   QString* error,
                   const std::function<bool()>& cancelled) {
    if (file.readLine(256).trimmed() != "ply")
        return plyFailure(error, "Missing PLY magic header.");
    QByteArray encoding;
    QVector<Element> elements;
    bool ended = false;
    while (!ended) {
        if (loadCancelled(cancelled, error)) return false;
        if (file.pos() >= 1024 * 1024)
            return plyFailure(error, "PLY header exceeds 1 MiB.");
        const QByteArray line = file.readLine(65536);
        if (line.isEmpty()) return plyFailure(error, "Incomplete PLY header.");
        const QList<QByteArray> fields = line.simplified().split(' ');
        if (fields.size() == 1 && fields[0].isEmpty()) continue;
        if (fields[0] == "comment" || fields[0] == "obj_info") continue;
        if (fields[0] == "end_header" && fields.size() == 1) {
            ended = true;
        } else if (fields[0] == "format" && fields.size() == 3) {
            if (!encoding.isEmpty() || fields[2] != "1.0")
                return plyFailure(
                        error,
                        "Unsupported or repeated PLY format declaration.");
            encoding = fields[1];
        } else if (fields[0] == "element" && fields.size() == 3) {
            bool ok = false;
            const qint64 count = fields[2].toLongLong(&ok);
            const bool duplicate = std::any_of(
                    elements.begin(), elements.end(),
                    [&](const Element& e) { return e.name == fields[1]; });
            // The record loop indexes with int, so a larger count cannot be
            // read here.
            if (!ok || count < 0 || count > std::numeric_limits<int>::max() ||
                duplicate)
                return plyFailure(error, "Invalid or duplicate PLY element.");
            Element element;
            element.name = fields[1];
            element.count = count;
            elements.append(element);
        } else if (fields[0] == "property" && !elements.isEmpty()) {
            Property property;
            if (fields.size() == 3 && scalarSize(fields[1])) {
                property.type = fields[1];
                property.name = fields[2];
            } else if (fields.size() == 5 && fields[1] == "list" &&
                       scalarInteger(fields[2]) && scalarSize(fields[3])) {
                property.countType = fields[2];
                property.type = fields[3];
                property.name = fields[4];
            } else {
                return plyFailure(error,
                                  "Unsupported PLY property declaration.");
            }
            const auto& properties = elements.last().properties;
            if (std::any_of(properties.begin(), properties.end(),
                            [&](const Property& p) {
                                return p.name == property.name;
                            }))
                return plyFailure(error, "Duplicate PLY property name.");
            elements.last().properties.append(property);
        } else {
            return plyFailure(error, "Invalid PLY header declaration.");
        }
    }
    if (encoding != "ascii" && encoding != "binary_little_endian" &&
        encoding != "binary_big_endian")
        return plyFailure(error, "Unsupported or missing PLY encoding.");
    const Element* vertex = plyElement(elements, "vertex");
    if (!vertex || !vertex->count)
        return plyFailure(error, "PLY requires a nonempty vertex element.");
    if (!plyProperty(*vertex, "x") || !plyProperty(*vertex, "y") ||
        !plyProperty(*vertex, "z"))
        return plyFailure(error, "PLY vertices require x, y and z properties.");
    for (const Property& property : vertex->properties)
        if (!property.countType.isEmpty())
            return plyFailure(
                    error,
                    "List properties on PLY vertices are not supported.");
    for (const Element& element : elements)
        if (element.count && element.properties.isEmpty())
            return plyFailure(error,
                              "PLY elements with records require properties.");
    *headerEncoding = encoding;
    *headerElements = std::move(elements);
    return true;
}

// Upstream _read_ply.
bool readPly(QFile& file,
             PointCloudFrame* frame,
             QString* error,
             const std::function<bool()>& cancelled) {
    QByteArray encoding;
    QVector<Element> elements;
    if (!readPlyHeader(file, &encoding, &elements, error, cancelled))
        return false;
    const Element* vertex = plyElement(elements, "vertex");
    frame->hasIntensity = plyProperty(*vertex, "intensity") != nullptr;
    // Upstream reads colors only from uchar red, green and blue properties.
    bool rgbBytes = true;
    for (const char* name : {"red", "green", "blue"}) {
        const Property* property = plyProperty(*vertex, name);
        if (property &&
            (property->type == "uchar" || property->type == "uint8"))
            continue;
        rgbBytes = false;
    }
    frame->points.reserve(int(vertex->count));
    if (rgbBytes) frame->rgb.reserve(int(vertex->count));

    const bool ascii = encoding == "ascii";
    const bool little = encoding == "binary_little_endian";
    for (const Element& element : elements) {
        const bool isVertex = element.name == "vertex";
        // Upstream _skip_ply_records skips fixed-size records whole, but
        // only for elements other than vertex.
        if (!ascii && !isVertex &&
            std::none_of(
                    element.properties.begin(), element.properties.end(),
                    [](const Property& p) { return !p.countType.isEmpty(); })) {
            // Upstream _skip_ply_records skips fixed-size records whole.
            qint64 size = 0;
            for (const Property& property : element.properties)
                size += scalarSize(property.type);
            size *= element.count;
            if (size > file.bytesAvailable())
                return plyFailure(error, "Truncated PLY data records.");
            file.skip(size);
            continue;
        }
        for (qint64 row = 0; row < element.count; ++row) {
            if ((row % 1024 == 0) && loadCancelled(cancelled, error))
                return false;
            QList<QByteArray> tokens;
            if (ascii) {
                // Upstream np.loadtxt skips blank rows.
                for (;;) {
                    const QByteArray line = file.readLine();
                    tokens = line.simplified().split(' ');
                    if ((line.isEmpty() && file.atEnd()) ||
                        !(tokens.size() == 1 && tokens[0].isEmpty()))
                        break;
                }
            }
            // np.loadtxt reads whole rows: any width mismatch fails first.
            if (ascii && isVertex && tokens.size() != element.properties.size())
                return plyFailure(
                        error, "PLY vertex count or property count mismatch.");
            int cursor = 0;
            double x = 0, y = 0, z = 0, intensity = 0, red = 0, green = 0,
                   blue = 0;
            for (int column = 0; column < element.properties.size(); ++column) {
                const Property& property = element.properties[column];
                double countValue = 1;
                if (!property.countType.isEmpty()) {
                    if (ascii) {
                        if (cursor >= tokens.size())
                            return plyFailure(error,
                                              "Truncated PLY list record.");
                        const QByteArray text = tokens[cursor++];
                        const PlyToken token = plyAsciiScalar(
                                text, property.countType, &countValue);
                        if (token == PlyToken::Range)
                            return plyFailure(error,
                                              "PLY integer value exceeds its "
                                              "declared type.");
                        if (token == PlyToken::Invalid)
                            return plyFailure(
                                    error,
                                    plyTokenError(text, property.countType,
                                                  isVertex, row, column));
                    } else if (!scalar(file, property.countType, little,
                                       &countValue)) {
                        return plyFailure(error, "Truncated PLY list data.");
                    }
                    if (countValue < 0)
                        return plyFailure(error, "Negative PLY list length.");
                    if (countValue > double(file.size()))
                        return plyFailure(error,
                                          ascii ? "Truncated PLY data record."
                                                : "Truncated PLY list data.");
                }
                if (!ascii && property.countType.isEmpty() &&
                    file.bytesAvailable() < scalarSize(property.type))
                    return plyFailure(error,
                                      isVertex ? "Truncated PLY vertex records."
                                               : "Truncated PLY data records.");
                for (qint64 item = 0; item < qint64(countValue); ++item) {
                    if ((item % 1024 == 0) && loadCancelled(cancelled, error))
                        return false;
                    double value = 0;
                    if (ascii) {
                        if (cursor >= tokens.size())
                            return plyFailure(
                                    error,
                                    isVertex ? "PLY vertex count or property "
                                               "count mismatch."
                                             : "Truncated PLY data record.");
                        const QByteArray text = tokens[cursor++];
                        const PlyToken token =
                                plyAsciiScalar(text, property.type, &value);
                        if (token == PlyToken::Range)
                            return plyFailure(
                                    error,
                                    isVertex ? "Invalid integer in PLY vertex "
                                               "property."
                                             : "PLY integer value exceeds its "
                                               "declared type.");
                        if (token == PlyToken::Invalid)
                            return plyFailure(
                                    error,
                                    plyTokenError(text, property.type, isVertex,
                                                  row, column));
                    } else if (!scalar(file, property.type, little, &value)) {
                        return plyFailure(
                                error, isVertex
                                               ? "Truncated PLY vertex records."
                                               : "Truncated PLY data records.");
                    }
                    if (!isVertex) continue;
                    if (property.name == "x")
                        x = value;
                    else if (property.name == "y")
                        y = value;
                    else if (property.name == "z")
                        z = value;
                    else if (property.name == "intensity")
                        intensity = value;
                    else if (property.name == "red")
                        red = value;
                    else if (property.name == "green")
                        green = value;
                    else if (property.name == "blue")
                        blue = value;
                }
            }
            if (ascii && cursor != tokens.size())
                return plyFailure(error,
                                  "Unexpected values in PLY data record.");
            if (isVertex) {
                frame->points.append(QVector4D(float(x), float(y), float(z),
                                               float(intensity)));
                if (rgbBytes)
                    frame->rgb.append(QColor(int(red), int(green), int(blue)));
            }
        }
    }
    const QByteArray rest = file.readAll();
    if (ascii ? !rest.trimmed().isEmpty() : !rest.isEmpty())
        return plyFailure(error,
                          "Unexpected data after declared PLY elements.");
    return true;
}

// Upstream io.py _PCD_TYPES: the (TYPE, SIZE) pairs of a scalar field.
int pcdScalarSize(char type, int size) {
    const bool floating = type == 'F' && (size == 4 || size == 8);
    const bool integral = (type == 'I' || type == 'U') &&
                          (size == 1 || size == 2 || size == 4 || size == 8);
    return floating || integral ? size : 0;
}

struct PcdField {
    QByteArray name;
    char type = 0;
    int size = 0;
    int count = 0;
};

bool pcdFailure(QString* error, const char* message) {
    *error = QString::fromLatin1(message);
    return false;
}

// Upstream _lzf_decompress.
bool pcdLzfDecompress(const QByteArray& data,
                      qint64 expectedSize,
                      QByteArray* output,
                      QString* error) {
    output->clear();
    output->reserve(int(expectedSize));
    qint64 position = 0;
    while (position < data.size()) {
        const quint32 control = quint8(data.at(int(position++)));
        if (control < 32) {
            const qint64 length = control + 1;
            if (position + length > data.size())
                return pcdFailure(error, "Truncated PCD LZF literal run.");
            output->append(data.constData() + position, int(length));
            position += length;
            continue;
        }
        qint64 length = control >> 5;
        qint64 reference = (control & 0x1F) << 8;
        if (length == 7) {
            if (position >= data.size())
                return pcdFailure(error, "Truncated PCD LZF back reference.");
            length += quint8(data.at(int(position++)));
        }
        if (position >= data.size())
            return pcdFailure(error, "Truncated PCD LZF back reference.");
        reference += quint8(data.at(int(position++)));
        reference = output->size() - reference - 1;
        length += 2;
        if (reference < 0)
            return pcdFailure(error, "Invalid PCD LZF back reference.");
        for (qint64 i = 0; i < length; ++i) {
            if (reference >= output->size())
                return pcdFailure(error, "Invalid PCD LZF back reference.");
            output->append(output->at(int(reference)));
            ++reference;
        }
    }
    if (output->size() != expectedSize)
        return pcdFailure(error,
                          "PCD LZF data size does not match its header.");
    return true;
}

// Little-endian binary scalar of a PCD field.
void pcdScalar(const uchar* bytes, const PcdField& field, double* value) {
    quint64 bits = 0;
    for (int i = 0; i < field.size; ++i) bits |= quint64(bytes[i]) << (8 * i);
    if (field.type == 'F') {
        if (field.size == 4) {
            float number;
            const quint32 raw = quint32(bits);
            std::memcpy(&number, &raw, 4);
            *value = number;
        } else
            std::memcpy(value, &bits, 8);
    } else if (field.type == 'I') {
        if (field.size == 1)
            *value = qint8(bits);
        else if (field.size == 2)
            *value = qint16(bits);
        else if (field.size == 4)
            *value = qint32(bits);
        else
            *value = qint64(bits);
    } else
        *value = double(bits);
}

// Upstream _pcd_header. The validated field layout, point count and encoding
// are returned for reading and for counting the points at save time.
bool readPcdHeader(QFile& file,
                   QVector<PcdField>* layout,
                   qint64* count,
                   QByteArray* dataEncoding,
                   QString* error,
                   const std::function<bool()>& cancelled) {
    QMap<QByteArray, QList<QByteArray>> entries;
    QByteArray encoding;
    bool data = false;
    while (file.pos() < 1024 * 1024) {
        if (loadCancelled(cancelled, error)) return false;
        const QByteArray line = file.readLine(65536);
        if (line.isEmpty()) return pcdFailure(error, "Incomplete PCD header.");
        if (std::any_of(line.cbegin(), line.cend(),
                        [](char c) { return quint8(c) >= 0x80; }))
            return pcdFailure(error, "PCD header is not ASCII encoded.");
        const QList<QByteArray> fields = line.simplified().split(' ');
        if (fields.size() == 1 && fields.first().isEmpty()) continue;
        if (fields.first().startsWith("#")) continue;
        const QByteArray key = fields.first().toUpper();
        if (key == "DATA") {
            if (fields.size() != 2 ||
                (fields[1].toLower() != "ascii" &&
                 fields[1].toLower() != "binary" &&
                 fields[1].toLower() != "binary_compressed"))
                return pcdFailure(error,
                                  "Unsupported or missing PCD data encoding.");
            encoding = fields[1].toLower();
            data = true;
            break;
        }
        if (entries.contains(key)) {
            *error = QStringLiteral("Duplicate PCD header field: ") +
                     QString::fromLatin1(key) + QLatin1Char('.');
            return false;
        }
        entries.insert(key, fields.mid(1));
    }
    if (!data) return pcdFailure(error, "PCD header exceeds 1 MiB.");

    // Upstream parses every SIZE and COUNT entry as an integer before the
    // layout is validated; a later valid number must not clear an earlier
    // failure.
    bool headerOk = true;
    const auto headerInt = [&](const QList<QByteArray>& values, int index) {
        qint64 result = 0;
        bool number = false;
        if (index < values.size()) result = values[index].toLongLong(&number);
        headerOk &= number;
        return result;
    };
    const QList<QByteArray> names = entries.value("FIELDS");
    const QList<QByteArray> sizes = entries.value("SIZE");
    const QList<QByteArray> types = entries.value("TYPE");
    QList<QByteArray> counts = entries.value("COUNT");
    if (!entries.contains("COUNT")) {
        for (int i = 0; i < names.size(); ++i)
            counts.append(QByteArrayLiteral("1"));
    }
    const QList<QByteArray>* numberLists[] = {&sizes, &counts};
    for (const QList<QByteArray>* list : numberLists)
        for (int i = 0; i < list->size(); ++i) headerInt(*list, i);
    // Upstream matches the whole upper-case type name; anything else is an
    // invalid layout.
    const auto typeName = [](const QByteArray& type) {
        const QByteArray upper = type.toUpper();
        return upper == "F"   ? 'F'
               : upper == "I" ? 'I'
               : upper == "U" ? 'U'
                              : char(0);
    };
    QVector<PcdField> fields;
    for (int i = 0; i < names.size(); ++i) {
        const char type = i < types.size() ? typeName(types[i]) : char(0);
        fields.append({names[i], type, int(headerInt(sizes, i)),
                       int(headerInt(counts, i))});
    }
    const qint64 width = headerInt(entries.value("WIDTH"), 0);
    const qint64 height = headerInt(entries.value("HEIGHT"), 0);
    const qint64 pointCount = headerInt(
            entries.value("POINTS", {QByteArray::number(width * height)}), 0);
    if (!headerOk) return pcdFailure(error, "Invalid PCD header fields.");
    QSet<QByteArray> unique;
    bool validLayout = !names.isEmpty();
    for (const PcdField& field : fields) {
        unique.insert(field.name);
        validLayout &= field.size > 0 && field.count > 0 &&
                       pcdScalarSize(field.type, field.size) > 0;
    }
    if (!validLayout || unique.size() != names.size() ||
        sizes.size() != names.size() || types.size() != names.size() ||
        counts.size() != names.size() || width <= 0 || height <= 0 ||
        pointCount <= 0 || pointCount != width * height ||
        pointCount > std::numeric_limits<int>::max())
        return pcdFailure(error, "Invalid PCD point layout.");
    *layout = fields;
    *count = pointCount;
    *dataEncoding = encoding;
    return true;
}

// Upstream _read_pcd: the data section is validated (and, for compressed
// files, decoded) before the required scalar fields are checked.
bool readPcd(QFile& file,
             PointCloudFrame* frame,
             QString* error,
             const std::function<bool()>& cancelled) {
    QVector<PcdField> fields;
    qint64 pointCount = 0;
    QByteArray encoding;
    if (!readPcdHeader(file, &fields, &pointCount, &encoding, error, cancelled))
        return false;

    // Upstream _pcd_columns.
    const bool ascii = encoding == "ascii";
    const bool compressed = encoding == "binary_compressed";
    qint64 valueCount = 0, recordSize = 0;
    for (const PcdField& field : fields) {
        valueCount += field.count;
        recordSize += qint64(field.size) * field.count;
    }
    const qint64 dataStart = file.pos();
    QByteArray raw;
    if (ascii) {
        qint64 rows = 0;
        while (rows < pointCount) {
            if (!(rows % 1024) && loadCancelled(cancelled, error)) return false;
            const QByteArray line = file.readLine();
            const QList<QByteArray> tokens = line.simplified().split(' ');
            if (tokens.size() == 1 && tokens.first().isEmpty()) {
                if (line.isEmpty() && file.atEnd()) break;
                continue;
            }
            if (tokens.size() != valueCount)
                return pcdFailure(error,
                                  "PCD point count or field count mismatch.");
            for (int column = 0; column < tokens.size(); ++column) {
                bool number = false;
                tokens[column].toDouble(&number);
                if (!number) {
                    // numpy.loadtxt has no dedicated message for a
                    // non-numeric token; report it the same way.
                    *error = QStringLiteral(
                                     "could not convert string '%1' to float64 "
                                     "at row %2, column %3.")
                                     .arg(QString::fromLatin1(tokens[column]),
                                          QString::number(rows),
                                          QString::number(column));
                    return false;
                }
            }
            ++rows;
        }
        if (rows != pointCount)
            return pcdFailure(error,
                              "PCD point count or field count mismatch.");
        if (!file.readAll().trimmed().isEmpty())
            return pcdFailure(error,
                              "Unexpected data after declared PCD points.");
        file.seek(dataStart);
    } else if (compressed) {
        const QByteArray header = file.read(8);
        if (header.size() != 8)
            return pcdFailure(error, "Truncated PCD compressed data header.");
        const qint64 compressedSize = qFromLittleEndian<quint32>(
                reinterpret_cast<const uchar*>(header.constData()));
        const qint64 uncompressedSize = qFromLittleEndian<quint32>(
                reinterpret_cast<const uchar*>(header.constData() + 4));
        if (compressedSize > file.size() - file.pos())
            return pcdFailure(error,
                              "PCD compressed data size does not match its "
                              "file.");
        const QByteArray compressedData = file.read(int(compressedSize));
        if (compressedData.size() != compressedSize)
            return pcdFailure(error, "Truncated PCD compressed points.");
        QByteArray rest = file.readAll();
        rest.replace('\0', QByteArray());
        if (!rest.isEmpty())
            return pcdFailure(error,
                              "Unexpected data after declared PCD points.");
        qint64 expectedSize = 0;
        for (const PcdField& field : fields)
            expectedSize += qint64(field.size) * field.count * pointCount;
        if (uncompressedSize != expectedSize)
            return pcdFailure(
                    error,
                    "PCD uncompressed data size does not match its header.");
        if (!pcdLzfDecompress(compressedData, uncompressedSize, &raw, error))
            return false;
    } else {
        if (pointCount * recordSize > file.size() - file.pos())
            return pcdFailure(error, "Truncated PCD binary points.");
        file.seek(file.pos() + pointCount * recordSize);
        if (!file.read(1).isEmpty())
            return pcdFailure(error,
                              "Unexpected data after declared PCD points.");
        file.seek(dataStart);
    }

    int x = -1, y = -1, z = -1, intensity = -1, color = -1;
    for (int i = 0; i < fields.size(); ++i) {
        const QByteArray& name = fields[i].name;
        if (name == "x")
            x = i;
        else if (name == "y")
            y = i;
        else if (name == "z")
            z = i;
        else if (name == "intensity")
            intensity = i;
        else if (name == "rgb" || (name == "rgba" && color < 0))
            color = i;
    }
    const auto nonscalar = [&](int index) {
        return index >= 0 && fields[index].count != 1;
    };
    if (x < 0 || y < 0 || z < 0 || nonscalar(x) || nonscalar(y) || nonscalar(z))
        return pcdFailure(error,
                          "PCD points require scalar x, y, and z fields.");
    if (nonscalar(intensity))
        return pcdFailure(error, "PCD intensity must be a scalar field.");
    if (nonscalar(color)) {
        *error = QStringLiteral("PCD ") +
                 QString::fromLatin1(fields[color].name) +
                 QStringLiteral(" must be a scalar field.");
        return false;
    }

    // Offset of a field: its first token in an ASCII row, its bytes in a
    // binary record, or its column in the decompressed field-major buffer.
    const auto tokenOffset = [&](int index) {
        qint64 offset = 0;
        for (int i = 0; i < index; ++i) offset += fields[i].count;
        return int(offset);
    };
    const auto recordOffset = [&](int index) {
        qint64 offset = 0;
        for (int i = 0; i < index; ++i)
            offset += qint64(fields[i].size) * fields[i].count;
        return int(offset);
    };
    const auto bufferOffset = [&](int index) {
        qint64 offset = 0;
        for (int i = 0; i < index; ++i)
            offset += qint64(fields[i].size) * fields[i].count * pointCount;
        return offset;
    };
    const int tx = tokenOffset(x), ty = tokenOffset(y), tz = tokenOffset(z),
              ti = intensity >= 0 ? tokenOffset(intensity) : 0,
              tc = color >= 0 ? tokenOffset(color) : 0;
    const int rx = recordOffset(x), ry = recordOffset(y), rz = recordOffset(z),
              ri = intensity >= 0 ? recordOffset(intensity) : 0,
              rc = color >= 0 ? recordOffset(color) : 0;
    const qint64 bx = bufferOffset(x), by = bufferOffset(y),
                 bz = bufferOffset(z),
                 bi = intensity >= 0 ? bufferOffset(intensity) : 0,
                 bc = color >= 0 ? bufferOffset(color) : 0;
    frame->hasIntensity = intensity >= 0;
    frame->points.reserve(int(pointCount));
    if (color >= 0) frame->rgb.reserve(int(pointCount));
    QVector<uchar> record(int(recordSize), uchar(0));
    for (qint64 row = 0; row < pointCount; ++row) {
        if (!(row % 1024) && loadCancelled(cancelled, error)) return false;
        QList<QByteArray> tokens;
        if (ascii) {
            // The validated section contains exactly pointCount data rows;
            // blank lines between them carry no tokens.
            for (QByteArray line = file.readLine();; line = file.readLine()) {
                tokens = line.simplified().split(' ');
                if (line.isEmpty() ||
                    !(tokens.size() == 1 && tokens.first().isEmpty()))
                    break;
            }
        } else if (!compressed &&
                   file.read(reinterpret_cast<char*>(record.data()),
                             int(recordSize)) != recordSize)
            return pcdFailure(error, "Truncated PCD binary points.");
        const auto value = [&](int index, int token, int recordByte,
                               qint64 bufferByte) {
            double result = 0;
            if (index < 0) return result;
            if (ascii)
                result = tokens[token].toDouble();
            else if (compressed)
                pcdScalar(reinterpret_cast<const uchar*>(raw.constData()) +
                                  bufferByte + row * fields[index].size,
                          fields[index], &result);
            else
                pcdScalar(record.constData() + recordByte, fields[index],
                          &result);
            return result;
        };
        const float fx = float(value(x, tx, rx, bx)),
                    fy = float(value(y, ty, ry, by)),
                    fz = float(value(z, tz, rz, bz));
        frame->points.append(
                QVector4D(fx, fy, fz, float(value(intensity, ti, ri, bi))));
        if (color >= 0) {
            // Upstream _pcd_rgb: a float field is viewed as its float32 bits.
            const double packed = value(color, tc, rc, bc);
            quint32 bits;
            if (fields[color].type == 'F') {
                const float number = float(packed);
                std::memcpy(&bits, &number, 4);
            } else
                bits = quint32(qint64(packed));
            frame->rgb.append(QColor(int((bits >> 16) & 0xFF),
                                     int((bits >> 8) & 0xFF),
                                     int(bits & 0xFF)));
        }
    }
    return true;
}

// Upstream save_labels: the point count is read again from the source file,
// not taken from the loaded frame, so labels are never stored for a point
// cloud that changed since it was loaded.
bool pointCloudSourcePointCount(const QString& path,
                                qint64* count,
                                QString* error) {
    const QString suffix = QFileInfo(path).suffix().toLower();
    if (suffix != QStringLiteral("bin") && suffix != QStringLiteral("ply") &&
        suffix != QStringLiteral("pcd"))
        return pointCloudClassFailure(
                error, path + ": unsupported point cloud format.");
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return pointCloudClassFailure(error, path + ": " + file.errorString());
    if (suffix == QStringLiteral("bin")) {
        if (!file.size() || file.size() % 16)
            return pointCloudClassFailure(
                    error, path + ": invalid BIN point records.");
        *count = file.size() / 16;
        return true;
    }
    if (suffix == QStringLiteral("ply")) {
        QByteArray encoding;
        QVector<Element> elements;
        if (!readPlyHeader(file, &encoding, &elements, error, {})) return false;
        *count = plyElement(elements, "vertex")->count;
        return true;
    }
    QVector<PcdField> layout;
    QByteArray encoding;
    return readPcdHeader(file, &layout, count, &encoding, error, {});
}
}  // namespace

bool loadPointCloudFrame(const QString& path,
                         PointCloudFrame* frame,
                         QString* error,
                         const QString& labelPath,
                         const std::function<bool()>& cancelled,
                         bool outputFallback) {
    if (!frame || !error) return false;
    error->clear();
    if (loadCancelled(cancelled, error)) return false;
    PointCloudFrame loaded;
    loaded.path = QFileInfo(path).absoluteFilePath();
    // Upstream load_frame: every parser error names the point cloud file.
    const auto fail = [&](const QString& message) {
        *error = loaded.path + ": " + message;
        return false;
    };
    const QString suffix = QFileInfo(path).suffix().toLower();
    if (suffix != QStringLiteral("bin") && suffix != QStringLiteral("ply") &&
        suffix != QStringLiteral("pcd"))
        return fail(QStringLiteral(
                "supported point cloud formats are BIN, PLY, and PCD."));
    QFile file(loaded.path);
    PointCloudFileSnapshot sourceSnapshot;
    if (!openPointCloudFile(loaded.path, &file, &sourceSnapshot, error))
        return fail(*error);
    if (suffix == QStringLiteral("bin")) {
        if (!file.size() || file.size() % 16)
            return fail(QStringLiteral(
                    "BIN must contain nonempty 16-byte XYZI records."));
        if (file.size() / 16 > std::numeric_limits<int>::max())
            return fail(QStringLiteral("Incomplete BIN point records."));
        loaded.points.reserve(int(file.size() / 16));
        while (!file.atEnd()) {
            if (loadCancelled(cancelled, error)) return false;
            // O(N), bounded 64 KiB staging instead of one allocation/read per
            // point.
            const QByteArray block = file.read(65536);
            if (block.isEmpty() || block.size() % 16)
                return fail(QStringLiteral("Incomplete BIN point records."));
            for (int offset = 0; offset < block.size(); offset += 16) {
                float values[4];
                for (int k = 0; k < 4; ++k) {
                    const quint32 bits = qFromLittleEndian<quint32>(
                            reinterpret_cast<const uchar*>(block.constData() +
                                                           offset + k * 4));
                    std::memcpy(&values[k], &bits, 4);
                }
                loaded.points.append(
                        QVector4D(values[0], values[1], values[2], values[3]));
            }
        }
    } else if (suffix == QStringLiteral("ply")) {
        if (!readPly(file, &loaded, error, cancelled)) return fail(*error);
    } else {
        if (!readPcd(file, &loaded, error, cancelled)) return fail(*error);
    }
    // Upstream _check_unchanged: the frame is accepted only if neither the
    // open file nor its path changed while the points were read.
    if (loadCancelled(cancelled, error)) return false;
    if (pointCloudFileChanged(file, sourceSnapshot))
        return fail(
                QStringLiteral("file changed during loading; retry loading."));
    // Upstream load_frame: nonfinite coordinates reject the frame with the
    // count and the first indices instead of dropping the points.
    QStringList indices;
    int invalid = 0, nonfiniteIntensity = 0;
    for (int i = 0; i < loaded.points.size(); ++i) {
        if ((i % 1024 == 0) && loadCancelled(cancelled, error)) return false;
        const QVector4D point = loaded.points[i];
        if (!std::isfinite(point.x()) || !std::isfinite(point.y()) ||
            !std::isfinite(point.z())) {
            ++invalid;
            if (indices.size() < 10) indices.append(QString::number(i));
        }
        if (!std::isfinite(point.w())) ++nonfiniteIntensity;
    }
    if (invalid)
        return fail(QStringLiteral(
                            "%1 points have invalid coordinates; first point "
                            "indices: [%2].")
                            .arg(invalid)
                            .arg(indices.join(QStringLiteral(", "))));
    if (nonfiniteIntensity)
        loaded.warnings.append(
                QStringLiteral("%1 points have nonfinite intensity; only "
                               "display colors use a fallback.")
                        .arg(nonfiniteIntensity));
    if (!loaded.hasIntensity)
        loaded.warnings.append(
                QStringLiteral("%1 has no intensity; intensity coloring is "
                               "unavailable.")
                        .arg(suffix == QStringLiteral("ply") ? "PLY" : "PCD"));
    const QFileInfo source(loaded.path);
    // Upstream label_candidates: Path.parent is lexical, so the label folder
    // of a velodyne scan is reported without a ".." segment.
    const QDir base =
            source.dir().dirName() == QStringLiteral("velodyne")
                    ? QDir(QDir::cleanPath(source.dir().absolutePath() +
                                           QStringLiteral("/..")))
                    : source.dir();
    const QString direct = source.dir().filePath(source.completeBaseName() +
                                                 QStringLiteral(".label"));
    const QString sibling =
            base.filePath(QStringLiteral("labels/") +
                          source.completeBaseName() + QStringLiteral(".label"));
    // Upstream label_candidates is consulted without an explicit path, and
    // again when the absent output label falls back to the source labels.
    const bool discover = labelPath.isEmpty() || outputFallback;
    bool directPresent = false, siblingPresent = false, explicitPresent = false;
    const bool present =
            discover ? pointCloudLabelPresent(direct, &directPresent, error) &&
                               pointCloudLabelPresent(sibling, &siblingPresent,
                                                      error)
                     : pointCloudLabelPresent(labelPath, &explicitPresent,
                                              error);
    if (!present) return false;
    const auto firstSource = [&] {
        return directPresent ? direct : siblingPresent ? sibling : direct;
    };
    // The file the labels are read from: the first present source label, or
    // the explicit path.
    const QString readPath =
            labelPath.isEmpty() || outputFallback ? firstSource() : labelPath;
    const bool readPresent =
            discover ? (directPresent || siblingPresent) : explicitPresent;
    // An output fallback keeps the output path as the unsaved target, but the
    // labels still come from the source file that was found.
    loaded.labelPath = labelPath.isEmpty() ? readPath : labelPath;
    loaded.labels.fill(0, loaded.points.size());
    loaded.labelExists = outputFallback ? false : readPresent;
    if (readPresent) {
        QFile labels(readPath);
        PointCloudFileSnapshot labelSnapshot;
        if (!openPointCloudFile(readPath, &labels, &labelSnapshot, error)) {
            *error = readPath + ": " + *error;
            return false;
        }
        // Upstream compares the label size through fstat before reading.
        const qint64 expected = qint64(loaded.points.size()) * 4;
        if (labels.size() != expected)
            return fail(QStringLiteral("%1: expected %2 labels (%3 bytes), "
                                       "found %4 bytes.")
                                .arg(readPath)
                                .arg(loaded.points.size())
                                .arg(expected)
                                .arg(labels.size()));
        for (int i = 0; i < loaded.labels.size(); ++i) {
            if ((i % 1024 == 0) && loadCancelled(cancelled, error))
                return false;
            char raw[4];
            if (labels.read(raw, 4) != 4) {
                *error = readPath + ": " + labels.errorString();
                return false;
            }
            loaded.labels[i] = qFromLittleEndian<quint32>(
                    reinterpret_cast<const uchar*>(raw));
        }
        if (loadCancelled(cancelled, error)) return false;
        if (pointCloudFileChanged(labels, labelSnapshot))
            return fail(readPath +
                        ": file changed during loading; retry loading.");
    }
    // Upstream load_frame: an unlabeled point (class 0) that still carries an
    // instance ID keeps its label, but the loader reports it.
    int special = 0;
    for (quint32 label : loaded.labels)
        if ((label & 0xFFFF) == 0 && (label >> 16) != 0) ++special;
    if (special)
        loaded.warnings.append(
                QStringLiteral("%1 unlabeled points have nonzero instance "
                               "IDs; original labels are preserved.")
                        .arg(special));
    loaded.cuboidPath = pointCloudCuboidPath(loaded.labelPath);
    const QStringList candidates{loaded.cuboidPath,
                                 pointCloudCuboidPath(direct),
                                 pointCloudCuboidPath(sibling)};
    loaded.cuboidExists = pointCloudPathPresent(loaded.cuboidPath);
    for (const auto& candidate : candidates) {
        if (loadCancelled(cancelled, error)) return false;
        if (!pointCloudPathPresent(candidate)) continue;
        QString message;
        // load_cuboids reports its own path.
        if (!loadPointCloudCuboids(candidate, loaded.path, &loaded.cuboids,
                                   &message))
            return fail(candidate + ": " + message);
        break;
    }
    if (loadCancelled(cancelled, error)) return false;
    *frame = std::move(loaded);
    return true;
}

bool pointCloudSameFile(const QString& left, const QString& right) {
    if (QFileInfo(left).absoluteFilePath() ==
        QFileInfo(right).absoluteFilePath())
        return true;
    // Upstream samefile: a hard link of the point cloud is still the source.
    std::error_code failure;
    return std::filesystem::equivalent(
            std::filesystem::path(QFile::encodeName(left).toStdString()),
            std::filesystem::path(QFile::encodeName(right).toStdString()),
            failure);
}

bool savePointCloudLabels(const PointCloudFrame& frame,
                          QString* error,
                          const QString& outputPath) {
    if (!error) return false;
    error->clear();
    const QString path = outputPath.isEmpty() ? frame.labelPath : outputPath;
    const auto reject = [&](const QString& message) {
        *error = path + ": " + message;
        return false;
    };
    if (QFileInfo(path).suffix().compare(QStringLiteral("label"),
                                         Qt::CaseInsensitive) != 0)
        return reject(
                QStringLiteral("label output must use the .label extension."));
    if (pointCloudSameFile(path, frame.path))
        return reject(QStringLiteral(
                "labels cannot overwrite the source point cloud."));
    // Upstream save_labels: the count comes from the source file on disk.
    qint64 count = 0;
    if (!pointCloudSourcePointCount(frame.path, &count, error)) return false;
    if (frame.labels.size() != count)
        return reject(QStringLiteral("%1 labels do not match %2 points.")
                              .arg(frame.labels.size())
                              .arg(count));
    // Upstream _atomic_write creates the destination directory first.
    if (!QDir().mkpath(QFileInfo(path).absolutePath()))
        return reject(QStringLiteral("Cannot create the label directory."));
    QSaveFile output(path);
    if (!output.open(QIODevice::WriteOnly)) {
        *error = output.errorString();
        return false;
    }
    for (quint32 label : frame.labels) {
        char raw[4];
        qToLittleEndian<quint32>(label, reinterpret_cast<uchar*>(raw));
        if (output.write(raw, 4) != 4) {
            *error = output.errorString();
            return false;
        }
    }
    if (!output.commit()) {
        *error = output.errorString();
        return false;
    }
    return true;
}

// Upstream io.py _natural_key: each run of digits of the casefolded name
// compares by value; the name breaks ties.
QVector<QPair<bool, QString>> pointCloudNaturalKey(const QString& name) {
    QVector<QPair<bool, QString>> key;
    const QString folded = name.toCaseFolded();
    static const QRegularExpression digits(QStringLiteral("(\\d+)"));
    auto matches = digits.globalMatch(folded);
    if (!matches.hasNext()) return {{false, folded}};
    int position = 0;
    while (matches.hasNext()) {
        const auto match = matches.next();
        key.append({false,
                    folded.mid(position, match.capturedStart() - position)});
        key.append({true, match.captured(1)});
        position = match.capturedEnd();
    }
    key.append({false, folded.mid(position)});
    return key;
}

bool pointCloudNaturalLess(const QString& left, const QString& right) {
    const auto a = pointCloudNaturalKey(left);
    const auto b = pointCloudNaturalKey(right);
    for (int i = 0; i < qMin(a.size(), b.size()); ++i) {
        if (a[i].first != b[i].first) return !a[i].first;
        if (a[i].second == b[i].second) continue;
        if (a[i].first) {
            // int('02') == int('2'): leading zeros never order by length.
            const auto value = [](const QString& digits) {
                int start = 0;
                while (start + 1 < digits.size() &&
                       digits.at(start) == QLatin1Char('0'))
                    ++start;
                return digits.mid(start);
            };
            const QString left = value(a[i].second);
            const QString right = value(b[i].second);
            if (left.size() != right.size()) return left.size() < right.size();
            if (left != right) return left < right;
            continue;
        }
        return a[i].second < b[i].second;
    }
    if (a.size() != b.size()) return a.size() < b.size();
    return left < right;
}

QStringList pointCloudDiscoverFrames(const QString& directory, QString* error) {
    QDir dir(directory);
    if (!dir.exists()) {
        if (error) *error = directory + ": select a point cloud directory.";
        return {};
    }
    if (QDir(dir.filePath(QStringLiteral("velodyne"))).exists()) {
        dir.cd(QStringLiteral("velodyne"));
    }
    QStringList frames;
    // Hidden files are listed like pathlib.iterdir() does upstream.
    for (const QFileInfo& entry :
         dir.entryInfoList(QDir::Files | QDir::Hidden, QDir::Name)) {
        const QString suffix = entry.suffix().toLower();
        if (suffix == "bin" || suffix == "ply" || suffix == "pcd")
            frames.append(entry.fileName());
    }
    std::stable_sort(frames.begin(), frames.end(), pointCloudNaturalLess);
    QStringList paths;
    for (const QString& name : frames) paths.append(dir.filePath(name));
    if (paths.isEmpty() && error)
        *error = dir.path() + ": no BIN, PLY, or PCD point cloud files found.";
    return paths;
}

void PointCloudDocument::setFrame(PointCloudFrame frame) {
    m_frame = std::move(frame);
    m_baseline = m_frame.labels;
    m_cuboidBaseline = m_frame.cuboids;
    m_undo.clear();
    m_redo.clear();
    m_dirty = false;
    m_revision = 0;
    m_lastChanged.clear();
}

void PointCloudDocument::markSaved() {
    m_baseline = m_frame.labels;
    m_dirty = false;
}

bool PointCloudDocument::instanceLocked(quint32 label) const {
    return m_lockedClasses.contains(quint16(label & 0xffffu)) ||
           m_lockedInstances.contains(label);
}

bool PointCloudDocument::touchesLocked(const Edit& edit) const {
    for (int i = 0; i < edit.indices.size(); ++i)
        if (instanceLocked(edit.before[i]) || instanceLocked(edit.after[i]))
            return true;
    return false;
}

bool PointCloudDocument::assign(const QVector<int>& indices,
                                quint16 semantic,
                                quint16 instance) {
    return commit(indices, quint32(semantic) | (quint32(instance) << 16),
                  nullptr);
}

bool PointCloudDocument::requireInstance(quint16 semantic,
                                         quint16 instance,
                                         QString* error) const {
    if (!instance) {
        if (error)
            *error =
                    QStringLiteral("ID is outside the supported 16-bit range.");
        return false;
    }
    const quint32 packed = (quint32(instance) << 16) | semantic;
    for (quint32 label : m_frame.labels)
        if (label == packed) return true;
    if (error)
        *error = QStringLiteral("The selected instance no longer exists.");
    return false;
}

bool PointCloudDocument::commit(const QVector<int>& indices,
                                quint32 value,
                                QString* error) {
    Edit edit;
    for (int index : indices) {
        if (index < 0 || index >= m_frame.labels.size()) {
            if (error)
                *error = QStringLiteral(
                        "Point index is outside the current frame.");
            return false;
        }
        // A point that already carries the value, or a repeated index, is
        // not part of the edit.
        if (m_frame.labels[index] == value) continue;
        edit.indices.append(index);
        edit.before.append(m_frame.labels[index]);
        edit.after.append(value);
    }
    if (edit.indices.isEmpty()) return false;
    if (touchesLocked(edit)) {
        if (error)
            *error = QStringLiteral(
                    "Unlock the class or instance before editing its points.");
        return false;
    }
    apply(edit, true);
    push(std::move(edit));
    return true;
}

void PointCloudDocument::push(Edit edit) {
    m_undo.append(std::move(edit));
    if (m_undo.size() > 50) m_undo.removeFirst();
    m_redo.clear();
}

bool PointCloudDocument::operate(const QVector<int>& indices,
                                 quint16 semantic,
                                 quint16 instance,
                                 Operation operation,
                                 QString* error) {
    if (error) error->clear();
    // Upstream validates the class of a new instance and the target instance
    // of the other instance operations before it looks at the points.
    if (operation == CreateInstance && !semantic) {
        if (error)
            *error =
                    QStringLiteral("ID is outside the supported 16-bit range.");
        return false;
    }
    if (operation != AssignSemantic && operation != CreateInstance &&
        !requireInstance(semantic, instance, error))
        return false;
    if (operation == AddToInstance && !semantic) {
        if (error)
            *error = QStringLiteral(
                    "Unlabeled points cannot acquire an instance.");
        return false;
    }
    QSet<int> seen;
    QVector<int> selected;
    for (int index : indices) {
        if (index < 0 || index >= m_frame.labels.size()) {
            if (error)
                *error = QStringLiteral(
                        "Point index is outside the current frame.");
            return false;
        }
        if (!seen.contains(index)) {
            seen.insert(index);
            selected.append(index);
        }
    }
    const quint32 source = (quint32(instance) << 16) | semantic;
    // Only the points of the operation take the new label: every selected
    // point for an assignment, the points of the class for a new instance or
    // an addition, and the members of the target instance for a removal or a
    // split.
    QVector<int> targets;
    for (int index : selected) {
        const quint32 label = m_frame.labels[index];
        const bool member = label == source;
        if (operation == AssignSemantic ||
            ((operation == CreateInstance || operation == AddToInstance) &&
             (label & 0xffffu) == semantic) ||
            ((operation == RemoveFromInstance || operation == SplitInstance) &&
             member))
            targets.append(index);
    }
    if (operation == CreateInstance && targets.isEmpty()) {
        if (error)
            *error = QStringLiteral(
                    "Select at least one point of the target class.");
        return false;
    }
    if (operation == SplitInstance) {
        int total = 0;
        for (quint32 label : m_frame.labels) total += label == source;
        if (targets.isEmpty() || targets.size() == total) {
            if (error)
                *error = QStringLiteral(
                        "Split requires a nonempty proper subset of an "
                        "instance.");
            return false;
        }
    }
    quint32 value = semantic;
    if (operation == AddToInstance) value = source;
    if (operation == CreateInstance || operation == SplitInstance) {
        // Upstream _allocate_instance: the lowest instance ID the class does
        // not use yet.
        QSet<quint16> used;
        for (quint32 label : m_frame.labels)
            if ((label & 0xffffu) == semantic && (label >> 16))
                used.insert(quint16(label >> 16));
        quint16 allocated = 0;
        for (quint32 candidate = 1; candidate <= 65535 && !allocated;
             ++candidate)
            if (!used.contains(quint16(candidate)))
                allocated = quint16(candidate);
        if (!allocated) {
            if (error)
                *error = QStringLiteral(
                        "No instance IDs remain for this class (range "
                        "1-65535).");
            return false;
        }
        value = (quint32(allocated) << 16) | semantic;
    }
    return commit(targets, value, error);
}

bool PointCloudDocument::deleteInstance(quint16 semantic,
                                        quint16 instance,
                                        QString* error) {
    if (error) error->clear();
    if (!requireInstance(semantic, instance, error)) return false;
    const quint32 packed = (quint32(instance) << 16) | semantic;
    QVector<int> members;
    for (int i = 0; i < m_frame.labels.size(); ++i)
        if (m_frame.labels[i] == packed) members.append(i);
    return commit(members, semantic, error);
}

bool PointCloudDocument::mergeInstances(
        quint16 semantic,
        quint16 instance,
        const QVector<QPair<quint16, quint16>>& sources,
        QString* error) {
    if (error) error->clear();
    if (!requireInstance(semantic, instance, error)) return false;
    if (!semantic) {
        if (error)
            *error = QStringLiteral(
                    "Unlabeled instances must be cleared or assigned a class.");
        return false;
    }
    const quint32 target = (quint32(instance) << 16) | semantic;
    QSet<quint32> merged;
    for (const auto& source : sources) {
        if (!requireInstance(source.first, source.second, error)) return false;
        if (source.first != semantic) {
            if (error)
                *error = QStringLiteral(
                        "Only instances of the same class can be merged.");
            return false;
        }
        const quint32 packed = (quint32(source.second) << 16) | source.first;
        if (packed != target) merged.insert(packed);
    }
    if (merged.isEmpty()) {
        if (error)
            *error = QStringLiteral(
                    "Select at least two distinct instances to merge.");
        return false;
    }
    QVector<int> members;
    for (int i = 0; i < m_frame.labels.size(); ++i)
        if (merged.contains(m_frame.labels[i])) members.append(i);
    return commit(members, target, error);
}

void PointCloudDocument::apply(const Edit& edit, bool forward) {
    if (edit.cuboids) {
        m_frame.cuboids = forward ? edit.boxesAfter : edit.boxesBefore;
        return;
    }
    for (int i = 0; i < edit.indices.size(); ++i)
        m_frame.labels[edit.indices[i]] =
                forward ? edit.after[i] : edit.before[i];
    ++m_revision;
    m_lastChanged = edit.indices;
    // O(k log k): upstream revisions expose a sorted, unique index set.
    std::sort(m_lastChanged.begin(), m_lastChanged.end());
    m_lastChanged.erase(std::unique(m_lastChanged.begin(), m_lastChanged.end()),
                        m_lastChanged.end());
    m_dirty = m_frame.labels != m_baseline;
    // Upstream _apply_edit: an instance lock ends when the instance is gone.
    if (!m_lockedInstances.isEmpty()) {
        QSet<quint32> existing;
        for (quint32 label : m_frame.labels)
            if (label >> 16) existing.insert(label);
        m_lockedInstances.intersect(existing);
    }
}

int PointCloudDocument::nextCuboidId() const {
    QSet<int> used;
    for (const auto& box : m_frame.cuboids) used.insert(box.id);
    for (int id = 1; id <= 65535; ++id)
        if (!used.contains(id)) return id;
    return 0;
}

bool PointCloudDocument::commitCuboids(const QVector<PointCloudCuboid>& boxes) {
    if (boxes == m_frame.cuboids) return false;
    Edit edit;
    edit.cuboids = true;
    edit.boxesBefore = m_frame.cuboids;
    edit.boxesAfter = boxes;
    apply(edit, true);
    push(std::move(edit));
    return true;
}

bool PointCloudDocument::setCuboid(const PointCloudCuboid& box,
                                   QString* error) {
    if (error) error->clear();
    if (!box.valid(error)) return false;
    auto boxes = m_frame.cuboids;
    for (auto& existing : boxes) {
        if (existing.id != box.id) continue;
        auto lockedBox = box;
        lockedBox.locked = true;
        if (existing.locked && lockedBox != existing) {
            if (error)
                *error = QStringLiteral("Unlock the cuboid before editing it.");
            return false;
        }
        existing = box;
        return commitCuboids(boxes);
    }
    boxes.append(box);
    return commitCuboids(boxes);
}

bool PointCloudDocument::deleteCuboid(int id, QString* error) {
    if (error) error->clear();
    auto boxes = m_frame.cuboids;
    for (int i = 0; i < boxes.size(); ++i) {
        if (boxes[i].id != id) continue;
        if (boxes[i].locked) {
            if (error)
                *error =
                        QStringLiteral("Unlock the cuboid before deleting it.");
            return false;
        }
        boxes.removeAt(i);
        return commitCuboids(boxes);
    }
    return false;
}

bool PointCloudDocument::replaceCuboids(const QVector<PointCloudCuboid>& boxes,
                                        QString* error) {
    if (error) error->clear();
    QSet<int> ids;
    for (const auto& box : boxes) {
        if (!box.valid(error)) return false;
        if (ids.contains(box.id)) {
            if (error) *error = QStringLiteral("Duplicate cuboid IDs.");
            return false;
        }
        ids.insert(box.id);
    }
    if (boxes != m_frame.cuboids) commitCuboids(boxes);
    return true;
}

void PointCloudDocument::markCuboidsSaved(const QString& path) {
    m_frame.cuboidPath = path;
    m_frame.cuboidExists = true;
    m_cuboidBaseline = m_frame.cuboids;
}

bool PointCloudDocument::undo() {
    if (m_undo.isEmpty()) return false;
    Edit edit = m_undo.takeLast();
    apply(edit, false);
    m_redo.append(std::move(edit));
    return true;
}

bool PointCloudDocument::redo() {
    if (m_redo.isEmpty()) return false;
    Edit edit = m_redo.takeLast();
    apply(edit, true);
    m_undo.append(std::move(edit));
    return true;
}

QColor pointCloudIdColor(quint32 id) {
    if (!id) return QColor(145, 151, 158);
    return QColor::fromHsv(int((id * 137) % 360), 170, 230);
}

bool loadPointCloudClassSection(const QJsonValue& value,
                                bool detection,
                                QVector<PointCloudTaskClass>* classes,
                                QString* error) {
    if (!value.isArray())
        return pointCloudClassFailure(
                error, QStringLiteral("%1 requires a classes array.")
                               .arg(detection ? "detection" : "segmentation"));
    classes->clear();
    QSet<int> usedIds;
    for (const auto& entry : value.toArray()) {
        const auto object = entry.toObject();
        if (!entry.isObject() || !object.contains(QStringLiteral("id")) ||
            !object.contains(QStringLiteral("name")) ||
            !object.contains(QStringLiteral("color")))
            return pointCloudClassFailure(
                    error, QStringLiteral("Class entries require id, name and "
                                          "color fields."));
        // Upstream _validate_classes: the id, then its duplicates, then the
        // name and the color of the entry are checked in this order.
        const QJsonValue idValue = object.value(QStringLiteral("id"));
        const double id = idValue.toDouble();
        if (idValue.type() != QJsonValue::Double || std::floor(id) != id)
            return pointCloudClassFailure(
                    error, QStringLiteral("IDs must be integers."));
        if (id < 0 || id > 65535)
            return pointCloudClassFailure(
                    error,
                    QStringLiteral(
                            "ID is outside the supported 16-bit range."));
        if (usedIds.contains(int(id)))
            return pointCloudClassFailure(
                    error,
                    QStringLiteral("Duplicate class ID: %1.").arg(int(id)));
        PointCloudTaskClass definition;
        definition.id = int(id);
        definition.name =
                object.value(QStringLiteral("name")).toString().trimmed();
        definition.color =
                QColor(object.value(QStringLiteral("color")).toString());
        if (definition.name.isEmpty())
            return pointCloudClassFailure(
                    error, QStringLiteral("Class %1: name must not be empty.")
                                   .arg(int(id)));
        if (!QRegularExpression(QStringLiteral("^#[0-9a-fA-F]{6}$"))
                     .match(object.value(QStringLiteral("color")).toString())
                     .hasMatch())
            return pointCloudClassFailure(
                    error, QStringLiteral("Class %1: color must be #RRGGBB.")
                                   .arg(int(id)));
        usedIds.insert(definition.id);
        classes->append(definition);
    }
    if (detection && usedIds.contains(0))
        return pointCloudClassFailure(
                error,
                QStringLiteral("Detection class IDs must be in 1-65535."));
    return detection || usedIds.contains(0) ||
           pointCloudClassFailure(error,
                                  QStringLiteral("Class configuration must "
                                                 "include ID 0 (unlabeled)."));
}

bool loadPointCloudClassSection(const QJsonValue& value,
                                bool detection,
                                QMap<quint16, QString>* names,
                                QMap<quint16, QColor>* colors,
                                QString* error) {
    QVector<PointCloudTaskClass> classes;
    if (!loadPointCloudClassSection(value, detection, &classes, error))
        return false;
    names->clear();
    colors->clear();
    for (const auto& definition : classes) {
        names->insert(quint16(definition.id), definition.name);
        colors->insert(quint16(definition.id), definition.color);
    }
    return true;
}

QJsonObject pointCloudClassSection(
        const QVector<PointCloudTaskClass>& classes) {
    QJsonArray entries;
    for (const auto& definition : classes)
        entries.append(QJsonObject{
                {QStringLiteral("id"), definition.id},
                {QStringLiteral("name"), definition.name},
                {QStringLiteral("color"), definition.color.name().toUpper()}});
    return QJsonObject{{QStringLiteral("classes"), entries}};
}

QJsonObject pointCloudClassSection(const QMap<quint16, QString>& names,
                                   const QMap<quint16, QColor>& colors) {
    QVector<PointCloudTaskClass> classes;
    for (auto it = names.cbegin(); it != names.cend(); ++it)
        classes.append({int(it.key()), it.value(),
                        colors.value(it.key(), pointCloudIdColor(it.key()))});
    return pointCloudClassSection(classes);
}

PointCloudClassRead readPointCloudClassConfig(
        const QString& path,
        bool detection,
        QVector<PointCloudTaskClass>* classes,
        QString* error) {
    // Every error of upstream load_classes names the file and leaves no
    // partial result.
    const auto failed = [&](const QString& message) {
        if (classes) classes->clear();
        pointCloudClassFailure(error, path + QStringLiteral(": ") + message);
        return PointCloudClassRead::Failed;
    };
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return failed(file.errorString());
    QJsonParseError parseError;
    const QByteArray text = file.readAll();
    const QJsonDocument document = QJsonDocument::fromJson(text, &parseError);
    const QJsonObject root = document.object();
    // Upstream load_classes: type(version) is int and version == 1.
    const QJsonValue version = root.value(QStringLiteral("version"));
    if (parseError.error != QJsonParseError::NoError || !document.isObject() ||
        !version.isDouble() ||
        std::floor(version.toDouble(-1)) != version.toDouble(-1) ||
        version.toInt(-1) != 1)
        return failed(
                QStringLiteral("Class configuration requires version 1."));
    // QJson stores every number as a double, so an id written as 0.0 could
    // not be told from 0. Its integer literal is checked in the text.
    static const QRegularExpression idLiteral(
            QStringLiteral("\"id\"\\s*:\\s*([^,}\\]\\s]+)"));
    static const QRegularExpression integer(
            QRegularExpression::anchoredPattern(QStringLiteral("-?[0-9]+")));
    auto literal = idLiteral.globalMatch(QString::fromUtf8(text));
    while (literal.hasNext())
        if (!integer.match(literal.next().captured(1)).hasMatch())
            return failed(QStringLiteral("IDs must be integers."));
    // Upstream validates every task section of the file; only the requested
    // one is returned, and nothing is stored when any section is invalid.
    bool requested = false;
    for (const char* name : {"detection", "segmentation"}) {
        if (!root.contains(QLatin1String(name))) continue;
        const bool sectionDetection = std::strcmp(name, "detection") == 0;
        const QJsonValue sectionClasses =
                root.value(QLatin1String(name))
                        .toObject()
                        .value(QStringLiteral("classes"));
        QVector<PointCloudTaskClass> section;
        if (!loadPointCloudClassSection(sectionClasses, sectionDetection,
                                        &section, error))
            return failed(*error);
        if (sectionDetection != detection) continue;
        *classes = std::move(section);
        requested = true;
    }
    if (!requested) return PointCloudClassRead::NoTaskSection;
    return PointCloudClassRead::Loaded;
}

bool savePointCloudClassConfig(const QString& path,
                               bool detection,
                               const QVector<PointCloudTaskClass>& classes,
                               QString* error) {
    // Upstream save_classes: the extension is checked before anything else.
    if (QFileInfo(path).suffix().compare(QStringLiteral("json"),
                                         Qt::CaseInsensitive) != 0)
        return pointCloudClassFailure(
                error, path + QStringLiteral(": class configuration must use "
                                             "the .json extension."));
    const QJsonObject section = pointCloudClassSection(classes);
    QVector<PointCloudTaskClass> validated;
    // The written entries pass the same reader the file is loaded with.
    if (!loadPointCloudClassSection(section.value(QStringLiteral("classes")),
                                    detection, &validated, error))
        return false;
    const QString task = detection ? QStringLiteral("detection")
                                   : QStringLiteral("segmentation");
    if (!QDir().mkpath(QFileInfo(path).absolutePath()))
        return pointCloudClassFailure(
                error, path + QStringLiteral(": Cannot create the directory."));
    QSaveFile output(path);
    const QByteArray data =
            QJsonDocument(QJsonObject{{QStringLiteral("version"), 1},
                                      {task, section}})
                    .toJson(QJsonDocument::Indented);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(data) != data.size() || !output.commit())
        return pointCloudClassFailure(error, output.errorString());
    return true;
}
