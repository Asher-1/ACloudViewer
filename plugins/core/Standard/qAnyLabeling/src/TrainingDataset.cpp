// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "TrainingDataset.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QProcessEnvironment>
#include <QRegularExpression>
#include <QSaveFile>
#include <QTextStream>
#include <algorithm>
#include <random>

#include "AnnotationExporter.h"
#include "AnnotationYaml.h"

namespace {

QString sidecarPath(const QString& image, const QString& outputDir) {
    const QFileInfo info(image);
    const QString dir = outputDir.isEmpty() ? info.absolutePath() : outputDir;
    return QDir(dir).filePath(info.completeBaseName() +
                              QStringLiteral(".json"));
}

// Returns a null object when the sidecar is missing or unreadable, matching
// the upstream try/except that treats broken JSON as "no annotation".
QJsonObject readSidecar(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    const QJsonDocument parsed = QJsonDocument::fromJson(file.readAll());
    return parsed.isObject() ? parsed.object() : QJsonObject{};
}

bool hasValidFlag(const QJsonObject& document) {
    const QJsonObject flags =
            document.value(QStringLiteral("flags")).toObject();
    for (auto it = flags.begin(); it != flags.end(); ++it)
        if (it.value().toBool()) return true;
    return false;
}

QString firstValidFlag(const QJsonObject& document) {
    const QJsonObject flags =
            document.value(QStringLiteral("flags")).toObject();
    for (auto it = flags.begin(); it != flags.end(); ++it)
        if (it.value().toBool()) return it.key();
    return {};
}

bool hasValidShape(const QJsonObject& document, const QStringList& shapes) {
    for (const QJsonValue& value :
         document.value(QStringLiteral("shapes")).toArray()) {
        const QJsonObject shape = value.toObject();
        if (shapes.contains(
                    shape.value(QStringLiteral("shape_type")).toString()))
            return true;
    }
    return false;
}

AnnotationYamlNode yamlScalarNode(const QString& text) {
    AnnotationYamlNode node;
    node.type = AnnotationYamlNode::Scalar;
    node.scalar = text;
    return node;
}

// Replaces an existing mapping entry in place or appends it, mirroring
// data[key] = value on the upstream dict.
void setMappingValue(AnnotationYamlNode* mapping,
                     const QString& key,
                     const AnnotationYamlNode& value) {
    for (auto& entry : mapping->mapping) {
        if (entry.first == key) {
            entry.second = value;
            return;
        }
    }
    mapping->mapping.append({key, value});
}

QString mappingScalar(const AnnotationYamlNode& mapping, const QString& key) {
    for (const auto& entry : mapping.mapping)
        if (entry.first == key &&
            entry.second.type == AnnotationYamlNode::Scalar)
            return entry.second.scalar;
    return {};
}

const AnnotationYamlNode* mappingNode(const AnnotationYamlNode& mapping,
                                      const QString& key) {
    for (const auto& entry : mapping.mapping)
        if (entry.first == key) return &entry.second;
    return nullptr;
}

// os.symlink with a copy fallback. QFile::link creates a real symlink on
// Unix for absolute targets; on Windows it would create a .lnk shortcut,
// so images are copied there (upstream falls back to copy2 as well when
// the symlink privilege is missing). Upstream's copy2 overwrites an
// existing destination (e.g. a same-second timestamp rerun) while
// QFile::copy refuses it, so the stale entry is removed first.
bool linkOrCopyImage(const QString& source, const QString& destination) {
#ifdef Q_OS_UNIX
    if (QFile::link(source, destination)) return true;
#endif
    const QFileInfo destInfo(destination);
    if ((destInfo.exists() || destInfo.isSymLink()) &&
        !QFile::remove(destination))
        return false;
    return QFile::copy(source, destination);
}

QString wslUncRoot(const QString& dataFile) {
    const QString normalized =
            QString(dataFile).replace(QLatin1Char('\\'), QLatin1Char('/'));
    static const QRegularExpression pattern(
            QStringLiteral("^//(wsl(?:\\.localhost|\\$))/([^/]+)(?:/|$)"),
            QRegularExpression::CaseInsensitiveOption);
    const auto match = pattern.match(normalized);
    if (!match.hasMatch()) return {};
    return QStringLiteral("//%1/%2").arg(match.captured(1), match.captured(2));
}

QString mapWslAbsolutePath(const QString& path, const QString& wslRoot) {
    if (wslRoot.isEmpty() || !path.startsWith(QLatin1Char('/')) ||
        path.startsWith(QLatin1String("//")))
        return {};
    return wslRoot + path;
}

}  // namespace

namespace TrainingDataset {

QString expandUserEnvPath(const QString& value) {
    QString expanded = value.trimmed();
    if (expanded.startsWith(QLatin1Char('~')))
        expanded.replace(0, 1, QDir::homePath());
    const QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    static const QRegularExpression unixVar(
            QStringLiteral("\\$([A-Za-z_][A-Za-z0-9_]*)"));
    static const QRegularExpression winVar(QStringLiteral("%([^%]+)%"));
    for (const QRegularExpression* pattern : {&unixVar, &winVar}) {
        QString result;
        int last = 0;
        auto it = pattern->globalMatch(expanded);
        while (it.hasNext()) {
            const auto match = it.next();
            result += expanded.mid(last, match.capturedStart() - last);
            const QString name = match.captured(1);
            result += env.contains(name) ? env.value(name) : match.captured(0);
            last = match.capturedEnd();
        }
        result += expanded.mid(last);
        expanded = result;
    }
    return expanded;
}

QStringList taskTypes() {
    return {QStringLiteral("Classify"), QStringLiteral("Detect"),
            QStringLiteral("OBB"), QStringLiteral("Segment"),
            QStringLiteral("Pose")};
}

QStringList shapesForTask(const QString& task) {
    if (task == QLatin1String("Classify")) return {QStringLiteral("flags")};
    if (task == QLatin1String("Detect")) return {QStringLiteral("rectangle")};
    if (task == QLatin1String("OBB")) return {QStringLiteral("rotation")};
    if (task == QLatin1String("Segment")) return {QStringLiteral("polygon")};
    if (task == QLatin1String("Pose")) return {QStringLiteral("point")};
    return {};
}

QString labelModeForTask(const QString& task) {
    if (task == QLatin1String("Classify")) return QStringLiteral("classify");
    if (task == QLatin1String("OBB")) return QStringLiteral("obb");
    if (task == QLatin1String("Segment")) return QStringLiteral("seg");
    if (task == QLatin1String("Pose")) return QStringLiteral("pose");
    return QStringLiteral("hbb");
}

QStringList supportedShapes() {
    return {QStringLiteral("polygon"),  QStringLiteral("rectangle"),
            QStringLiteral("rotation"), QStringLiteral("quadrilateral"),
            QStringLiteral("point"),    QStringLiteral("line"),
            QStringLiteral("circle"),   QStringLiteral("linestrip"),
            QStringLiteral("cuboid")};
}

QString trainerRootDir(const QString& workDirectory) {
    return QDir(workDirectory)
            .filePath(QStringLiteral("xanylabeling_data/trainer/ultralytics"));
}

QString datasetsDir(const QString& workDirectory) {
    return QDir(trainerRootDir(workDirectory))
            .filePath(QStringLiteral("datasets"));
}

QString defaultProjectDir(const QString& workDirectory) {
    return QDir(trainerRootDir(workDirectory)).filePath(QStringLiteral("runs"));
}

QString settingsConfigPath(const QString& workDirectory) {
    return QDir(trainerRootDir(workDirectory))
            .filePath(QStringLiteral("settings.json"));
}

DataFileValidation validateDataFile(const QString& path) {
    DataFileValidation result;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        result.error = QObject::tr("Failed to parse data file: %1").arg(path);
        return result;
    }
    QByteArray content = file.readAll();
    if (content.startsWith("\xef\xbb\xbf")) content.remove(0, 3);
    const AnnotationYamlResult parsed =
            parseAnnotationYaml(QString::fromUtf8(content));
    if (!parsed.error.isEmpty() ||
        parsed.root.type != AnnotationYamlNode::Mapping) {
        result.error = QObject::tr("Failed to parse data file: %1").arg(path);
        return result;
    }
    for (const auto& entry : parsed.root.mapping) {
        if (entry.first != QLatin1String("names")) continue;
        if (entry.second.type == AnnotationYamlNode::Mapping) {
            for (const auto& name : entry.second.mapping)
                result.classNames.append(name.second.scalar);
        } else if (entry.second.type == AnnotationYamlNode::Sequence) {
            for (const AnnotationYamlNode& name : entry.second.sequence)
                result.classNames.append(name.scalar);
        }
    }
    if (result.classNames.isEmpty()) {
        result.error = QObject::tr(
                               "Data file must contain a non-empty 'names' "
                               "field: %1")
                               .arg(path);
        return result;
    }
    result.valid = true;
    return result;
}

QString resolvePreparedDataset(const QString& dataFile,
                               const QString& datasetsDirectory,
                               QString* error) {
    QFile file(dataFile);
    if (!file.open(QIODevice::ReadOnly)) {
        if (error)
            *error = QObject::tr("Failed to parse dataset YAML: %1")
                             .arg(dataFile);
        return {};
    }
    QByteArray content = file.readAll();
    if (content.startsWith("\xef\xbb\xbf")) content.remove(0, 3);
    const AnnotationYamlResult parsed =
            parseAnnotationYaml(QString::fromUtf8(content));
    if (!parsed.error.isEmpty() ||
        parsed.root.type != AnnotationYamlNode::Mapping) {
        if (error)
            *error = QObject::tr("Failed to parse dataset YAML: %1")
                             .arg(dataFile);
        return {};
    }
    AnnotationYamlNode root = parsed.root;
    QString datasetRoot =
            expandUserEnvPath(mappingScalar(root, QStringLiteral("path")));
    if (datasetRoot.isEmpty()) {
        if (error)
            *error = QObject::tr("Dataset YAML must define 'path': %1")
                             .arg(dataFile);
        return {};
    }
    const QString wslRoot = wslUncRoot(dataFile);
    bool normalized = false;
    if (!QDir::isAbsolutePath(datasetRoot))
        datasetRoot =
                QDir(QFileInfo(dataFile).absolutePath()).filePath(datasetRoot);
    if (!QFileInfo(datasetRoot).isDir()) {
        const QString mapped = mapWslAbsolutePath(datasetRoot, wslRoot);
        if (mapped.isEmpty() || !QFileInfo(mapped).isDir()) {
            if (error)
                *error =
                        QObject::tr("Dataset path does not exist: %1%2")
                                .arg(datasetRoot,
                                     mapped.isEmpty()
                                             ? QString()
                                             : QObject::tr("; also checked: %1")
                                                       .arg(mapped));
            return {};
        }
        datasetRoot = mapped;
        setMappingValue(&root, QStringLiteral("path"), yamlScalarNode(mapped));
        normalized = true;
    }
    for (const QString& split :
         {QStringLiteral("train"), QStringLiteral("val")}) {
        // Upstream cb59b833: a split is a path or a list of paths, and a
        // .txt listing file counts like a directory.
        const AnnotationYamlNode* splitNode = mappingNode(root, split);
        const bool list =
                splitNode && splitNode->type == AnnotationYamlNode::Sequence;
        QStringList splitPaths;
        if (splitNode && splitNode->type == AnnotationYamlNode::Scalar)
            splitPaths.append(splitNode->scalar);
        else if (list) {
            for (const AnnotationYamlNode& item : splitNode->sequence)
                splitPaths.append(item.type == AnnotationYamlNode::Scalar
                                          ? item.scalar
                                          : QString());
        }
        if (!splitNode) {
            if (error)
                *error = QObject::tr("Dataset YAML must define '%1': %2")
                                 .arg(split, dataFile);
            return {};
        }
        bool pathsValid = !splitPaths.isEmpty();
        for (const QString& splitPath : splitPaths) {
            const QString trimmed = splitPath.trimmed();
            pathsValid &= !trimmed.isEmpty() &&
                          trimmed != QLatin1String("null") &&
                          trimmed != QLatin1String("~");
        }
        if (!pathsValid) {
            if (error)
                *error = QObject::tr(
                                 "Dataset YAML '%1' must be a path or a "
                                 "list of paths: %2")
                                 .arg(split, dataFile);
            return {};
        }
        QStringList mapped = splitPaths;
        bool remapped = false;
        for (int index = 0; index < splitPaths.size(); ++index) {
            QString splitPath = expandUserEnvPath(splitPaths.at(index));
            if (!QDir::isAbsolutePath(splitPath))
                splitPath = QDir(datasetRoot).filePath(splitPath);
            const QFileInfo info(splitPath);
            if (info.isDir() || info.isFile()) continue;
            const QString mappedPath = mapWslAbsolutePath(splitPath, wslRoot);
            const QFileInfo mappedInfo(mappedPath);
            if (mappedPath.isEmpty() ||
                (!mappedInfo.isDir() && !mappedInfo.isFile())) {
                if (error)
                    *error =
                            QObject::tr(
                                    "Dataset split '%1' does not exist: %2%3")
                                    .arg(split, splitPath,
                                         mappedPath.isEmpty()
                                                 ? QString()
                                                 : QObject::tr(
                                                           "; also checked: %1")
                                                           .arg(mappedPath));
                return {};
            }
            mapped[index] = mappedPath;
            remapped = true;
        }
        if (!remapped) continue;
        AnnotationYamlNode value;
        if (list) {
            value.type = AnnotationYamlNode::Sequence;
            for (const QString& path : mapped)
                value.sequence.append(yamlScalarNode(path));
        } else {
            value = yamlScalarNode(mapped.first());
        }
        setMappingValue(&root, split, value);
        normalized = true;
    }
    if (!normalized) return dataFile;

    const QString testPath = mappingScalar(root, QStringLiteral("test"));
    const QString mappedTest = mapWslAbsolutePath(testPath, wslRoot);
    if (!mappedTest.isEmpty())
        setMappingValue(&root, QStringLiteral("test"),
                        yamlScalarNode(mappedTest));

    const QString sourcePath =
            QString(dataFile).replace(QLatin1Char('\\'), QLatin1Char('/'));
    QString sourceName = QFileInfo(sourcePath).completeBaseName();
    sourceName.replace(QRegularExpression(QStringLiteral("[^A-Za-z0-9._-]+")),
                       QStringLiteral("_"));
    const QString fingerprint = QString::fromLatin1(
            QCryptographicHash::hash(sourcePath.toUtf8(),
                                     QCryptographicHash::Sha256)
                    .toHex()
                    .left(12));
    const QString resolvedDir =
            QDir(datasetsDirectory).filePath(QStringLiteral("resolved"));
    if (!QDir().mkpath(resolvedDir)) {
        if (error)
            *error = QObject::tr("Failed to prepare resolved dataset YAML: %1")
                             .arg(resolvedDir);
        return {};
    }
    const QString resolvedPath =
            QDir(resolvedDir)
                    .filePath(QStringLiteral("%1_%2.yaml")
                                      .arg(sourceName.isEmpty()
                                                   ? QStringLiteral("dataset")
                                                   : sourceName,
                                           fingerprint));
    QSaveFile output(resolvedPath);
    const QByteArray yaml = writeAnnotationYaml(root).toUtf8();
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(yaml) != yaml.size() || !output.commit()) {
        if (error)
            *error = QObject::tr("Failed to save resolved dataset YAML: %1")
                             .arg(resolvedPath);
        return {};
    }
    return resolvedPath;
}

bool dataFileDeclaresDataset(const QString& dataFile) {
    QFile file(dataFile);
    if (!file.open(QIODevice::ReadOnly)) return true;
    QByteArray content = file.readAll();
    if (content.startsWith("\xef\xbb\xbf")) content.remove(0, 3);
    const AnnotationYamlResult parsed =
            parseAnnotationYaml(QString::fromUtf8(content));
    if (!parsed.error.isEmpty() ||
        parsed.root.type != AnnotationYamlNode::Mapping)
        return true;
    for (const char* key : {"path", "train", "val", "test"}) {
        if (mappingNode(parsed.root, QLatin1String(key))) return true;
    }
    return false;
}

BasicConfigValidation validateBasicConfig(const QJsonObject& basic) {
    BasicConfigValidation result;
    const QString project =
            basic.value(QStringLiteral("project")).toString().trimmed();
    if (project.isEmpty()) {
        result.message = QObject::tr("Project field is required");
        return result;
    }
    const QString name =
            basic.value(QStringLiteral("name")).toString().trimmed();
    if (name.isEmpty()) {
        result.message = QObject::tr("Name field is required");
        return result;
    }
    const QString saveDir = QDir(project).filePath(name);
    if (QFileInfo::exists(saveDir)) {
        result.status = BasicConfigValidation::DirectoryExists;
        result.message = saveDir;
        return result;
    }
    const QString model =
            basic.value(QStringLiteral("model")).toString().trimmed();
    // A bare ".pt" name resolves inside the trainer weights directory:
    // worker.run_train chdirs there before YOLO(model) and ultralytics
    // downloads a missing release asset on the first run, in every
    // environment.
    const bool bareModelName =
            QFileInfo(model).fileName() == model &&
            model.endsWith(QLatin1String(".pt"), Qt::CaseInsensitive);
    if (model.isEmpty() || (!QFileInfo::exists(model) && !bareModelName)) {
        result.message = QObject::tr("Valid model file is required");
        return result;
    }
    const QString data =
            basic.value(QStringLiteral("data")).toString().trimmed();
    if (data.isEmpty() || !QFileInfo::exists(data)) {
        result.message = QObject::tr("Valid data file is required");
        return result;
    }
    result.status = BasicConfigValidation::Valid;
    return result;
}

QString validateTaskRequirements(const QString& task,
                                 const QStringList& images,
                                 const QString& outputDir) {
    if (task.isEmpty()) return QObject::tr("Please select a task type");
    if (images.isEmpty()) return {};
    // config.py MIN_LABELED_IMAGES_THRESHOLD = 0: any count passes, but
    // keep the upstream check structure for when the threshold changes.
    const int threshold = 0;
    const int valid = taskValidImages(images, task, outputDir);
    if (valid < threshold)
        return QObject::tr(
                       "Need at least %1 labeled images for %2 task. "
                       "Found: %3")
                .arg(threshold)
                .arg(task)
                .arg(valid);
    return {};
}

QString formatClassesDisplay(const QJsonValue& value) {
    if (value.isArray()) {
        // ",".join(map(str, ...)): elements keep their literal text.
        QStringList parts;
        for (const QJsonValue& entry : value.toArray()) {
            if (entry.isString())
                parts << entry.toString();
            else if (entry.isDouble())
                parts << QString::number(entry.toDouble());
            else if (entry.isBool())
                parts << (entry.toBool() ? QStringLiteral("True")
                                         : QStringLiteral("False"));
            else
                parts << QString();
        }
        return parts.join(QLatin1Char(','));
    }
    // Python "not value": null/undefined/""/0/false all render empty.
    if (value.isString()) return value.toString();
    if (value.isDouble()) {
        const double number = value.toDouble();
        return number == 0.0 ? QString() : QString::number(number);
    }
    if (value.isBool())
        return value.toBool() ? QStringLiteral("True") : QString();
    return {};
}

int taskValidImages(const QStringList& images,
                    const QString& task,
                    const QString& outputDir) {
    const QStringList validShapes = shapesForTask(task);
    if (validShapes.isEmpty()) return 0;
    int count = 0;
    for (const QString& image : images) {
        const QJsonObject document = readSidecar(sidecarPath(image, outputDir));
        if (document.isEmpty()) continue;
        if (validShapes.contains(QStringLiteral("flags"))) {
            if (hasValidFlag(document)) ++count;
        } else if (hasValidShape(document, validShapes)) {
            ++count;
        }
    }
    return count;
}

QVector<QStringList> statisticsTable(const QStringList& images,
                                     const QStringList& shapes,
                                     const QString& outputDir) {
    // label -> per-shape counts (+ "_total" for the classify flag task)
    QMap<QString, QVector<int>> labelInfos;
    const bool classify = shapes.contains(QStringLiteral("flags"));
    for (const QString& image : images) {
        const QJsonObject document = readSidecar(sidecarPath(image, outputDir));
        if (document.isEmpty()) continue;
        if (classify) {
            const QString flag = firstValidFlag(document);
            if (flag.isEmpty()) continue;
            QVector<int>& counts = labelInfos[flag];
            if (counts.isEmpty()) counts.resize(shapes.size() + 1);
            ++counts[shapes.size()];  // "_total"
        } else {
            for (const QJsonValue& value :
                 document.value(QStringLiteral("shapes")).toArray()) {
                const QJsonObject shape = value.toObject();
                const QString type =
                        shape.value(QStringLiteral("shape_type")).toString();
                const int column = shapes.indexOf(type);
                if (column < 0 || !shape.contains(QStringLiteral("label")))
                    continue;
                QVector<int>& counts =
                        labelInfos[shape.value(QStringLiteral("label"))
                                           .toString()];
                if (counts.isEmpty()) counts.resize(shapes.size() + 1);
                ++counts[column];
            }
        }
    }
    QVector<QStringList> rows;
    if (labelInfos.isEmpty()) return rows;
    rows.append(QStringList{QObject::tr("Label")} + shapes +
                QStringList{QObject::tr("Total")});
    QVector<int> totals(shapes.size() + 1, 0);
    for (auto it = labelInfos.begin(); it != labelInfos.end(); ++it) {
        const QVector<int>& counts = it.value();
        int rowTotal = classify ? counts[shapes.size()] : 0;
        if (!classify)
            for (int i = 0; i < shapes.size(); ++i) rowTotal += counts[i];
        QStringList row{it.key()};
        for (int i = 0; i < shapes.size(); ++i)
            row << QString::number(counts[i]);
        row << QString::number(rowTotal);
        rows.append(row);
        for (int i = 0; i < shapes.size(); ++i) totals[i] += counts[i];
        totals[shapes.size()] += rowTotal;
    }
    QStringList totalRow{QObject::tr("Total")};
    for (int total : totals) totalRow << QString::number(total);
    rows.append(totalRow);
    return rows;
}

QVector<int> parseDigitList(const QString& text) {
    QVector<int> numbers;
    static const QRegularExpression digits(QStringLiteral("\\d+"));
    auto it = digits.globalMatch(text);
    while (it.hasNext()) numbers.append(it.next().captured(0).toInt());
    return numbers;
}

QString createYoloDataset(const DatasetRequest& request, QString* error) {
    const bool classify = request.taskType == QLatin1String("Classify");
    const QString dataFileName =
            classify ? QStringLiteral("classification")
                     : QFileInfo(request.dataFile).completeBaseName();
    QStringList classes;
    AnnotationYamlNode dataRoot;
    PoseConfig poseConfig;
    if (!classify) {
        QFile dataFile(request.dataFile);
        if (!dataFile.open(QIODevice::ReadOnly)) {
            if (error)
                *error = QObject::tr("Failed to parse dataset YAML: %1")
                                 .arg(request.dataFile);
            return {};
        }
        QByteArray content = dataFile.readAll();
        if (content.startsWith("\xef\xbb\xbf")) content.remove(0, 3);
        const AnnotationYamlResult parsed =
                parseAnnotationYaml(QString::fromUtf8(content));
        if (!parsed.error.isEmpty() ||
            parsed.root.type != AnnotationYamlNode::Mapping) {
            if (error)
                *error = QObject::tr("Failed to parse dataset YAML: %1")
                                 .arg(request.dataFile);
            return {};
        }
        dataRoot = parsed.root;
        // names: dict keys sorted numerically, or a plain list
        QVector<QPair<int, QString>> indexed;
        for (const auto& entry : dataRoot.mapping) {
            if (entry.first != QLatin1String("names")) continue;
            if (entry.second.type == AnnotationYamlNode::Mapping) {
                for (const auto& name : entry.second.mapping)
                    indexed.append({name.first.toInt(), name.second.scalar});
            } else if (entry.second.type == AnnotationYamlNode::Sequence) {
                int index = 0;
                for (const AnnotationYamlNode& name : entry.second.sequence)
                    indexed.append({index++, name.scalar});
            }
        }
        std::sort(
                indexed.begin(), indexed.end(),
                [](const QPair<int, QString>& a, const QPair<int, QString>& b) {
                    return a.first < b.first;
                });
        for (const auto& item : indexed) classes.append(item.second);
        if (classes.isEmpty()) {
            if (error)
                *error = QObject::tr(
                                 "Dataset YAML must contain a non-empty "
                                 "'names' field: %1")
                                 .arg(request.dataFile);
            return {};
        }
        if (request.taskType == QLatin1String("Pose")) {
            if (request.poseConfigFile.isEmpty()) {
                if (error)
                    *error = QObject::tr(
                            "Pose configuration file is required for pose "
                            "detection tasks");
                return {};
            }
            QFile poseFile(request.poseConfigFile);
            if (!poseFile.open(QIODevice::ReadOnly)) {
                if (error)
                    *error = QObject::tr("Cannot read pose configuration: %1")
                                     .arg(request.poseConfigFile);
                return {};
            }
            poseConfig = parsePoseConfig(poseFile.readAll());
            if (!poseConfig.error.isEmpty()) {
                if (error) *error = poseConfig.error;
                return {};
            }
        }
    }

    const QString timestamp = QDateTime::currentDateTime().toString(
            QStringLiteral("yyyyMMdd_HHmmss"));
    const QString datasetBase =
            QDir(request.datasetsDirectory)
                    .filePath(QStringLiteral("%1/%2_%3")
                                      .arg(request.taskType.toLower(),
                                           dataFileName, timestamp));
    // Two requests within the same second must not merge into one dataset
    // directory; a numeric suffix keeps every creation isolated.
    QString datasetDir = datasetBase;
    for (int suffix = 1; QFileInfo::exists(datasetDir); ++suffix)
        datasetDir = QStringLiteral("%1_%2").arg(datasetBase).arg(suffix);
    const QString trainImagesDir =
            QDir(datasetDir).filePath(QStringLiteral("images/train"));
    const QString valImagesDir =
            QDir(datasetDir).filePath(QStringLiteral("images/val"));
    const QString trainLabelsDir =
            QDir(datasetDir).filePath(QStringLiteral("labels/train"));
    const QString valLabelsDir =
            QDir(datasetDir).filePath(QStringLiteral("labels/val"));
    const QStringList dirs =
            classify ? QStringList{QDir(datasetDir)
                                           .filePath(QStringLiteral("train")),
                                   QDir(datasetDir)
                                           .filePath(QStringLiteral("val"))}
                     : QStringList{trainImagesDir, valImagesDir, trainLabelsDir,
                                   valLabelsDir};
    for (const QString& dir : dirs) {
        if (!QDir().mkpath(dir)) {
            if (error)
                *error = QObject::tr("Cannot create dataset directory: %1")
                                 .arg(dir);
            return {};
        }
    }

    // Partition into valid pairs and background images (upstream order).
    const QStringList validShapes = shapesForTask(request.taskType);
    QStringList backgrounds;
    QVector<QPair<QString, QString>> valid;
    for (const QString& image : request.images) {
        const QString sidecar = sidecarPath(image, request.outputDir);
        if (!QFileInfo::exists(sidecar)) {
            if (!request.onlyCheckedFiles) backgrounds.append(image);
            continue;
        }
        const QJsonObject document = readSidecar(sidecar);
        if (document.isEmpty()) {
            if (!request.onlyCheckedFiles) backgrounds.append(image);
            continue;
        }
        if (request.onlyCheckedFiles &&
            !document.value(QStringLiteral("checked")).toBool(false))
            continue;
        const bool hasValid = classify ? hasValidFlag(document)
                                       : hasValidShape(document, validShapes);
        if (hasValid)
            valid.append({image, sidecar});
        else
            backgrounds.append(image);
    }
    std::shuffle(valid.begin(), valid.end(),
                 std::mt19937(std::random_device{}()));
    const int trainCount = int(valid.size() * request.ratio);
    const QVector<QPair<QString, QString>> trainValid =
            valid.mid(0, trainCount);
    const QVector<QPair<QString, QString>> valValid = valid.mid(trainCount);

    YoloFormat format = YoloFormat::Boxes;
    if (request.taskType == QLatin1String("Segment"))
        format = YoloFormat::Segments;
    else if (request.taskType == QLatin1String("OBB"))
        format = YoloFormat::OrientedBoxes;
    else if (request.taskType == QLatin1String("Pose"))
        format = YoloFormat::Pose;

    // Upstream custom_to_yolo skips out-of-bounds oriented boxes during
    // training (obb_boundary_policy="skip").
    const auto processBatch = [&](const QVector<QPair<QString, QString>>& pairs,
                                  const QString& imagesDir,
                                  const QString& labelsDir) -> bool {
        for (const auto& pair : pairs) {
            const QFileInfo imageInfo(pair.first);
            const QString destination =
                    QDir(imagesDir).filePath(imageInfo.fileName());
            if (!linkOrCopyImage(pair.first, destination)) {
                if (error)
                    *error = QObject::tr("Unable to link or copy %1")
                                     .arg(pair.first);
                return false;
            }
            if (pair.second.isEmpty()) continue;
            QJsonObject document = readSidecar(pair.second);
            if (document.value(QStringLiteral("imageWidth")).toInt() <= 0 ||
                document.value(QStringLiteral("imageHeight")).toInt() <= 0) {
                QImageReader reader(pair.first);
                const QSize size = reader.size().isValid()
                                           ? reader.size()
                                           : reader.read().size();
                document.insert(QStringLiteral("imageWidth"), size.width());
                document.insert(QStringLiteral("imageHeight"), size.height());
            }
            const YoloConversion converted = convertYolo(
                    document, classes, format, false,
                    format == YoloFormat::Pose ? &poseConfig : nullptr);
            if (!converted.error.isEmpty()) {
                if (error)
                    *error = QObject::tr("%1: %2").arg(pair.first,
                                                       converted.error);
                return false;
            }
            // Upstream always creates the label file for annotated images,
            // even when no shape converted (empty background label).
            QSaveFile label(QDir(labelsDir).filePath(
                    imageInfo.completeBaseName() + QStringLiteral(".txt")));
            if (!label.open(QIODevice::WriteOnly) ||
                label.write(converted.text) != converted.text.size() ||
                !label.commit()) {
                if (error)
                    *error = QObject::tr("Cannot write label file: %1")
                                     .arg(label.fileName());
                return false;
            }
        }
        return true;
    };
    const auto processClassifyBatch =
            [&](const QVector<QPair<QString, QString>>& pairs,
                const QString& baseDir) -> bool {
        for (const auto& pair : pairs) {
            const QJsonObject document = readSidecar(pair.second);
            const QString flag = firstValidFlag(document);
            if (flag.isEmpty()) continue;
            const QString classDir = QDir(baseDir).filePath(flag);
            if (!QDir().mkpath(classDir)) {
                if (error)
                    *error = QObject::tr("Cannot create class directory: %1")
                                     .arg(classDir);
                return false;
            }
            const QString destination =
                    QDir(classDir).filePath(QFileInfo(pair.first).fileName());
            if (!linkOrCopyImage(pair.first, destination)) {
                if (error)
                    *error = QObject::tr("Unable to link or copy %1")
                                     .arg(pair.first);
                return false;
            }
        }
        return true;
    };

    int trainImages = 0;
    if (classify) {
        if (!processClassifyBatch(trainValid, dirs[0]) ||
            !processClassifyBatch(valValid, dirs[1]))
            return {};
        trainImages = trainValid.size();
    } else {
        QVector<QPair<QString, QString>> allTrain;
        if (!request.skipEmptyFiles)
            for (const QString& image : backgrounds)
                allTrain.append({image, {}});
        allTrain += trainValid;
        if (!processBatch(allTrain, trainImagesDir, trainLabelsDir) ||
            !processBatch(valValid, valImagesDir, valLabelsDir))
            return {};
        trainImages = allTrain.size();
    }

    QFile info(QDir(datasetDir).filePath(QStringLiteral("dataset_info.txt")));
    if (info.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream stream(&info);
        stream << QStringLiteral("Dataset created: %1\n")
                          .arg(QDateTime::currentDateTime().toString(
                                  QStringLiteral("yyyy-MM-dd HH:mm:ss")));
        stream << QStringLiteral("Task type: %1\n").arg(request.taskType);
        stream << QStringLiteral("Total images: %1\n")
                          .arg(request.images.size());
        stream << QStringLiteral("Train images: %1\n").arg(trainImages);
        stream << QStringLiteral("Val images: %1\n").arg(valValid.size());
        if (!classify) {
            stream << QStringLiteral("Background images: %1\n")
                              .arg(backgrounds.size());
            stream << QStringLiteral("Skip empty files: %1\n")
                              .arg(request.skipEmptyFiles
                                           ? QStringLiteral("True")
                                           : QStringLiteral("False"));
            stream << QStringLiteral("Only checked files: %1\n")
                              .arg(request.onlyCheckedFiles
                                           ? QStringLiteral("True")
                                           : QStringLiteral("False"));
        }
        stream << QStringLiteral("Valid labeled images: %1\n")
                          .arg(valid.size());
        stream << QStringLiteral("Dataset ratio: %1\n").arg(request.ratio);
    }

    if (classify) {
        dataRoot = AnnotationYamlNode{};
        dataRoot.type = AnnotationYamlNode::Mapping;
        AnnotationYamlNode names;
        names.type = AnnotationYamlNode::Mapping;
        const QStringList classDirs = QDir(dirs[0]).entryList(
                QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name);
        int index = 0;
        for (const QString& name : classDirs)
            names.mapping.append(
                    {QString::number(index++), yamlScalarNode(name)});
        setMappingValue(&dataRoot, QStringLiteral("path"),
                        yamlScalarNode(datasetDir));
        setMappingValue(&dataRoot, QStringLiteral("train"),
                        yamlScalarNode(QStringLiteral("train")));
        setMappingValue(&dataRoot, QStringLiteral("val"),
                        yamlScalarNode(QStringLiteral("val")));
        setMappingValue(&dataRoot, QStringLiteral("names"), names);
        setMappingValue(&dataRoot, QStringLiteral("nc"),
                        yamlScalarNode(QString::number(classDirs.size())));
    } else {
        setMappingValue(&dataRoot, QStringLiteral("path"),
                        yamlScalarNode(datasetDir));
        setMappingValue(&dataRoot, QStringLiteral("train"),
                        yamlScalarNode(QStringLiteral("images/train")));
        setMappingValue(&dataRoot, QStringLiteral("val"),
                        yamlScalarNode(QStringLiteral("images/val")));
    }
    QSaveFile yaml(QDir(datasetDir).filePath(QStringLiteral("data.yaml")));
    const QByteArray yamlText = writeAnnotationYaml(dataRoot).toUtf8();
    if (!yaml.open(QIODevice::WriteOnly) ||
        yaml.write(yamlText) != yamlText.size() || !yaml.commit()) {
        if (error)
            *error = QObject::tr("Cannot write dataset YAML: %1")
                             .arg(yaml.fileName());
        return {};
    }
    return datasetDir;
}

}  // namespace TrainingDataset