// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QJsonObject>
#include <QString>
#include <QStringList>
#include <QVector>

/** Training data preparation ported from X-AnyLabeling-GGML
 *  anylabeling/services/auto_training/ultralytics/{config,general,utils,
 *  validators}.py (GPL-3, see UPSTREAM-LICENSE). Pure functions over the
 *  annotation sidecars next to the images; the created dataset directory is
 *  consumed by the vendored worker.py through its data.yaml. */
namespace TrainingDataset {

// os.path.expanduser + expandvars (~, $VAR, %VAR%)
QString expandUserEnvPath(const QString& value);

// config.py task tables
QStringList taskTypes();  // Classify Detect OBB Segment Pose
QStringList shapesForTask(const QString& task);
QString labelModeForTask(const QString& task);
// Shape.get_supported_shape(): statistics table columns
QStringList supportedShapes();

// config.py path layout under the configured work directory
QString trainerRootDir(const QString& workDirectory);
QString datasetsDir(const QString& workDirectory);
QString defaultProjectDir(const QString& workDirectory);
QString settingsConfigPath(const QString& workDirectory);

// validators.py validate_data_file: names dict/list -> class name list
struct DataFileValidation {
    bool valid = false;
    QStringList classNames;
    QString error;
};
DataFileValidation validateDataFile(const QString& path);

// general.py resolve_prepared_dataset: verifies path/train/val splits,
// remaps WSL UNC roots and returns the (possibly rewritten) yaml path,
// or an empty string with *error set.
QString resolvePreparedDataset(const QString& dataFile,
                               const QString& datasetsDirectory,
                               QString* error);
// general.py is_prepared_dataset: the yaml resolves to real split dirs
bool isPreparedDataset(const QString& dataFile,
                       const QString& datasetsDirectory);

// validators.py validate_basic_config. DirectoryExists carries the
// existing save directory in message; Invalid carries the error text.
struct BasicConfigValidation {
    enum Status { Invalid, Valid, DirectoryExists };
    Status status = Invalid;
    QString message;
};
BasicConfigValidation validateBasicConfig(const QJsonObject& basic,
                                          bool allowModelName);
// validators.py validate_task_requirements with
// MIN_LABELED_IMAGES_THRESHOLD = 0; empty result means valid.
QString validateTaskRequirements(const QString& task,
                                 const QStringList& images,
                                 const QString& outputDir);
// general.py format_classes_display: "" for null/empty, ","-joined list
QString formatClassesDisplay(const QJsonValue& value);

// utils.py get_task_valid_images
int taskValidImages(const QStringList& images,
                    const QString& task,
                    const QString& outputDir);
// utils.py get_statistics_table_data: header + per-label rows + Total row
QVector<QStringList> statisticsTable(const QStringList& images,
                                     const QStringList& shapes,
                                     const QString& outputDir);

// general.py parse_string_to_digit_list; empty when no digits found
QVector<int> parseDigitList(const QString& text);

// general.py create_yolo_dataset
struct DatasetRequest {
    QStringList images;
    QString taskType;
    double ratio = 0.8;
    QString dataFile;   // class names yaml (ignored for Classify)
    QString outputDir;  // sidecar directory override
    QString poseConfigFile;
    bool skipEmptyFiles = false;
    bool onlyCheckedFiles = false;
    QString datasetsDirectory;  // trainer datasets root
};
/** Builds datasets/<task>/<stem>_<timestamp>/ with symlinked images,
 *  YOLO labels converted through convertYolo, dataset_info.txt and
 *  data.yaml. Returns the dataset directory or empty with *error set. */
QString createYoloDataset(const DatasetRequest& request, QString* error);

}  // namespace TrainingDataset