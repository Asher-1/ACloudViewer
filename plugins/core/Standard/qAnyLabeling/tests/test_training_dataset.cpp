// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QThread>
#include <cstdio>
#include <cstring>

#include "AnnotationYaml.h"
#include "TrainingDataset.h"
#include "TrainingWorker.h"

namespace {

class TrainingDatasetTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        static int argc = 1;
        static char name[] = "test_qanylabeling_training_dataset";
        static char* argv[] = {name, nullptr};
        static QCoreApplication app(argc, argv);
    }

    // Writes a 64x48 image plus an optional annotation sidecar.
    QString makeImage(const QString& dir,
                      const QString& stem,
                      const QJsonObject* sidecar) {
        const QString image = QDir(dir).filePath(stem + ".png");
        QImage(64, 48, QImage::Format_RGB32).save(image);
        if (sidecar) {
            QFile file(QDir(dir).filePath(stem + ".json"));
            EXPECT_TRUE(file.open(QIODevice::WriteOnly));
            file.write(QJsonDocument(*sidecar).toJson(QJsonDocument::Compact));
        }
        return image;
    }

    static QJsonObject rect(const QString& label, double x, double y) {
        return QJsonObject{
                {QStringLiteral("label"), label},
                {QStringLiteral("shape_type"), QStringLiteral("rectangle")},
                {QStringLiteral("points"),
                 QJsonArray{QJsonArray{x, y}, QJsonArray{x + 10, y + 8}}}};
    }

    static QJsonObject document(const QJsonArray& shapes) {
        return QJsonObject{{QStringLiteral("imageWidth"), 64},
                           {QStringLiteral("imageHeight"), 48},
                           {QStringLiteral("shapes"), shapes}};
    }

    static QString readText(const QString& path) {
        QFile file(path);
        EXPECT_TRUE(file.open(QIODevice::ReadOnly));
        return QString::fromUtf8(file.readAll());
    }

    QTemporaryDir temp;
};

TEST_F(TrainingDatasetTest, YamlRoundTripPreservesTypesAndKeys) {
    const QString source = QStringLiteral(
            "path: /old/root\n"
            "train: images/old\n"
            "names:\n"
            "  0: cat\n"
            "  1: dog\n"
            "nc: 2\n"
            "kpt_shape: [17, 3]\n"
            "flip_idx: [0, 2, 1]\n"
            "note: \"no\"\n");
    const AnnotationYamlResult parsed = parseAnnotationYaml(source);
    ASSERT_TRUE(parsed.error.isEmpty()) << parsed.error.toStdString();
    const QString written = writeAnnotationYaml(parsed.root);
    const AnnotationYamlResult again = parseAnnotationYaml(written);
    ASSERT_TRUE(again.error.isEmpty()) << again.error.toStdString();
    ASSERT_EQ(again.root.mapping.size(), parsed.root.mapping.size());
    // "no" must stay a quoted string, nc must stay a plain number.
    EXPECT_TRUE(written.contains(QStringLiteral("note: \"no\"")));
    EXPECT_TRUE(written.contains(QStringLiteral("nc: 2")));
    EXPECT_TRUE(written.contains(QStringLiteral("- 17")));
}

TEST_F(TrainingDatasetTest, ValidateDataFileNamesDictAndList) {
    const QString dir = temp.path();
    QFile dict(QDir(dir).filePath("dict.yaml"));
    ASSERT_TRUE(dict.open(QIODevice::WriteOnly));
    dict.write("names:\n  0: cat\n  1: dog\n");
    dict.close();
    const auto fromDict = TrainingDataset::validateDataFile(dict.fileName());
    EXPECT_TRUE(fromDict.valid);
    EXPECT_EQ(fromDict.classNames, QStringList({"cat", "dog"}));

    QFile list(QDir(dir).filePath("list.yaml"));
    ASSERT_TRUE(list.open(QIODevice::WriteOnly));
    list.write("names: [a, b, c]\n");
    list.close();
    const auto fromList = TrainingDataset::validateDataFile(list.fileName());
    EXPECT_TRUE(fromList.valid);
    EXPECT_EQ(fromList.classNames.size(), 3);

    QFile empty(QDir(dir).filePath("empty.yaml"));
    ASSERT_TRUE(empty.open(QIODevice::WriteOnly));
    empty.write("path: /tmp\n");
    empty.close();
    const auto missing = TrainingDataset::validateDataFile(empty.fileName());
    EXPECT_FALSE(missing.valid);
    EXPECT_FALSE(missing.error.isEmpty());
}

TEST_F(TrainingDatasetTest, ValidateBasicConfigAcceptsBareStarterWeight) {
    // The Use Test Data fill leaves the bare upstream starter release name in
    // the model field; worker.run_train resolves it inside the trainer
    // weights directory, so it must validate in every environment.
    QFile data(QDir(temp.path()).filePath("data.yaml"));
    ASSERT_TRUE(data.open(QIODevice::WriteOnly));
    data.write("names:\n  0: cat\n");
    data.close();
    const QJsonObject basic{
            {QStringLiteral("project"),
             QDir(temp.path()).filePath(QStringLiteral("runs"))},
            {QStringLiteral("name"), QStringLiteral("exp")},
            {QStringLiteral("model"), QStringLiteral("yolo11n.pt")},
            {QStringLiteral("data"), data.fileName()}};
    const auto bare = TrainingDataset::validateBasicConfig(basic);
    EXPECT_EQ(bare.status, TrainingDataset::BasicConfigValidation::Valid);

    QJsonObject absent = basic;
    absent.insert(QStringLiteral("model"),
                  QDir(temp.path()).filePath(QStringLiteral("missing.pt")));
    const auto missing = TrainingDataset::validateBasicConfig(absent);
    EXPECT_EQ(missing.status, TrainingDataset::BasicConfigValidation::Invalid);
    EXPECT_FALSE(missing.message.isEmpty());
}

TEST_F(TrainingDatasetTest, DetectDatasetSplitBackgroundAndLabels) {
    const QString dir = temp.path();
    const QJsonObject catDoc = document(QJsonArray{rect("cat", 4, 6)});
    const QJsonObject dogDoc = document(QJsonArray{rect("dog", 20, 10)});
    QStringList images;
    images << makeImage(dir, "a", &catDoc) << makeImage(dir, "b", &dogDoc)
           << makeImage(dir, "bg", nullptr);

    QFile data(QDir(dir).filePath("classes.yaml"));
    ASSERT_TRUE(data.open(QIODevice::WriteOnly));
    data.write("names:\n  0: cat\n  1: dog\n");
    data.close();

    TrainingDataset::DatasetRequest request;
    request.images = images;
    request.taskType = QStringLiteral("Detect");
    request.ratio = 0.5;
    request.dataFile = data.fileName();
    request.datasetsDirectory = QDir(dir).filePath("datasets");
    QString error;
    const QString dataset = TrainingDataset::createYoloDataset(request, &error);
    ASSERT_FALSE(dataset.isEmpty()) << error.toStdString();
    EXPECT_TRUE(QFileInfo::exists(QDir(dataset).filePath("images/train")));
    EXPECT_TRUE(QFileInfo::exists(QDir(dataset).filePath("labels/val")));
    EXPECT_TRUE(QFileInfo::exists(QDir(dataset).filePath("dataset_info.txt")));

    // 2 valid images at ratio 0.5 -> 1 train + 1 val; the background image
    // joins train, so train has 2 images and val has 1.
    const QDir trainImages(QDir(dataset).filePath("images/train"));
    const QDir valImages(QDir(dataset).filePath("images/val"));
    EXPECT_EQ(trainImages.entryList(QDir::Files).size(), 2);
    EXPECT_EQ(valImages.entryList(QDir::Files).size(), 1);
    // Symlinked, not copied.
    const QString first =
            trainImages.filePath(trainImages.entryList(QDir::Files).first());
    EXPECT_TRUE(QFileInfo(first).isSymLink());

    const QString yaml = readText(QDir(dataset).filePath("data.yaml"));
    const AnnotationYamlResult parsed = parseAnnotationYaml(yaml);
    ASSERT_TRUE(parsed.error.isEmpty());
    EXPECT_TRUE(yaml.contains(QStringLiteral("train: \"images/train\"")));
    EXPECT_TRUE(yaml.contains(QStringLiteral("val: \"images/val\"")));
    EXPECT_TRUE(yaml.contains(QStringLiteral("path: \"%1\"").arg(dataset)));

    // Label content: class id + normalized center/size for the 10x8 box.
    const QDir trainLabels(QDir(dataset).filePath("labels/train"));
    const QStringList labelFiles = trainLabels.entryList(
            QStringList{QStringLiteral("a.txt"), QStringLiteral("b.txt")},
            QDir::Files);
    ASSERT_EQ(labelFiles.size(), 1);
    const QString line =
            readText(trainLabels.filePath(labelFiles.first())).trimmed();
    const QStringList fields = line.split(QLatin1Char(' '));
    ASSERT_EQ(fields.size(), 5);
    // The valid pair is shuffled before splitting; assert the box of
    // whichever image landed in train (a: cat at (4,6); b: dog at (20,10),
    // both 10x8).
    const bool isCat = labelFiles.first() == QStringLiteral("a.txt");
    EXPECT_EQ(fields[0].toInt(), isCat ? 0 : 1);
    EXPECT_NEAR(fields[1].toDouble(), (isCat ? 9.0 : 25.0) / 64.0, 1e-6);
    EXPECT_NEAR(fields[2].toDouble(), (isCat ? 10.0 : 14.0) / 48.0, 1e-6);
    EXPECT_NEAR(fields[3].toDouble(), 10.0 / 64.0, 1e-6);
    EXPECT_NEAR(fields[4].toDouble(), 8.0 / 48.0, 1e-6);

    // skip_empty_files drops the background image from train.
    request.skipEmptyFiles = true;
    const QString lean = TrainingDataset::createYoloDataset(request, &error);
    ASSERT_FALSE(lean.isEmpty()) << error.toStdString();
    EXPECT_EQ(QDir(QDir(lean).filePath("images/train"))
                      .entryList(QDir::Files)
                      .size(),
              1);
}

TEST_F(TrainingDatasetTest, ClassifyDatasetUsesFlagDirectories) {
    const QString dir = temp.path();
    const QJsonObject catDoc{{QStringLiteral("flags"),
                              QJsonObject{{QStringLiteral("cat"), true},
                                          {QStringLiteral("dog"), false}}}};
    const QJsonObject dogDoc{{QStringLiteral("flags"),
                              QJsonObject{{QStringLiteral("dog"), true}}}};
    QStringList images;
    images << makeImage(dir, "c1", &catDoc) << makeImage(dir, "c2", &catDoc)
           << makeImage(dir, "d1", &dogDoc);

    TrainingDataset::DatasetRequest request;
    request.images = images;
    request.taskType = QStringLiteral("Classify");
    request.ratio = 1.0;
    request.datasetsDirectory = QDir(dir).filePath("datasets");
    QString error;
    const QString dataset = TrainingDataset::createYoloDataset(request, &error);
    ASSERT_FALSE(dataset.isEmpty()) << error.toStdString();
    const QDir train(QDir(dataset).filePath("train"));
    EXPECT_EQ(train.entryList(QDir::Dirs | QDir::NoDotAndDotDot),
              QStringList({"cat", "dog"}));
    EXPECT_EQ(QDir(train.filePath("cat")).entryList(QDir::Files).size(), 2);
    const QString yaml = readText(QDir(dataset).filePath("data.yaml"));
    EXPECT_TRUE(yaml.contains(QStringLiteral("0: \"cat\"")));
    EXPECT_TRUE(yaml.contains(QStringLiteral("1: \"dog\"")));
    EXPECT_TRUE(yaml.contains(QStringLiteral("nc: 2")));
}

TEST_F(TrainingDatasetTest, StatisticsAndValidImageCounts) {
    const QString dir = temp.path();
    const QJsonObject doc = document(QJsonArray{
            rect("cat", 0, 0), rect("cat", 10, 10), rect("dog", 20, 20)});
    QStringList images;
    images << makeImage(dir, "s1", &doc) << makeImage(dir, "s2", nullptr);
    EXPECT_EQ(TrainingDataset::taskValidImages(images, QStringLiteral("Detect"),
                                               QString()),
              1);
    EXPECT_EQ(TrainingDataset::taskValidImages(
                      images, QStringLiteral("Segment"), QString()),
              0);
    const auto rows = TrainingDataset::statisticsTable(
            images, TrainingDataset::supportedShapes(), QString());
    ASSERT_EQ(rows.size(), 4);  // header + cat + dog + Total
    EXPECT_EQ(rows[0][0], QStringLiteral("Label"));
    EXPECT_EQ(rows[1][0], QStringLiteral("cat"));
    EXPECT_EQ(rows[1][2], QStringLiteral("2"));  // rectangle column
    EXPECT_EQ(rows[3][0], QStringLiteral("Total"));
    EXPECT_EQ(rows[3].last(), QStringLiteral("3"));
}

TEST_F(TrainingDatasetTest, ParseDigitListAndPreparedDatasetResolution) {
    EXPECT_EQ(TrainingDataset::parseDigitList(QStringLiteral("1, 2 3-4")),
              QVector<int>({1, 2, 3, 4}));
    EXPECT_TRUE(
            TrainingDataset::parseDigitList(QStringLiteral("abc")).isEmpty());

    // A prepared dataset yaml with real split directories resolves to itself.
    const QString dir = temp.path();
    QDir().mkpath(QDir(dir).filePath("root/images/train"));
    QDir().mkpath(QDir(dir).filePath("root/images/val"));
    QFile yaml(QDir(dir).filePath("prepared.yaml"));
    ASSERT_TRUE(yaml.open(QIODevice::WriteOnly));
    yaml.write(QStringLiteral("path: %1/root\ntrain: images/train\n"
                              "val: images/val\nnames: [a]\n")
                       .arg(dir)
                       .toUtf8());
    yaml.close();
    QString error;
    EXPECT_EQ(TrainingDataset::resolvePreparedDataset(
                      yaml.fileName(), QDir(dir).filePath("datasets"), &error),
              yaml.fileName());
    EXPECT_TRUE(error.isEmpty());

    QFile broken(QDir(dir).filePath("broken.yaml"));
    ASSERT_TRUE(broken.open(QIODevice::WriteOnly));
    broken.write("path: /nonexistent/root\ntrain: images/train\n");
    broken.close();
    EXPECT_TRUE(
            TrainingDataset::resolvePreparedDataset(
                    broken.fileName(), QDir(dir).filePath("datasets"), &error)
                    .isEmpty());
    EXPECT_FALSE(error.isEmpty());
}

// Upstream cb59b833: train/val accept a path or a list of paths, and a .txt
// listing file validates like a directory.
TEST_F(TrainingDatasetTest, PreparedDatasetAcceptsSplitListsAndListingFiles) {
    const QString dir = temp.path();
    QDir().mkpath(QDir(dir).filePath("root/images/train"));
    QDir().mkpath(QDir(dir).filePath("root/images/extra"));
    QFile listing(QDir(dir).filePath("root/listings/train.txt"));
    ASSERT_TRUE(QDir().mkpath(QFileInfo(listing).absolutePath()));
    ASSERT_TRUE(listing.open(QIODevice::WriteOnly));
    listing.write("images/train/a.jpg\n");
    listing.close();

    const auto write = [&](const QString& name, const char* body) {
        QFile yaml(QDir(dir).filePath(name));
        EXPECT_TRUE(yaml.open(QIODevice::WriteOnly));
        yaml.write(QString::fromLatin1(body).arg(dir).toUtf8());
        yaml.close();
        return yaml.fileName();
    };
    QString error;
    // A list resolves to itself unchanged when every member exists.
    const QString listYaml = write(
            "list.yaml",
            "path: %1/root\ntrain:\n  - images/train\n  - listings/train.txt\n"
            "val: images/extra\nnames: [a]\n");
    EXPECT_EQ(TrainingDataset::resolvePreparedDataset(
                      listYaml, QDir(dir).filePath("datasets"), &error),
              listYaml);
    EXPECT_TRUE(error.isEmpty()) << error.toStdString();
    // A list member that exists nowhere fails like a scalar path.
    const QString missingMember =
            write("missing_member.yaml",
                  "path: %1/root\ntrain:\n  - images/train\n  - images/nope\n"
                  "val: images/extra\nnames: [a]\n");
    error.clear();
    EXPECT_TRUE(TrainingDataset::resolvePreparedDataset(
                        missingMember, QDir(dir).filePath("datasets"), &error)
                        .isEmpty());
    EXPECT_TRUE(error.contains(QStringLiteral("train"))) << error.toStdString();
    // Empty and placeholder values are not paths.
    for (const char* body :
         {"path: %1/root\ntrain: []\nval: images/extra\nnames: [a]\n",
          "path: %1/root\ntrain: images/train\nval: null\nnames: [a]\n"}) {
        error.clear();
        EXPECT_TRUE(TrainingDataset::resolvePreparedDataset(
                            write("invalid.yaml", body),
                            QDir(dir).filePath("datasets"), &error)
                            .isEmpty())
                << body;
        EXPECT_TRUE(error.contains(QStringLiteral("list of paths")))
                << error.toStdString();
    }
    // A missing split key is reported by name.
    error.clear();
    EXPECT_TRUE(TrainingDataset::resolvePreparedDataset(
                        write("no_val.yaml",
                              "path: %1/root\ntrain: images/train\n"),
                        QDir(dir).filePath("datasets"), &error)
                        .isEmpty());
    EXPECT_TRUE(error.contains(QStringLiteral("'val'"))) << error.toStdString();
}

// Upstream 74f6da12 _uses_existing_dataset: only a names-only YAML keeps the
// snapshot path; a declared dataset that fails to resolve is an error.
TEST_F(TrainingDatasetTest, NamesOnlyDataFileDoesNotDeclareADataset) {
    const QString dir = temp.path();
    const auto write = [&](const QString& name, const char* body) {
        QFile yaml(QDir(dir).filePath(name));
        EXPECT_TRUE(yaml.open(QIODevice::WriteOnly));
        yaml.write(body);
        yaml.close();
        return yaml.fileName();
    };
    EXPECT_FALSE(TrainingDataset::dataFileDeclaresDataset(
            write("names.yaml", "names:\n  0: cat\n  1: dog\n")));
    EXPECT_TRUE(TrainingDataset::dataFileDeclaresDataset(
            write("declared.yaml", "names: [cat]\npath: missing\n")));
    EXPECT_TRUE(TrainingDataset::dataFileDeclaresDataset(
            write("invalid.yaml", "[not, a, mapping]\n")));
    EXPECT_TRUE(TrainingDataset::dataFileDeclaresDataset(
            QDir(dir).filePath("absent.yaml")));
}

// The vendored worker.py rejects any options field on probe payloads; the
// C++ bridge must send options={} for probe even when auto-install is on.
// Runs the real script with the system interpreter (stdlib-only probe).
TEST_F(TrainingDatasetTest, ProbePayloadAcceptedByVendoredWorker) {
    const QString python =
            QStandardPaths::findExecutable(QStringLiteral("python3"));
    if (python.isEmpty()) GTEST_SKIP() << "python3 not available";
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrainingWorker worker(QStringLiteral("probe"));
    worker.setPythonExecutable(python);
    worker.setDataDirectory(dir.path());
    worker.setAutoInstallPackages(true);
    worker.setTimeout(30000);
    QString terminalType;
    QJsonObject terminalData;
    QObject::connect(&worker, &TrainingWorker::eventReceived, &worker,
                     [&](const QString& type, const QJsonObject& data) {
                         if (type == QLatin1String("environment_detected") ||
                             type == QLatin1String("environment_error")) {
                             terminalType = type;
                             terminalData = data;
                         }
                     });
    QString error;
    ASSERT_TRUE(worker.start(QJsonObject(), QJsonObject(), &error))
            << error.toStdString();
    QElapsedTimer timer;
    timer.start();
    while (terminalType.isEmpty() && worker.isRunning() &&
           timer.elapsed() < 30000)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 50);
    ASSERT_FALSE(terminalType.isEmpty()) << "probe produced no terminal event";
    const QString message =
            terminalData.value(QStringLiteral("error")).toString();
    EXPECT_FALSE(message.contains(QLatin1String("payload")))
            << message.toStdString();
}

// A real child process reports success before teardown, then exits normally,
// fails, repeats its result, or remains alive until the parent cancels it.
// This tests process ownership, not training or export accuracy.
TEST_F(TrainingDatasetTest, CompletionRequiresNormalExitAndOccursOnce) {
    for (const QString& mode :
         {QStringLiteral("normal"), QStringLiteral("failed"),
          QStringLiteral("duplicate"), QStringLiteral("cancel")}) {
        SCOPED_TRACE(mode.toStdString());
        QTemporaryDir dir;
        ASSERT_TRUE(dir.isValid());
        TrainingWorker worker(QStringLiteral("export"));
        worker.setPythonExecutable(QCoreApplication::applicationFilePath());
        worker.setDataDirectory(dir.path());
        QStringList terminals;
        bool premature = false;
        QObject::connect(
                &worker, &TrainingWorker::eventReceived, &worker,
                [&](const QString& type, const QJsonObject& data) {
                    if (type == "export_completed")
                        premature |= worker.isRunning();
                    if (type == "export_completed" || type == "export_error" ||
                        type == "export_stopped")
                        terminals.append(type);
                    if (mode == "cancel" && type == "export_log" &&
                        data.value("message") == "fixture-result-flushed")
                        worker.stop();
                });
        QString error;
        ASSERT_TRUE(worker.start({{"format", mode}}, {}, &error))
                << error.toStdString();
        QElapsedTimer time;
        time.start();
        while (worker.isRunning() && time.elapsed() < 5000)
            QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
        EXPECT_FALSE(worker.isRunning());
        EXPECT_FALSE(premature);
        const QString expected = mode == "failed"   ? "export_error"
                                 : mode == "cancel" ? "export_stopped"
                                                    : "export_completed";
        EXPECT_EQ(terminals, QStringList{expected});
    }
}

TEST_F(TrainingDatasetTest, ProbeErrorRemainsSingleAtProcessDeadline) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    TrainingWorker worker(QStringLiteral("probe"));
    worker.setPythonExecutable(QCoreApplication::applicationFilePath());
    worker.setDataDirectory(dir.path());
    worker.setTimeout(500);
    QStringList errors;
    QObject::connect(&worker, &TrainingWorker::eventReceived, &worker,
                     [&](const QString& type, const QJsonObject& data) {
                         if (type == "environment_error")
                             errors.append(data.value("error").toString());
                     });
    QString error;
    ASSERT_TRUE(worker.start({{"format", "probe-error"}}, {}, &error))
            << error.toStdString();
    QElapsedTimer time;
    time.start();
    while (worker.isRunning() && time.elapsed() < 5000)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
    EXPECT_FALSE(worker.isRunning());
    EXPECT_EQ(errors, QStringList{"fixture error"});
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "-u") == 0) {
        QFile payload(QString::fromLocal8Bit(argv[3]));
        if (!payload.open(QIODevice::ReadOnly)) return 90;
        const QString mode = QJsonDocument::fromJson(payload.readAll())
                                     .object()
                                     .value("args")
                                     .toObject()
                                     .value("format")
                                     .toString();
        if (mode == "probe-error") {
            std::fputs(
                    "__XANYLABELING_WORKER_EVENT__="
                    "{\"version\":1,\"event\":\"environment_error\","
                    "\"error\":\"fixture error\"}\n",
                    stdout);
            std::fflush(stdout);
            QThread::msleep(10000);
            return 1;
        }
        const char* result =
                "__XANYLABELING_WORKER_EVENT__="
                "{\"version\":1,\"event\":\"export_completed\","
                "\"exported_path\":\"process-fixture\"}\n";
        std::fputs(result, stdout);
        if (mode == "duplicate") std::fputs(result, stdout);
        std::fputs("fixture-result-flushed\n", stdout);
        std::fflush(stdout);
        QThread::msleep(mode == "cancel" ? 10000 : 150);
        return mode == "failed" ? 7 : 0;
    }
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
