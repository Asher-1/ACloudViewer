// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// qMultiViewRecon dialog contract of the Pi4 page's official-example flow:
//   - the cached archive fills the selected example video with its catalog
//     preset (Video input, tracking on, query frame 0, 150 frames, stride);
//   - the shared "Use test data" row fills that example with Pi4 settings
//     (fill only — the explicit Run is what starts inference);
//   - a cache miss starts the shared repository preparation without an Error
//     log, a transport failure settles once and releases the consumer, and a
//     closed window never consumes a late result;
//   - a missing member is restored from the retained ZIP without a second
//     download.
// The offline cases run on a synthetic member set under a temporary data
// root; `--sample-cache ROOT` is the explicit real cold-download validation
// (absent root, one real release ZIP download, retained archive + member
// digests, extracted-member autofill) and is excluded from CTest.

#include <gtest/gtest.h>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDir>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QNetworkProxy>
#include <QProgressBar>
#include <QPushButton>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>

#include "CVLog.h"
#include "MultiViewReconDialog.h"
#include "ecvModelDownloader.h"

class ConsoleCapture final : public CVLog {
public:
    QStringList messages;
    void logMessage(const QString& message, int) override {
        messages.append(message);
    }
};

namespace {

using Repository = ecvTestDataRepository;
// C++17: a using-declaration cannot import a scoped-enum TYPE name.
using Dataset = Repository::Dataset;
using Dialog = MultiViewReconDialog;
using Settings = Dialog::Settings;

constexpr Dataset kKind = Dataset::Pi4Examples;

// Release asset `pi4-examples-test-data` of the validation manifest.
constexpr qint64 kZipBytes = 20394651;
const char* const kZipSha =
        "d5c4648e2af4af53523c50c37e7e7d15ba5c7ae11a5a6c9922610537ece03c80";
// The default demo member (kart.mp4, the official tracking-parity clip).
constexpr qint64 kKartBytes = 2295280;
const char* const kKartSha =
        "9852d936955b5dadbcdcceedd8d1b419f060f04bf2e901932eb7a5ebb935eb60";

// Every member the dialog offers (the repository completeness set).
QStringList members() {
    return {"catalog.json",          "bmx_pump_track.mp4",
            "figure_skating.mp4",    "kart.mp4",
            "cycling.mp4",           "modern_home.mp4",
            "waterfall_surfing.mp4", "rooftop_pursuit.mp4"};
}

QString sha256(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return QString();
    QCryptographicHash hash(QCryptographicHash::Sha256);
    if (!hash.addData(&file)) return QString();
    return QString::fromLatin1(hash.result().toHex());
}

// The completeness check is existence-based, so placeholder bytes make a
// valid offline cache; only the real cold run sees genuine media bytes.
bool writeMembers(const QString& dir, const QStringList& names) {
    if (!QDir().mkpath(dir)) return false;
    for (const QString& name : names) {
        QFile file(dir + QStringLiteral("/") + name);
        if (!file.open(QIODevice::WriteOnly)) return false;
        file.write(QByteArray("synthetic ") + name.toUtf8());
    }
    return true;
}

QListWidget* modelList(const Dialog& dialog) {
    return dialog.findChild<QListWidget*>(
            QStringLiteral("multiViewReconModelList"));
}

QStackedWidget* modelStack(const Dialog& dialog) {
    auto* list = modelList(dialog);
    if (list == nullptr) return nullptr;
    for (auto* stack : dialog.findChildren<QStackedWidget*>()) {
        if (stack->count() == list->count()) return stack;
    }
    return nullptr;
}

// The pi4 page widgets carry per-panel objectName suffixes; the prefixes are
// unique within the dialog (the RPC-automation handles).
template <typename T>
T* pi4Widget(const Dialog& dialog, const char* prefix) {
    for (auto* widget : dialog.findChildren<T*>()) {
        if (widget->objectName().startsWith(QLatin1String(prefix))) {
            return widget;
        }
    }
    return nullptr;
}

QComboBox* exampleCombo(const Dialog& dialog) {
    return pi4Widget<QComboBox>(dialog, "mapPi4Example");
}
QLineEdit* videoEdit(const Dialog& dialog) {
    return pi4Widget<QLineEdit>(dialog, "mapPi4Video");
}
QComboBox* inputTypeCombo(const Dialog& dialog) {
    return pi4Widget<QComboBox>(dialog, "mapPi4InputType");
}
QCheckBox* trackingCheck(const Dialog& dialog) {
    return pi4Widget<QCheckBox>(dialog, "mapPi4Tracking");
}
QSpinBox* strideSpin(const Dialog& dialog) {
    return pi4Widget<QSpinBox>(dialog, "mapPi4Stride");
}
QSpinBox* maxFramesSpin(const Dialog& dialog) {
    return pi4Widget<QSpinBox>(dialog, "mapPi4MaxFrames");
}
QSpinBox* queryFrameSpin(const Dialog& dialog) {
    return pi4Widget<QSpinBox>(dialog, "mapPi4QueryFrame");
}

// The pi4 page is the stacked-widget page containing the example combo (the
// combo itself is parented to its own row widget); its unnamed combo / line
// edit are the checkpoint row (Custom GGUF).
QWidget* pi4Page(const Dialog& dialog) {
    auto* combo = exampleCombo(dialog);
    if (combo == nullptr) return nullptr;
    for (auto* stack : dialog.findChildren<QStackedWidget*>()) {
        for (int i = 0; i < stack->count(); ++i) {
            QWidget* page = stack->widget(i);
            if (page->isAncestorOf(combo)) return page;
        }
    }
    return nullptr;
}
QComboBox* modelCombo(const Dialog& dialog) {
    auto* page = pi4Page(dialog);
    if (page == nullptr) return nullptr;
    for (auto* combo : page->findChildren<QComboBox*>()) {
        if (combo->objectName().isEmpty()) return combo;
    }
    return nullptr;
}
QLineEdit* customModelEdit(const Dialog& dialog) {
    auto* page = pi4Page(dialog);
    if (page == nullptr) return nullptr;
    for (auto* edit : page->findChildren<QLineEdit*>()) {
        if (edit->objectName().isEmpty()) return edit;
    }
    return nullptr;
}

QPushButton* sampleButton(const Dialog& dialog) {
    for (auto* button : dialog.findChildren<QPushButton*>()) {
        if (button->property("ecvRole").toString() ==
            QStringLiteral("sample-data")) {
            return button;
        }
    }
    return nullptr;
}

// The shared Use-test-data scene combo is the one whose last row is the
// official Pi4 example bundle.
QComboBox* sceneCombo(const Dialog& dialog) {
    for (auto* combo : dialog.findChildren<QComboBox*>()) {
        if (combo->count() > 0 &&
            combo->itemText(combo->count() - 1) ==
                    QStringLiteral("Pi4 example videos (official)")) {
            return combo;
        }
    }
    return nullptr;
}

// Shows the pi4 page exactly as the user navigates to it (the model-list row
// drives the stacked page, which every fill targets).
bool showPi4Page(Dialog& dialog) {
    auto* list = modelList(dialog);
    if (list == nullptr) return false;
    for (int i = 0; i < list->count(); ++i) {
        if (list->item(i)->text() == QStringLiteral("pi4")) {
            list->setCurrentRow(i);
            return true;
        }
    }
    return false;
}

// The plugin populates every page's checkpoint combo when the dialog opens
// (qMultiViewRecon.cpp -> refreshModelList); the run path then needs a model,
// so the offline tests select "Custom path..." with an existing file.
bool prepare(Dialog& dialog, const QString& modelFile) {
    dialog.refreshModelList();
    if (!showPi4Page(dialog)) return false;
    auto* combo = modelCombo(dialog);
    auto* custom = customModelEdit(dialog);
    if (combo == nullptr || custom == nullptr || combo->count() == 0) {
        return false;
    }
    combo->setCurrentIndex(combo->count() - 1);
    custom->setText(modelFile);
    return true;
}

struct Pi4State {
    QString video;
    int inputType = -1;
    bool tracking = false;
    int stride = 0;
    int maxFrames = 0;
    int queryFrame = -1;
    int example = -1;
};

Pi4State state(const Dialog& dialog) {
    Pi4State s;
    s.video = videoEdit(dialog)->text();
    s.inputType = inputTypeCombo(dialog)->currentIndex();
    s.tracking = trackingCheck(dialog)->isChecked();
    s.stride = strideSpin(dialog)->value();
    s.maxFrames = maxFramesSpin(dialog)->value();
    s.queryFrame = queryFrameSpin(dialog)->value();
    s.example = exampleCombo(dialog)->currentIndex();
    return s;
}

// Official load_example: Video input, tracking on, query frame 0, the catalog
// stride and the 150-frame limit, with the cached clip path.
bool presetMatches(const Pi4State& s, int index, const QString& extract) {
    const auto& example = multiViewReconPi4Examples()[index];
    return s.example == index && s.inputType == 0 && s.tracking &&
           s.queryFrame == 0 && s.maxFrames == 150 &&
           s.stride == example.stride &&
           s.video == extract + QStringLiteral("/") +
                              QString::fromLatin1(example.file);
}

bool hasError(const QStringList& messages) {
    for (const QString& message : messages) {
        if (message.startsWith(QStringLiteral("[Error]"))) return true;
    }
    return false;
}

// Runs the event loop until the repository settles one preparation of the
// Pi4 bundle (or the deadline); returns whether it settled at all.
bool waitReady(bool* success, int timeoutMs) {
    auto& repo = Repository::instance();
    QEventLoop loop;
    bool settled = false;
    QObject::connect(&repo, &Repository::datasetReady, &loop,
                     [&](bool ok, Dataset kind) {
                         if (kind != kKind) return;
                         *success = ok;
                         settled = true;
                         loop.quit();
                     });
    QTimer deadline;
    deadline.setSingleShot(true);
    QObject::connect(&deadline, &QTimer::timeout, &loop, [&] {
        repo.cancelDownload();
        loop.quit();
    });
    deadline.start(timeoutMs);
    if (!settled) loop.exec();
    deadline.stop();
    return settled;
}

// Real cold-download validation; see the file comment.
int testRealSampleCache(const QString& root, ConsoleCapture& console) {
    if (root.isEmpty() || QDir(root).exists()) {
        std::fprintf(stderr,
                     "Real cold-cache validation requires a data root that "
                     "does not exist yet\n");
        return 1;
    }
    qputenv("CLOUDVIEWER_DATA_ROOT", root.toUtf8());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       QDir(root).filePath("settings"));
    auto& repo = Repository::instance();
    int failures = 0;
    const auto check = [&](bool ok, const char* reason) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", reason);
            ++failures;
        }
    };
    const QString extract = Repository::extractPath(kKind);
    const QString archive = Repository::zipPath(kKind);
    check(!repo.isDatasetAvailable(kKind) && !QFileInfo::exists(archive) &&
                  !QDir(extract).exists(),
          "The cold data root must contain neither the example members nor "
          "the ZIP");
    if (!QDir().mkpath(root)) return 1;
    // The run path needs a checkpoint; a placeholder stands in (the signal is
    // captured, nothing is inferred).
    const QString placeholder = QDir(root).filePath("model_placeholder.gguf");
    {
        QFile file(placeholder);
        check(file.open(QIODevice::WriteOnly),
              "Failed to write the checkpoint placeholder");
        file.write("GGUF placeholder");
    }
    int ready = 0, downloads = 0, runs = 0;
    bool success = false;
    Settings requested;
    QEventLoop loop;
    QObject::connect(&repo, &Repository::downloadFinished, &loop,
                     [&](bool ok, Dataset kind) {
                         if (kind == kKind && ok) ++downloads;
                     });
    QObject::connect(&repo, &Repository::downloadLogMessage, &loop,
                     [](const QString& message) {
                         std::fprintf(stderr, "%s\n",
                                      message.toUtf8().constData());
                     });
    QObject::connect(&repo, &Repository::datasetReady, &loop,
                     [&](bool ok, Dataset kind) {
                         if (kind != kKind) return;
                         ++ready;
                         success = ok;
                         loop.quit();
                     });
    QTimer deadline;
    deadline.setSingleShot(true);
    QObject::connect(&deadline, &QTimer::timeout, &loop, [&] {
        repo.cancelDownload();
        loop.quit();
    });
    // The public link may be slow; the deadline only bounds a stall.
    deadline.start(90 * 60 * 1000);
    Dialog dialog;
    check(prepare(dialog, placeholder), "Failed to prepare the pi4 page");
    check(videoEdit(dialog)->text().isEmpty(),
          "Old settings must not autofill a video path into a cold root");
    exampleCombo(dialog)->setCurrentIndex(2);  // kart.mp4 (default demo)
    QPushButton* sample = sampleButton(dialog);
    const int messagesBefore = console.messages.size();
    check(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                    Qt::DirectConnection),
          "Invoke the real example Load widget path");
    check(videoEdit(dialog)->text().isEmpty(),
          "A cache miss must not fill a path before the download settles");
    check(!hasError(console.messages.mid(messagesBefore)),
          "A recoverable cache miss must start the shared preparation "
          "without an Error log");
    check(sample != nullptr && !sample->isEnabled(),
          "The sample action must be disabled while its download runs");
    if (ready == 0) loop.exec();
    deadline.stop();
    check(success && ready == 1 && downloads == 1,
          "One real cold download must settle once through datasetReady");
    if (!success) return 1;
    check(QFileInfo(archive).size() == kZipBytes &&
                  sha256(archive) == QString::fromLatin1(kZipSha),
          "Retain the release ZIP with its pinned size and digest");
    for (const QString& member : members()) {
        const QString path = Repository::findDatasetFile(kKind, member);
        check(!path.isEmpty() && QFileInfo(path).size() > 0,
              "Every catalog member must be extracted and resolvable");
    }
    const QString kart =
            Repository::findDatasetFile(kKind, QStringLiteral("kart.mp4"));
    check(QFileInfo(kart).size() == kKartBytes &&
                  sha256(kart) == QString::fromLatin1(kKartSha),
          "The extracted demo member must match the independently pinned "
          "manifest digest");
    // catalog.json inside the archive pins the per-example stride presets the
    // dialog carries (the official Space catalog).
    {
        QFile file(Repository::findDatasetFile(kKind,
                                               QStringLiteral("catalog.json")));
        QJsonParseError error{};
        const QJsonDocument doc =
                file.open(QIODevice::ReadOnly)
                        ? QJsonDocument::fromJson(file.readAll(), &error)
                        : QJsonDocument();
        check(!doc.isNull() && doc.isArray(),
              "The extracted catalog.json must parse as the official "
              "catalog array");
        const QJsonArray catalog = doc.array();
        const auto& examples = multiViewReconPi4Examples();
        check(catalog.size() == examples.size(),
              "The dialog must expose every official example");
        for (int i = 0; i < examples.size() && i < catalog.size(); ++i) {
            const QJsonObject row = catalog.at(i).toObject();
            check(row.value(QStringLiteral("file")).toString() ==
                                  QString::fromLatin1(examples[i].file) &&
                          row.value(QStringLiteral("stride")).toInt() ==
                                  examples[i].stride,
                  "The dialog preset must match the official catalog "
                  "stride");
        }
    }
    check(presetMatches(state(dialog), 2, extract) && QFileInfo::exists(kart),
          "Autofill the real demo clip with its preset after the cold "
          "download");
    check(sample != nullptr && sample->isEnabled(),
          "The sample action must be re-enabled after the preparation");
    // Warm reuse: another example fills synchronously from the cache.
    exampleCombo(dialog)->setCurrentIndex(4);  // modern_home.mp4
    check(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                    Qt::DirectConnection) &&
                  presetMatches(state(dialog), 4, extract) && ready == 1 &&
                  downloads == 1 && !repo.isDownloadInProgress(),
          "Warm-cache reuse must fill synchronously without a second "
          "download");
    // One-click run: the Use-test-data row runs the selected example with
    // Pi4 settings.
    QObject::connect(&dialog, &Dialog::runRequested, &loop,
                     [&](const Settings& settings) {
                         ++runs;
                         requested = settings;
                     });
    auto* scenes = sceneCombo(dialog);
    check(scenes != nullptr, "Missing the Use-test-data scene combo");
    if (scenes != nullptr) scenes->setCurrentIndex(scenes->count() - 1);
    exampleCombo(dialog)->setCurrentIndex(2);
    check(QMetaObject::invokeMethod(&dialog, "onUseTestData",
                                    Qt::DirectConnection),
          "Invoke the real Use test data widget path");
    check(runs == 1 && requested.pi4Input && requested.inputType == 0 &&
                  requested.tracking && requested.queryFrame == 0 &&
                  requested.stride == 2 && requested.maxFrames == 150 &&
                  requested.videoPath == kart &&
                  requested.modelPath == placeholder,
          "Use test data must run the official example with the Pi4 "
          "sampling and tracking settings");
    check(ready == 1 && downloads == 1,
          "A one-click run from the cache must not download again");
    // A missing member is restored from the retained ZIP, offline (the
    // verified ZIP keeps the dataset "available" for preparation; only the
    // extracted set is incomplete).
    check(QFile::remove(kart) &&
                  Repository::findDatasetFile(kKind, QStringLiteral("kart.mp4"))
                          .isEmpty() &&
                  repo.isDatasetAvailable(kKind),
          "Removing a member must make the extracted set incomplete while the "
          "retained ZIP stays available");
    check(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                    Qt::DirectConnection),
          "Re-invoke the example Load path on a damaged cache");
    check(presetMatches(state(dialog), 2, extract) && QFileInfo::exists(kart) &&
                  QFileInfo(kart).size() == kKartBytes &&
                  sha256(kart) == QString::fromLatin1(kKartSha) && ready == 2 &&
                  downloads == 1 && !repo.isDownloadInProgress(),
          "The retained ZIP must restore a missing member offline and "
          "autofill it again");
    dialog.show();
    check(modelList(dialog)->currentItem() != nullptr &&
                  modelList(dialog)->currentItem()->text() ==
                          QStringLiteral("pi4") &&
                  videoEdit(dialog)->text() == kart,
          "The pi4 page must be the one showing the filled example");
    dialog.close();
    std::puts(QJsonDocument(
                      QJsonObject{
                              {"kind",
                               "real-qt-pi4-sample-cache-not-"
                               "native-material"},
                              {"qpa_platform", QGuiApplication::platformName()},
                              {"qt_version", QString::fromLatin1(qVersion())},
                              {"data_root", root},
                              {"video", kart},
                              {"zip_sha256", QString::fromLatin1(kZipSha)},
                              {"kart_sha256", QString::fromLatin1(kKartSha)},
                              {"ready_count", ready},
                              {"downloads", downloads},
                              {"runs", runs},
                              {"failures", failures}})
                      .toJson(QJsonDocument::Compact)
                      .constData());
    return failures ? 1 : 0;
}

class MultiViewReconDialogPi4Test : public ::testing::Test {
protected:
    QTemporaryDir tmp;
    ConsoleCapture console;
    QString extract;
    QString modelFile;
    static QNetworkProxy savedProxy;
    static bool proxySaved;

    void SetUp() override {
        ASSERT_TRUE(tmp.isValid());
        CVLog::RegisterInstance(&console);
        qputenv("CLOUDVIEWER_DATA_ROOT", tmp.path().toUtf8());
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           tmp.filePath("settings"));
        if (!proxySaved) {
            savedProxy = QNetworkProxy::applicationProxy();
            proxySaved = true;
        }
        extract = Repository::extractPath(kKind);
        ASSERT_TRUE(writeMembers(extract, members()));
        modelFile = tmp.filePath("model.gguf");
        QFile file(modelFile);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        file.write("GGUF placeholder");
    }
    void TearDown() override {
        QNetworkProxy::setApplicationProxy(savedProxy);
        CVLog::RegisterInstance(nullptr);
    }
    // Loopback discard port: no external connection is attempted.
    void blockTransport() {
        QNetworkProxy::setApplicationProxy(QNetworkProxy(
                QNetworkProxy::HttpProxy, QStringLiteral("127.0.0.1"), 9));
    }
};

QNetworkProxy MultiViewReconDialogPi4Test::savedProxy;
bool MultiViewReconDialogPi4Test::proxySaved = false;

TEST_F(MultiViewReconDialogPi4Test, ModelDownloadShowsImmediateProgressUi) {
    blockTransport();  // no external connection is attempted
    Dialog dialog;
    dialog.refreshModelList();
    dialog.show();
    QApplication::processEvents();
    auto* list = modelList(dialog);
    ASSERT_NE(list, nullptr);
    for (int i = 0; i < list->count(); ++i) {
        if (list->item(i)->text() == QStringLiteral("moge3")) {
            list->setCurrentRow(i);
            break;
        }
    }
    ASSERT_EQ(list->currentItem()->text(), QStringLiteral("moge3"));
    auto* progress = dialog.findChild<QProgressBar*>(
            QStringLiteral("multiViewReconProgress"));
    ASSERT_NE(progress, nullptr);
    auto* downloadLabel = dialog.findChild<QLabel*>(
            QStringLiteral("multiViewReconDownloadLabel"));
    ASSERT_NE(downloadLabel, nullptr);
    auto* run =
            dialog.findChild<QPushButton*>(QStringLiteral("multiViewReconRun"));
    ASSERT_NE(run, nullptr);
    auto* cancel = dialog.findChild<QPushButton*>(
            QStringLiteral("multiViewReconCancel"));
    ASSERT_NE(cancel, nullptr);
    auto* downloader = dialog.findChild<ecvModelDownloader*>();
    ASSERT_NE(downloader, nullptr);

    console.messages.clear();
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    ASSERT_TRUE(downloader->isBusy())
            << "Clicking Run with an uncached checkpoint must start the "
               "shared downloader";
    EXPECT_FALSE(run->isEnabled());
    EXPECT_TRUE(cancel->isEnabled());
    EXPECT_TRUE(progress->isVisible());
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 0)
            << "Busy state must be visible before Content-Length arrives";
    EXPECT_TRUE(downloadLabel->isVisible());
    EXPECT_TRUE(downloadLabel->text().contains(
            QStringLiteral("Downloading moge3-q8_0.gguf")))
            << downloadLabel->text().toStdString();
    EXPECT_TRUE(console.messages.join(QStringLiteral("\n"))
                        .contains(QStringLiteral("starting the download")));

    ASSERT_TRUE(QMetaObject::invokeMethod(
            downloader, "progress", Qt::DirectConnection,
            Q_ARG(qint64, 1048576), Q_ARG(qint64, 4194304)));
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 100);
    EXPECT_EQ(progress->value(), 25);
    EXPECT_TRUE(progress->isTextVisible());
    EXPECT_TRUE(progress->format().contains(
            QStringLiteral("1.0 MB / 4.0 MB (25%)")))
            << progress->format().toStdString();
    EXPECT_TRUE(downloadLabel->text().contains(
            QStringLiteral("moge3-q8_0.gguf")))
            << downloadLabel->text().toStdString();
    EXPECT_FALSE(downloadLabel->text().contains(QStringLiteral("25%")))
            << "Size and percentage belong in the progress bar, not the "
               "label";
    cancel->click();
    EXPECT_FALSE(downloader->isBusy());
    EXPECT_TRUE(run->isEnabled());
    EXPECT_FALSE(cancel->isEnabled());
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 100);
    EXPECT_EQ(progress->value(), 0);
    EXPECT_TRUE(downloadLabel->text().isEmpty());
    const QString downloadLog = console.messages.join(QStringLiteral("\n"));
    EXPECT_TRUE(
            downloadLog.contains(QStringLiteral("Model download cancelled")))
            << downloadLog.toStdString();
    EXPECT_FALSE(hasError(console.messages))
            << "A user cancel is not an Error: " << downloadLog.toStdString();
    dialog.close();
    QApplication::processEvents();
}

TEST_F(MultiViewReconDialogPi4Test,
       CompletedRunSettlesProgressAtHundredPercent) {
    Dialog dialog;
    dialog.refreshModelList();
    auto* progress = dialog.findChild<QProgressBar*>(
            QStringLiteral("multiViewReconProgress"));
    ASSERT_NE(progress, nullptr);
    auto* status =
            dialog.findChild<QLabel*>(QStringLiteral("multiViewReconStatus"));
    ASSERT_NE(status, nullptr);
    dialog.setRunning(true);
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 0)
            << "A run starts in the busy state until the first stage step";
    dialog.setProgress(2, 4);
    EXPECT_EQ(progress->maximum(), 100);
    EXPECT_EQ(progress->value(), 50);
    dialog.setRunning(false);
    EXPECT_EQ(progress->value(), 50)
            << "Leaving the running state must not reset the bar to 0%";
    dialog.setTaskFinished(true);
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 100);
    EXPECT_EQ(progress->value(), 100);
    EXPECT_EQ(status->text(), QStringLiteral("Done"));
    dialog.setRunning(true);
    dialog.setTaskFinished(false);
    EXPECT_EQ(progress->value(), 0);
    dialog.setRunning(false);
    dialog.close();
    QApplication::processEvents();
}

TEST_F(MultiViewReconDialogPi4Test,
       LoadExampleFillsCachedVideoAndCatalogPreset) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    auto* examples = exampleCombo(dialog);
    ASSERT_NE(examples, nullptr);
    EXPECT_EQ(examples->count(),
              static_cast<int>(multiViewReconPi4Examples().size()));
    EXPECT_EQ(examples->currentData().toString(),
              QStringLiteral("figure_skating.mp4"));
    EXPECT_TRUE(videoEdit(dialog)->text().isEmpty())
            << "Nothing is loaded before an example is chosen";
    const auto& catalog = multiViewReconPi4Examples();
    // examples/catalog.json cover_frame column (official Space catalog).
    const int coverFrames[] = {30, 30, 30, 30, 30, 30, 210};
    ASSERT_EQ(catalog.size(), 7);
    for (int i = 0; i < catalog.size(); ++i) {
        examples->setCurrentIndex(i);
        ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                              Qt::DirectConnection));
        EXPECT_TRUE(presetMatches(state(dialog), i, extract))
                << "Example " << catalog[i].file
                << " must fill its cached "
                   "clip with the official preset";
        EXPECT_EQ(catalog[i].coverFrame, coverFrames[i]);
    }
    EXPECT_FALSE(Repository::instance().isDownloadInProgress())
            << "A complete cache must never start a download";
    EXPECT_FALSE(hasError(console.messages))
            << "A cached load must not log an Error: "
            << console.messages.join(QStringLiteral(" | ")).toStdString();
    EXPECT_NE(modelList(dialog)->currentItem(), nullptr);
    EXPECT_EQ(modelList(dialog)->currentItem()->text(), QStringLiteral("pi4"));
}

// The pi4 page must inherit the checkpoint's official confidence floor
// (0.05 from the shared model catalog), not the generic 0.67 placeholder.
TEST_F(MultiViewReconDialogPi4Test, Pi4PageAppliesOfficialConfidenceFloor) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    QWidget* page = pi4Page(dialog);
    ASSERT_NE(page, nullptr);
    QDoubleSpinBox* minConf = nullptr;
    for (auto* spin : page->findChildren<QDoubleSpinBox*>()) {
        if (spin->objectName().startsWith(QStringLiteral("mapMinConf"))) {
            minConf = spin;
            break;
        }
    }
    ASSERT_NE(minConf, nullptr);
    EXPECT_DOUBLE_EQ(minConf->value(), 0.05);
}

// The one-click chrome toggle lives on the pi4 page (never in the render
// window): live from construction (a pre-run click records the wanted
// state), forwards user clicks as pi4ChromeVisibilityRequested, and syncs
// back without re-emitting.
TEST_F(MultiViewReconDialogPi4Test, Pi4ChromeToggleForwardsAndSyncs) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    auto* toggle =
            dialog.findChild<QPushButton*>(QStringLiteral("pi4ChromeToggle"));
    ASSERT_NE(toggle, nullptr);
    EXPECT_TRUE(toggle->isCheckable());
    EXPECT_TRUE(toggle->isEnabled())
            << "A disabled toggle reads as a missing control before a run";
    EXPECT_TRUE(dialog.pi4ChromeWanted());

    int emissions = 0;
    bool lastVisible = true;
    QObject::connect(&dialog, &Dialog::pi4ChromeVisibilityRequested,
                     [&](bool visible) {
                         ++emissions;
                         lastVisible = visible;
                     });

    toggle->click();  // pre-run: the choice is remembered for the studio
    EXPECT_EQ(emissions, 1);
    EXPECT_FALSE(lastVisible);
    EXPECT_FALSE(dialog.pi4ChromeWanted());
    EXPECT_EQ(toggle->text(), QStringLiteral("Show Pi4 UI"));

    dialog.setPi4ChromeVisible(true);  // the plugin's first studio sync
    EXPECT_TRUE(toggle->isChecked());
    EXPECT_EQ(toggle->text(), QStringLiteral("Hide Pi4 UI"));
    EXPECT_EQ(emissions, 1) << "Programmatic sync must not loop back";

    toggle->click();  // the user hides the chrome from the pi4 page
    EXPECT_EQ(emissions, 2);
    EXPECT_FALSE(lastVisible);

    dialog.setPi4ChromeVisible(false);
    EXPECT_FALSE(toggle->isChecked());
    EXPECT_EQ(toggle->text(), QStringLiteral("Show Pi4 UI"));
    EXPECT_EQ(emissions, 2) << "blockSignals guard: no echo emission";

    dialog.setPi4ChromeVisible(true);
    EXPECT_TRUE(toggle->isChecked());
    EXPECT_EQ(toggle->text(), QStringLiteral("Hide Pi4 UI"));
    EXPECT_EQ(emissions, 2);
}

// The sampling hint spans both form columns and keeps its wrapped height:
// at a narrow dialog the wrapped lines must not collide with the next row.
TEST_F(MultiViewReconDialogPi4Test, Pi4SamplingHintSpansAndNeverCollides) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    dialog.resize(760, 720);
    dialog.show();
    QApplication::processEvents();
    QApplication::processEvents();
    QLabel* hint = nullptr;
    QComboBox* example = nullptr;
    for (QLabel* l : dialog.findChildren<QLabel*>()) {
        if (l->objectName().startsWith(QStringLiteral("mapPi4SamplingHint")))
            hint = l;
    }
    for (QComboBox* c : dialog.findChildren<QComboBox*>()) {
        if (c->objectName().startsWith(QStringLiteral("mapPi4Example")))
            example = c;
    }
    ASSERT_NE(hint, nullptr);
    ASSERT_NE(example, nullptr);
    ASSERT_GT(hint->width(), 0);
    EXPECT_GT(hint->width(), hint->parentWidget()->width() / 2)
            << "The hint must span the form, not sit in the field column";
    EXPECT_GE(hint->height(), hint->heightForWidth(hint->width()))
            << "Wrapped hint height must cover every wrapped line";
    QWidget* page = hint->parentWidget();
    const int nextRowTop = example->mapTo(page, QPoint(0, 0)).y();
    EXPECT_LT(hint->geometry().bottom(), nextRowTop)
            << "The wrapped hint must not overlap the official-example row";
    dialog.hide();
}

TEST_F(MultiViewReconDialogPi4Test,
       UseTestDataRowFillsTheExampleAndRunIsExplicit) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    exampleCombo(dialog)->setCurrentIndex(2);  // kart.mp4
    auto* scenes = sceneCombo(dialog);
    ASSERT_NE(scenes, nullptr);
    ASSERT_EQ(scenes->count(), 14);
    scenes->setCurrentIndex(scenes->count() - 1);
    int runs = 0;
    Settings requested;
    QObject::connect(&dialog, &Dialog::runRequested, &dialog,
                     [&](const Settings& settings) {
                         ++runs;
                         requested = settings;
                     });
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onUseTestData",
                                          Qt::DirectConnection));
    // Filling the sample prepares the data + preview only; inference is a
    // separate, explicit Run (the reported defect: the sample row ran the
    // model immediately).
    EXPECT_EQ(runs, 0);
    EXPECT_TRUE(presetMatches(state(dialog), 2, extract));
    EXPECT_EQ(videoEdit(dialog)->text(), extract + QStringLiteral("/kart.mp4"));
    EXPECT_FALSE(Repository::instance().isDownloadInProgress());
    // The explicit Run consumes the filled pi4 preset.
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    EXPECT_EQ(runs, 1);
    EXPECT_TRUE(requested.pi4Input && requested.inputType == 0);
    EXPECT_EQ(requested.videoPath, extract + QStringLiteral("/kart.mp4"));
    EXPECT_EQ(requested.stride, 2);
    EXPECT_EQ(requested.maxFrames, 150);
    EXPECT_TRUE(requested.tracking);
    EXPECT_EQ(requested.queryFrame, 0);
    EXPECT_EQ(requested.imageSize, MultiViewReconWorker::kPi4ImageSize);
    EXPECT_EQ(requested.resizeMode,
              QString::fromLatin1(MultiViewReconWorker::kPi4ResizeMode));
    EXPECT_EQ(requested.modelPath, modelFile);
    EXPECT_TRUE(requested.imagePaths.isEmpty())
            << "Video input ignores the shared image list";
    // A different preset on the same row fills that example from the cache,
    // still without running.
    exampleCombo(dialog)->setCurrentIndex(6);  // rooftop_pursuit.mp4
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onUseTestData",
                                          Qt::DirectConnection));
    EXPECT_EQ(runs, 1);
    EXPECT_TRUE(presetMatches(state(dialog), 6, extract));
    EXPECT_EQ(videoEdit(dialog)->text(),
              extract + QStringLiteral("/rooftop_pursuit.mp4"));
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    EXPECT_EQ(runs, 2);
    EXPECT_EQ(requested.stride, 2);
    EXPECT_EQ(requested.videoPath,
              extract + QStringLiteral("/rooftop_pursuit.mp4"));
}

TEST_F(MultiViewReconDialogPi4Test,
       TestDataPreparationShowsImmediateProgressAndCanCancel) {
    auto& repo = Repository::instance();
    ASSERT_TRUE(QFile::remove(extract + QStringLiteral("/kart.mp4")));
    blockTransport();
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    dialog.show();
    QApplication::processEvents();
    exampleCombo(dialog)->setCurrentIndex(2);  // kart.mp4
    auto* sample = sampleButton(dialog);
    ASSERT_NE(sample, nullptr);
    auto* progress = dialog.findChild<QProgressBar*>(
            QStringLiteral("multiViewReconProgress"));
    ASSERT_NE(progress, nullptr);
    auto* status =
            dialog.findChild<QLabel*>(QStringLiteral("multiViewReconStatus"));
    ASSERT_NE(status, nullptr);
    auto* run =
            dialog.findChild<QPushButton*>(QStringLiteral("multiViewReconRun"));
    ASSERT_NE(run, nullptr);
    auto* cancel = dialog.findChild<QPushButton*>(
            QStringLiteral("multiViewReconCancel"));
    ASSERT_NE(cancel, nullptr);
    console.messages.clear();
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    ASSERT_TRUE(repo.isDownloadInProgress());
    EXPECT_FALSE(sample->isEnabled());
    EXPECT_FALSE(run->isEnabled());
    EXPECT_TRUE(cancel->isEnabled());
    EXPECT_TRUE(progress->isVisible());
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 0)
            << "Test-data preparation must show busy state immediately";
    EXPECT_TRUE(status->text().contains(QStringLiteral("Preparing")))
            << status->text().toStdString();

    ASSERT_TRUE(QMetaObject::invokeMethod(
            &repo, "downloadProgress", Qt::DirectConnection, Q_ARG(int, 37),
            Q_ARG(QString, QStringLiteral("152 MB / 410 MB (37%)"))));
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 100);
    EXPECT_EQ(progress->value(), 37);
    EXPECT_TRUE(progress->isTextVisible());
    EXPECT_EQ(progress->format(), QStringLiteral("152 MB / 410 MB (37%)"))
            << "The shared test-data byte progress belongs inside the "
               "progress bar";
    EXPECT_TRUE(status->text().contains(QStringLiteral("Downloading")))
            << status->text().toStdString();
    ASSERT_TRUE(QMetaObject::invokeMethod(&repo, "extractionProgress",
                                          Qt::DirectConnection, Q_ARG(int, 2),
                                          Q_ARG(int, 4)));
    EXPECT_EQ(progress->value(), 50);
    EXPECT_TRUE(status->text().contains(QStringLiteral("Extracting")))
            << status->text().toStdString();

    cancel->click();
    EXPECT_FALSE(repo.isDownloadInProgress());
    EXPECT_TRUE(sample->isEnabled());
    EXPECT_TRUE(run->isEnabled());
    EXPECT_FALSE(cancel->isEnabled());
    EXPECT_EQ(progress->minimum(), 0);
    EXPECT_EQ(progress->maximum(), 100);
    EXPECT_EQ(progress->value(), 0);
    EXPECT_TRUE(status->text().isEmpty());
    EXPECT_TRUE(console.messages.join(QStringLiteral("\n"))
                        .contains(QStringLiteral("cancelled")));
    EXPECT_FALSE(hasError(console.messages))
            << console.messages.join(QStringLiteral(" | ")).toStdString();
    QNetworkProxy::setApplicationProxy(savedProxy);
    dialog.close();
}

TEST_F(MultiViewReconDialogPi4Test,
       CacheMissStartsPreparationAndFailureReleasesConsumer) {
    auto& repo = Repository::instance();
    ASSERT_TRUE(QFile::remove(extract + QStringLiteral("/kart.mp4")));
    EXPECT_FALSE(repo.isDatasetAvailable(kKind))
            << "One missing clip must make the bundle incomplete";
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    exampleCombo(dialog)->setCurrentIndex(2);
    QPushButton* sample = sampleButton(dialog);
    ASSERT_NE(sample, nullptr);
    ASSERT_TRUE(sample->isEnabled());
    int readyCalls = 0;
    bool settled = false;
    QObject::connect(&repo, &Repository::datasetReady, &dialog,
                     [&](bool ok, Dataset kind) {
                         if (kind != kKind) return;
                         ++readyCalls;
                         settled = ok;
                     });
    blockTransport();
    console.messages.clear();
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    EXPECT_TRUE(videoEdit(dialog)->text().isEmpty())
            << "A cache miss must not fill a path";
    EXPECT_TRUE(repo.isDownloadInProgress())
            << "The miss must start the shared repository preparation";
    EXPECT_FALSE(sample->isEnabled())
            << "The sample action is disabled while its download runs";
    EXPECT_FALSE(hasError(console.messages))
            << "A recoverable cache miss must not log an Error: "
            << console.messages.join(QStringLiteral(" | ")).toStdString();
    // A repeated click while busy is rejected without a second request.
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    EXPECT_TRUE(repo.isDownloadInProgress());
    // The shared downloader climbs its real retry ladder before it reports
    // a transport failure (~1 minute of backoff on this host); the deadline
    // only bounds a stall.
    ASSERT_TRUE(waitReady(&settled, 180000));
    EXPECT_FALSE(settled) << "The loopback transport must fail";
    EXPECT_EQ(readyCalls, 1) << "Exactly one settlement per accepted call";
    EXPECT_TRUE(videoEdit(dialog)->text().isEmpty());
    EXPECT_TRUE(sample->isEnabled())
            << "A failed preparation must release the sample action";
    EXPECT_TRUE(
            console.messages.join(QStringLiteral("\n"))
                    .contains(QStringLiteral("[Error] Test-data preparation "
                                             "failed")))
            << "A real transport failure keeps the genuine Error path";
    QNetworkProxy::setApplicationProxy(savedProxy);
    // Retry once the member is back: fills synchronously, no download.
    ASSERT_TRUE(writeMembers(extract, {QStringLiteral("kart.mp4")}));
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    EXPECT_TRUE(presetMatches(state(dialog), 2, extract));
    EXPECT_TRUE(readyCalls == 1 && !repo.isDownloadInProgress());
}

TEST_F(MultiViewReconDialogPi4Test, ClosedWindowIgnoresLatePreparation) {
    auto& repo = Repository::instance();
    ASSERT_TRUE(QFile::remove(extract + QStringLiteral("/kart.mp4")));
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    exampleCombo(dialog)->setCurrentIndex(2);
    dialog.show();
    QApplication::processEvents();
    blockTransport();
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    ASSERT_TRUE(repo.isDownloadInProgress());
    dialog.close();  // detaches the sample consumer
    // The bundle becomes complete while the closed window would have been
    // the consumer: nothing may be filled into the closed window.
    ASSERT_TRUE(writeMembers(extract, {QStringLiteral("kart.mp4")}));
    bool settled = true;
    QObject::connect(&repo, &Repository::datasetReady, &dialog,
                     [&](bool ok, Dataset) { settled = ok; });
    repo.ensureDatasetReady(kKind);
    EXPECT_TRUE(settled);
    EXPECT_TRUE(videoEdit(dialog)->text().isEmpty())
            << "A window closed during preparation must not consume the "
               "late result";
    repo.cancelDownload();
    EXPECT_FALSE(repo.isDownloadInProgress());
    EXPECT_TRUE(videoEdit(dialog)->text().isEmpty());
    // Reopening restores the action and a fresh click fills from the cache.
    dialog.show();
    QApplication::processEvents();
    QPushButton* sample = sampleButton(dialog);
    ASSERT_NE(sample, nullptr);
    EXPECT_TRUE(sample->isEnabled())
            << "Reopening must restore the sample action";
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    EXPECT_TRUE(presetMatches(state(dialog), 2, extract));
    dialog.close();
}

// MoGe-2/MoGe-3 are monocular and publish no camera poses or confidence
// map: the shared Use-test-data path must fill the whole ETH3D scene so the
// user can pick any frame, Run feeds exactly the selected image, and
// pose/anchor/BA/confidence controls are disabled for them.
TEST_F(MultiViewReconDialogPi4Test,
       MoGePageFillsAllTestImagesAndRunsSelectedImageView) {
    const QString sceneExtract =
            Repository::extractPath(Dataset::MultiViewReconCourtyard);
    ASSERT_TRUE(writeMembers(sceneExtract + QStringLiteral("/courtyard/images"),
                             {"DSC_0001.jpg", "DSC_0002.jpg", "DSC_0003.jpg"}));
    Dialog dialog;
    dialog.refreshModelList();
    auto* list = modelList(dialog);
    ASSERT_NE(list, nullptr);
    int mogeRow = -1;
    for (int i = 0; i < list->count(); ++i) {
        if (list->item(i)->text() == QStringLiteral("moge3")) {
            mogeRow = i;
            break;
        }
    }
    ASSERT_GE(mogeRow, 0) << "catalog must expose a MoGe-3 page";
    list->setCurrentRow(mogeRow);
    auto* imageList = dialog.findChild<QListWidget*>(
            QStringLiteral("multiViewReconImageList"));
    ASSERT_NE(imageList, nullptr);
    auto* anchor = dialog.findChild<QCheckBox*>(
            QStringLiteral("multiViewReconAnchorRef"));
    ASSERT_NE(anchor, nullptr);
    EXPECT_FALSE(anchor->isEnabled());
    EXPECT_TRUE(anchor->toolTip().contains(QStringLiteral("no camera poses")));
    auto* ba = dialog.findChild<QCheckBox*>(
            QStringLiteral("multiViewReconBundleAdjust"));
    ASSERT_NE(ba, nullptr);
    EXPECT_FALSE(ba->isEnabled());
    auto* refEdit = dialog.findChild<QLineEdit*>(
            QStringLiteral("multiViewReconRefImages"));
    ASSERT_NE(refEdit, nullptr);
    EXPECT_FALSE(refEdit->isEnabled());
    bool disabledMinConf = false;
    for (auto* spin : dialog.findChildren<QDoubleSpinBox*>()) {
        if (!spin->isEnabled() &&
            spin->toolTip().contains(QStringLiteral("no confidence map"))) {
            disabledMinConf = true;
        }
    }
    EXPECT_TRUE(disabledMinConf);
    bool foundOutSizeOriginal = false;
    for (auto* check : dialog.findChildren<QCheckBox*>()) {
        if (check->objectName().startsWith(
                    QStringLiteral("mapOutSizeOriginal")) &&
            check->isEnabled() &&
            check->toolTip().contains(QStringLiteral("--out-size"))) {
            foundOutSizeOriginal = true;
            EXPECT_FALSE(check->isChecked());
        }
    }
    EXPECT_TRUE(foundOutSizeOriginal)
            << "MoGe page must expose the original-image out-size toggle";

    auto* scenes = sceneCombo(dialog);
    ASSERT_NE(scenes, nullptr);
    scenes->setCurrentIndex(0);  // courtyard ETH3D scene
    console.messages.clear();
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onUseTestData",
                                          Qt::DirectConnection));
    EXPECT_EQ(imageList->count(), 3)
            << "Use test data must fill the whole scene for a monocular page "
               "so the user can pick any frame";
    EXPECT_EQ(imageList->item(0)->text(),
              sceneExtract + QStringLiteral("/courtyard/images/DSC_0001.jpg"));
    EXPECT_EQ(imageList->currentRow(), 0)
            << "The first scene image is the default monocular selection";
    const QString moGeLog = console.messages.join(QStringLiteral("\n"));
    EXPECT_FALSE(moGeLog.contains(QStringLiteral("[Warning]")))
            << moGeLog.toStdString();
    EXPECT_TRUE(moGeLog.contains(QStringLiteral("select an image in the list")))
            << moGeLog.toStdString();
    EXPECT_FALSE(hasError(console.messages))
            << console.messages.join(QStringLiteral(" | ")).toStdString();
    EXPECT_FALSE(Repository::instance().isDownloadInProgress());
    bool selectHint = false;
    for (auto* label : dialog.findChildren<QLabel*>()) {
        if (label->text().contains(QStringLiteral("monocular")) &&
            label->text().contains(QStringLiteral("select one image"))) {
            selectHint = true;
        }
    }
    EXPECT_TRUE(selectHint)
            << "The monocular input label must say the selected image is "
               "what Run reconstructs";

    // The offline run path needs a checkpoint: select Custom path... on the
    // MoGe page with the placeholder file (nothing is inferred, the emitted
    // Settings are captured).
    auto* stack = modelStack(dialog);
    ASSERT_NE(stack, nullptr);
    QWidget* mogePage = stack->widget(mogeRow);
    ASSERT_NE(mogePage, nullptr);
    QComboBox* mogeModelCombo = nullptr;
    for (auto* combo : mogePage->findChildren<QComboBox*>()) {
        for (int i = 0; i < combo->count(); ++i) {
            if (combo->itemData(i).toString().contains(
                        QStringLiteral("moge3"))) {
                mogeModelCombo = combo;
                break;
            }
        }
        if (mogeModelCombo != nullptr) break;
    }
    ASSERT_NE(mogeModelCombo, nullptr);
    QLineEdit* mogeCustomPath = nullptr;
    for (auto* edit : mogePage->findChildren<QLineEdit*>()) {
        bool compoundChild = false;
        for (QWidget* parent = edit->parentWidget();
             parent != nullptr && parent != mogePage;
             parent = parent->parentWidget()) {
            if (qobject_cast<QSpinBox*>(parent) != nullptr ||
                qobject_cast<QDoubleSpinBox*>(parent) != nullptr ||
                qobject_cast<QComboBox*>(parent) != nullptr) {
                compoundChild = true;
                break;
            }
        }
        if (!compoundChild) {
            mogeCustomPath = edit;
            break;
        }
    }
    ASSERT_NE(mogeCustomPath, nullptr);
    mogeModelCombo->setCurrentIndex(mogeModelCombo->count() - 1);
    mogeCustomPath->setText(modelFile);

    int runs = 0;
    Settings requested;
    QObject::connect(&dialog, &Dialog::runRequested, &dialog,
                     [&](const Settings& settings) {
                         ++runs;
                         requested = settings;
                     });
    imageList->setCurrentRow(1);
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    ASSERT_EQ(runs, 1);
    ASSERT_EQ(requested.imagePaths.size(), 1);
    EXPECT_EQ(requested.imagePaths.first(),
              sceneExtract + QStringLiteral("/courtyard/images/DSC_0002.jpg"))
            << "Run must reconstruct the image selected in the candidate "
               "list";
    dialog.setRunning(true);
    EXPECT_EQ(imageList->currentRow(), 1)
            << "Starting a monocular run must not reset the selection to "
               "frame 0";
    dialog.setRunning(false);
    imageList->setCurrentRow(2);
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    ASSERT_EQ(runs, 2);
    ASSERT_EQ(requested.imagePaths.size(), 1);
    EXPECT_EQ(requested.imagePaths.first(),
              sceneExtract + QStringLiteral("/courtyard/images/DSC_0003.jpg"))
            << "Changing the selection must change the monocular input";
    EXPECT_FALSE(hasError(console.messages))
            << console.messages.join(QStringLiteral(" | ")).toStdString();

    list->setCurrentRow(0);
    EXPECT_TRUE(anchor->isEnabled())
            << "Posed pages must restore the reference-frame anchor";
    EXPECT_TRUE(refEdit->isEnabled());
    dialog.close();
}

// LoopMap is posed (publishes camera poses) but has no confidence head; its
// page exposes the adaptive refinement-loop controls and the strict/stretch
// preprocessing modes, and Run forwards the loop settings.
TEST_F(MultiViewReconDialogPi4Test,
       LoopMapPageExposesAdaptiveLoopControlsAndRuns) {
    const QString sceneExtract =
            Repository::extractPath(Dataset::MultiViewReconCourtyard);
    ASSERT_TRUE(writeMembers(sceneExtract + QStringLiteral("/courtyard/images"),
                             {"DSC_0001.jpg", "DSC_0002.jpg", "DSC_0003.jpg"}));
    Dialog dialog;
    dialog.refreshModelList();
    auto* list = modelList(dialog);
    ASSERT_NE(list, nullptr);
    int loopRow = -1;
    for (int i = 0; i < list->count(); ++i) {
        if (list->item(i)->text() == QStringLiteral("loopmap")) {
            loopRow = i;
            break;
        }
    }
    ASSERT_GE(loopRow, 0) << "catalog must expose a LoopMap page";
    list->setCurrentRow(loopRow);

    auto* anchor = dialog.findChild<QCheckBox*>(
            QStringLiteral("multiViewReconAnchorRef"));
    ASSERT_NE(anchor, nullptr);
    EXPECT_TRUE(anchor->isEnabled())
            << "LoopMap publishes camera poses, so the reference anchor "
               "applies";
    bool disabledMinConf = false;
    for (auto* spin : dialog.findChildren<QDoubleSpinBox*>()) {
        if (!spin->isEnabled() &&
            spin->toolTip().contains(QStringLiteral("LoopMap publishes no "
                                                    "confidence map"))) {
            disabledMinConf = true;
        }
    }
    EXPECT_TRUE(disabledMinConf);

    auto* stack = modelStack(dialog);
    ASSERT_NE(stack, nullptr);
    QWidget* page = stack->widget(loopRow);
    ASSERT_NE(page, nullptr);
    QComboBox* resizeCombo = nullptr;
    QComboBox* modelCombo = nullptr;
    QSpinBox* maxSteps = nullptr;
    QSpinBox* patience = nullptr;
    QSpinBox* chunkTokens = nullptr;
    QSpinBox* numGpus = nullptr;
    QComboBox* retainedOutputs = nullptr;
    QComboBox* memoryMode = nullptr;
    QComboBox* accelerate = nullptr;
    QComboBox* accelerateBackend = nullptr;
    QComboBox* quantize = nullptr;
    QDoubleSpinBox* cutoff = nullptr;
    QLineEdit* decodeSteps = nullptr;
    QCheckBox* f32Accuracy = nullptr;
    QComboBox* modeCombo = nullptr;
    QCheckBox* decodeAll = nullptr;
    QLineEdit* loopVideoPath = nullptr;
    QDoubleSpinBox* videoFps = nullptr;
    QWidget* slamGroup = nullptr;
    QDoubleSpinBox* slamFps = nullptr;
    QSpinBox* slamMaxKeyframes = nullptr;
    QSpinBox* slamTokenBudget = nullptr;
    QDoubleSpinBox* slamKeyframeHz = nullptr;
    QDoubleSpinBox* slamMinKeyframeHz = nullptr;
    for (auto* combo : page->findChildren<QComboBox*>()) {
        if (combo->findText(QStringLiteral("strict")) >= 0) {
            resizeCombo = combo;
        }
        if (combo->objectName().startsWith(
                    QStringLiteral("mapLoopRetainedOutputs"))) {
            retainedOutputs = combo;
        }
        if (combo->objectName().startsWith(
                    QStringLiteral("mapLoopMemoryMode"))) {
            memoryMode = combo;
        }
        if (combo->objectName().startsWith(
                    QStringLiteral("mapLoopAccelerate")) &&
            !combo->objectName().startsWith(
                    QStringLiteral("mapLoopAccelerateBackend"))) {
            accelerate = combo;
        }
        if (combo->objectName().startsWith(
                    QStringLiteral("mapLoopAccelerateBackend"))) {
            accelerateBackend = combo;
        }
        if (combo->objectName().startsWith(
                    QStringLiteral("mapLoopQuantizeWeights"))) {
            quantize = combo;
        }
        if (combo->objectName().startsWith(QStringLiteral("mapLoopMode"))) {
            modeCombo = combo;
        }
        for (int i = 0; i < combo->count(); ++i) {
            if (combo->itemData(i).toString().contains(
                        QStringLiteral("loopmap"))) {
                modelCombo = combo;
                break;
            }
        }
    }
    for (auto* spin : page->findChildren<QSpinBox*>()) {
        if (spin->objectName().startsWith(QStringLiteral("mapLoopMaxSteps"))) {
            maxSteps = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopPatience"))) {
            patience = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopChunkTokens"))) {
            chunkTokens = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopNumGpus"))) {
            numGpus = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopSlamMaxKeyframes"))) {
            slamMaxKeyframes = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopSlamTokenBudget"))) {
            slamTokenBudget = spin;
        }
    }
    for (auto* edit : page->findChildren<QLineEdit*>()) {
        if (edit->objectName().startsWith(
                    QStringLiteral("mapLoopDecodeSteps"))) {
            decodeSteps = edit;
        }
        if (edit->objectName().startsWith(QStringLiteral("mapLoopVideo")) &&
            !edit->objectName().startsWith(QStringLiteral("mapLoopVideoFps"))) {
            loopVideoPath = edit;
        }
    }
    for (auto* check : page->findChildren<QCheckBox*>()) {
        if (check->objectName().startsWith(
                    QStringLiteral("mapLoopF32Accuracy"))) {
            f32Accuracy = check;
        }
        if (check->objectName().startsWith(
                    QStringLiteral("mapLoopDecodeAll"))) {
            decodeAll = check;
        }
    }
    for (auto* spin : page->findChildren<QDoubleSpinBox*>()) {
        if (spin->objectName().startsWith(QStringLiteral("mapLoopCutoff"))) {
            cutoff = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopVideoFps"))) {
            videoFps = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopSlamFps"))) {
            slamFps = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopSlamKeyframeHz"))) {
            slamKeyframeHz = spin;
        } else if (spin->objectName().startsWith(
                           QStringLiteral("mapLoopSlamMinKeyframeHz"))) {
            slamMinKeyframeHz = spin;
        }
    }
    for (auto* widget : page->findChildren<QWidget*>()) {
        if (widget->objectName().startsWith(
                    QStringLiteral("mapLoopSlamGroup"))) {
            slamGroup = widget;
        }
    }
    ASSERT_NE(resizeCombo, nullptr);
    ASSERT_NE(modelCombo, nullptr);
    ASSERT_NE(maxSteps, nullptr);
    ASSERT_NE(patience, nullptr);
    ASSERT_NE(cutoff, nullptr);
    ASSERT_NE(memoryMode, nullptr);
    ASSERT_NE(accelerate, nullptr);
    ASSERT_NE(accelerateBackend, nullptr);
    ASSERT_NE(quantize, nullptr);
    ASSERT_NE(chunkTokens, nullptr);
    ASSERT_NE(numGpus, nullptr);
    ASSERT_NE(retainedOutputs, nullptr);
    ASSERT_NE(decodeSteps, nullptr);
    ASSERT_NE(f32Accuracy, nullptr);
    ASSERT_NE(modeCombo, nullptr);
    ASSERT_NE(decodeAll, nullptr);
    ASSERT_NE(loopVideoPath, nullptr);
    ASSERT_NE(videoFps, nullptr);
    ASSERT_NE(slamGroup, nullptr);
    ASSERT_NE(slamFps, nullptr);
    ASSERT_NE(slamMaxKeyframes, nullptr);
    ASSERT_NE(slamTokenBudget, nullptr);
    ASSERT_NE(slamKeyframeHz, nullptr);
    ASSERT_NE(slamMinKeyframeHz, nullptr);
    EXPECT_EQ(resizeCombo->findText(QStringLiteral("strict")), 0);
    EXPECT_GE(resizeCombo->findText(QStringLiteral("crop_resize")), 0);
    EXPECT_GE(resizeCombo->findText(QStringLiteral("stretch")), 0);
    EXPECT_EQ(resizeCombo->currentText(), QStringLiteral("strict"));
    EXPECT_EQ(maxSteps->value(), 32);
    EXPECT_EQ(maxSteps->minimum(), 1);
    EXPECT_EQ(maxSteps->maximum(), 64);
    EXPECT_DOUBLE_EQ(cutoff->value(), 0.2);
    EXPECT_EQ(patience->value(), 1);
    EXPECT_TRUE(decodeSteps->text().isEmpty());
    EXPECT_TRUE(f32Accuracy->isChecked());
    EXPECT_EQ(accelerate->currentData().toString(), QStringLiteral("auto"));
    EXPECT_EQ(accelerateBackend->currentData().toString(),
              QStringLiteral("auto"));
    EXPECT_EQ(memoryMode->currentData().toString(), QStringLiteral("auto"));
    for (const char* value : {"auto", "triton", "pytorch"}) {
        EXPECT_GE(accelerateBackend->findData(QString::fromLatin1(value)), 0)
                << "accelerate backend " << value;
    }
    for (const char* value :
         {"auto", "balanced", "sparse", "low_vram", "off"}) {
        EXPECT_GE(accelerate->findData(QString::fromLatin1(value)), 0)
                << "accelerate preset " << value;
    }
    for (const char* value : {"auto", "on", "offload", "low_vram", "off"}) {
        EXPECT_GE(memoryMode->findData(QString::fromLatin1(value)), 0)
                << "memory preset " << value;
    }
    for (int value : {-1, 0, 1}) {
        EXPECT_GE(quantize->findData(value), 0) << "quantize_weights " << value;
    }
    EXPECT_EQ(quantize->currentData().toInt(), -1);
    EXPECT_EQ(chunkTokens->value(), 0);
    EXPECT_EQ(chunkTokens->specialValueText(), QStringLiteral("Auto"));
    EXPECT_EQ(numGpus->value(), 1);
    EXPECT_EQ(numGpus->minimum(), 1);
    EXPECT_EQ(numGpus->maximum(), 16);
    EXPECT_EQ(retainedOutputs->currentText(), QStringLiteral("auto"));
    // Demo-aligned controls: Reconstruction mode by default, SLAM group
    // hidden, video sampling slider in 0.5-10 fps.
    EXPECT_EQ(modeCombo->count(), 2);
    EXPECT_EQ(modeCombo->currentText(), QStringLiteral("Reconstruction"));
    EXPECT_EQ(modeCombo->itemText(1), QStringLiteral("SLAM (keyframes)"));
    // Official demo default: Decode all passes is on and the extra decoded
    // passes list stays disabled until the user unticks it.
    EXPECT_TRUE(decodeAll->isChecked());
    EXPECT_FALSE(decodeSteps->isEnabled());
    EXPECT_TRUE(loopVideoPath->text().isEmpty());
    EXPECT_DOUBLE_EQ(videoFps->value(), 1.0);
    EXPECT_DOUBLE_EQ(videoFps->minimum(), 0.5);
    EXPECT_DOUBLE_EQ(videoFps->maximum(), 10.0);
    EXPECT_TRUE(slamGroup->isHidden());
    EXPECT_DOUBLE_EQ(slamFps->value(), 20.0);
    EXPECT_EQ(slamMaxKeyframes->value(), 200);
    EXPECT_EQ(slamTokenBudget->value(), 1147968);
    EXPECT_DOUBLE_EQ(slamKeyframeHz->value(), 0.0);
    EXPECT_DOUBLE_EQ(slamMinKeyframeHz->value(), 0.0);
    EXPECT_TRUE(chunkTokens->isEnabled());
    EXPECT_TRUE(retainedOutputs->isEnabled());
    memoryMode->setCurrentIndex(memoryMode->findData(QStringLiteral("off")));
    EXPECT_FALSE(chunkTokens->isEnabled());
    EXPECT_FALSE(retainedOutputs->isEnabled());
    memoryMode->setCurrentIndex(memoryMode->findData(QStringLiteral("on")));
    EXPECT_TRUE(chunkTokens->isEnabled());
    EXPECT_TRUE(retainedOutputs->isEnabled());
    maxSteps->setValue(12);
    cutoff->setValue(0.35);
    patience->setValue(2);
    decodeAll->setChecked(false);
    EXPECT_TRUE(decodeSteps->isEnabled());
    decodeSteps->setText(QStringLiteral("4,8"));
    f32Accuracy->setChecked(false);
    accelerate->setCurrentIndex(accelerate->findData(QStringLiteral("sparse")));
    accelerateBackend->setCurrentIndex(
            accelerateBackend->findData(QStringLiteral("pytorch")));
    quantize->setCurrentIndex(quantize->findData(1));
    chunkTokens->setValue(32768);
    numGpus->setValue(2);
    retainedOutputs->setCurrentIndex(
            retainedOutputs->findText(QStringLiteral("none")));

    QLineEdit* customPath = nullptr;
    for (auto* edit : page->findChildren<QLineEdit*>()) {
        bool compoundChild = false;
        for (QWidget* parent = edit->parentWidget();
             parent != nullptr && parent != page;
             parent = parent->parentWidget()) {
            if (qobject_cast<QSpinBox*>(parent) != nullptr ||
                qobject_cast<QDoubleSpinBox*>(parent) != nullptr ||
                qobject_cast<QComboBox*>(parent) != nullptr) {
                compoundChild = true;
                break;
            }
        }
        if (!compoundChild &&
            !edit->objectName().startsWith(QStringLiteral("mapLoop"))) {
            customPath = edit;
            break;
        }
    }
    ASSERT_NE(customPath, nullptr);
    modelCombo->setCurrentIndex(modelCombo->count() - 1);
    customPath->setText(modelFile);

    auto* scenes = sceneCombo(dialog);
    ASSERT_NE(scenes, nullptr);
    scenes->setCurrentIndex(0);
    console.messages.clear();
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onUseTestData",
                                          Qt::DirectConnection));
    auto* imageList = dialog.findChild<QListWidget*>(
            QStringLiteral("multiViewReconImageList"));
    ASSERT_NE(imageList, nullptr);
    EXPECT_EQ(imageList->count(), 3)
            << "Use test data must fill the multi-view scene images";
    EXPECT_FALSE(hasError(console.messages))
            << console.messages.join(QStringLiteral(" | ")).toStdString();

    int runs = 0;
    Settings requested;
    QObject::connect(&dialog, &Dialog::runRequested, &dialog,
                     [&](const Settings& settings) {
                         ++runs;
                         requested = settings;
                     });
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    ASSERT_EQ(runs, 1);
    EXPECT_EQ(requested.loopMaxSteps, 12);
    EXPECT_DOUBLE_EQ(requested.loopCutoff, 0.35);
    EXPECT_EQ(requested.loopPatience, 2);
    EXPECT_EQ(requested.loopDecodeSteps, std::vector<int>({4, 8}));
    EXPECT_FALSE(requested.loopF32Accuracy);
    EXPECT_EQ(requested.loopAccelerate, QStringLiteral("sparse"));
    EXPECT_EQ(requested.loopAccelerateBackend, QStringLiteral("pytorch"));
    EXPECT_EQ(requested.loopMemoryPreset, QStringLiteral("on"));
    EXPECT_EQ(requested.loopQuantizeWeights, 1);
    EXPECT_EQ(requested.loopChunkTokens, 32768);
    EXPECT_EQ(requested.loopRetainedOutputs, 2);
    EXPECT_EQ(requested.loopNumGpus, 2);
    EXPECT_FALSE(requested.loopDecodeAll);
    EXPECT_FALSE(requested.loopSlam);
    EXPECT_TRUE(requested.loopVideoPath.isEmpty());
    EXPECT_DOUBLE_EQ(requested.loopVideoFps, 1.0);
    EXPECT_DOUBLE_EQ(requested.loopSlamFps, 20.0);
    EXPECT_EQ(requested.loopSlamMaxKeyframes, 200);
    EXPECT_EQ(requested.loopSlamTokenBudget, 1147968LL);
    EXPECT_DOUBLE_EQ(requested.loopSlamKeyframeHz, 0.0);
    EXPECT_DOUBLE_EQ(requested.loopSlamMinKeyframeHz, 0.0);
    EXPECT_EQ(requested.resizeMode, QStringLiteral("strict"));
    EXPECT_FALSE(requested.imagePaths.isEmpty());

    // Demo-aligned toggles: Decode all disables and ignores the extra
    // decoded passes list; SLAM mode reveals the keyframe settings and
    // disables the video subsampling rate.
    decodeAll->setChecked(true);
    EXPECT_FALSE(decodeSteps->isEnabled());
    decodeSteps->setText(QStringLiteral("99"));
    modeCombo->setCurrentIndex(1);
    EXPECT_FALSE(slamGroup->isHidden());
    EXPECT_FALSE(videoFps->isEnabled());
    slamFps->setValue(15.0);
    slamMaxKeyframes->setValue(50);
    slamTokenBudget->setValue(500000);
    slamKeyframeHz->setValue(2.0);
    slamMinKeyframeHz->setValue(0.5);
    int secondRuns = 0;
    Settings second;
    QObject::connect(&dialog, &Dialog::runRequested, &dialog,
                     [&](const Settings& settings) {
                         ++secondRuns;
                         second = settings;
                     });
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    ASSERT_EQ(secondRuns, 1);
    EXPECT_TRUE(second.loopDecodeAll);
    EXPECT_TRUE(second.loopDecodeSteps.empty());
    EXPECT_TRUE(second.loopSlam);
    EXPECT_TRUE(second.loopVideoPath.isEmpty());
    EXPECT_DOUBLE_EQ(second.loopVideoFps, 1.0);
    EXPECT_DOUBLE_EQ(second.loopSlamFps, 15.0);
    EXPECT_EQ(second.loopSlamMaxKeyframes, 50);
    EXPECT_EQ(second.loopSlamTokenBudget, 500000LL);
    EXPECT_DOUBLE_EQ(second.loopSlamKeyframeHz, 2.0);
    EXPECT_DOUBLE_EQ(second.loopSlamMinKeyframeHz, 0.5);

    // The LoopMap video path persists across sessions like the other
    // loopmap/* preferences (trimmed on save, restored on load).
    const QString videoPath = tmp.filePath(QStringLiteral("clip.mp4"));
    loopVideoPath->setText(QStringLiteral("  ") + videoPath +
                           QStringLiteral("  "));
    dialog.close();

    Dialog reopened;
    reopened.refreshModelList();
    auto* reopenedList = modelList(reopened);
    ASSERT_NE(reopenedList, nullptr);
    int reopenedRow = -1;
    for (int i = 0; i < reopenedList->count(); ++i) {
        if (reopenedList->item(i)->text() == QStringLiteral("loopmap")) {
            reopenedRow = i;
            break;
        }
    }
    ASSERT_GE(reopenedRow, 0);
    reopenedList->setCurrentRow(reopenedRow);
    auto* reopenedStack = modelStack(reopened);
    ASSERT_NE(reopenedStack, nullptr);
    QWidget* reopenedPage = reopenedStack->widget(reopenedRow);
    ASSERT_NE(reopenedPage, nullptr);
    QLineEdit* restoredVideo = nullptr;
    for (auto* edit : reopenedPage->findChildren<QLineEdit*>()) {
        if (edit->objectName().startsWith(QStringLiteral("mapLoopVideo")) &&
            !edit->objectName().startsWith(QStringLiteral("mapLoopVideoFps"))) {
            restoredVideo = edit;
            break;
        }
    }
    ASSERT_NE(restoredVideo, nullptr);
    EXPECT_EQ(restoredVideo->text(), videoPath);
    auto* restoredMaxSteps = pi4Widget<QSpinBox>(reopened, "mapLoopMaxSteps");
    ASSERT_NE(restoredMaxSteps, nullptr);
    EXPECT_EQ(restoredMaxSteps->value(), 12);
    reopened.close();
}

TEST_F(MultiViewReconDialogPi4Test,
       LegacyDemoMaxStepsMigratesToOfficialDefaultOnce) {
    {
        QSettings settings;
        settings.beginGroup(QStringLiteral("qMultiViewRecon"));
        settings.remove(QStringLiteral("loopmap/settingsVersion"));
        settings.setValue(QStringLiteral("loopmap/maxSteps"), 8);
        settings.setValue(QStringLiteral("loopmap/decodeAll"), false);
        settings.endGroup();
    }
    {
        Dialog legacy;
        legacy.refreshModelList();
        auto* spin = pi4Widget<QSpinBox>(legacy, "mapLoopMaxSteps");
        ASSERT_NE(spin, nullptr);
        EXPECT_EQ(spin->value(), 32)
                << "The version-2 demo default 8 must migrate to the "
                   "official AdaptiveStopping default 32";
        auto* decodeAll =
                pi4Widget<QCheckBox>(legacy, "mapLoopDecodeAll");
        auto* decodeSteps =
                pi4Widget<QLineEdit>(legacy, "mapLoopDecodeSteps");
        ASSERT_NE(decodeAll, nullptr);
        ASSERT_NE(decodeSteps, nullptr);
        EXPECT_TRUE(decodeAll->isChecked())
                << "A pre-v4 saved Decode all off must migrate to the official "
                   "default on";
        EXPECT_FALSE(decodeSteps->isEnabled());
        legacy.close();
    }
    {
        QSettings settings;
        settings.beginGroup(QStringLiteral("qMultiViewRecon"));
        EXPECT_EQ(settings.value(QStringLiteral("loopmap/settingsVersion"))
                          .toInt(),
                  4);
        EXPECT_EQ(settings.value(QStringLiteral("loopmap/maxSteps")).toInt(),
                  32);
        EXPECT_TRUE(
                settings.value(QStringLiteral("loopmap/decodeAll")).toBool());
        // An explicit version-4 choice is preserved.
        settings.setValue(QStringLiteral("loopmap/maxSteps"), 8);
        settings.setValue(QStringLiteral("loopmap/decodeAll"), false);
        settings.endGroup();
    }
    {
        Dialog explicitChoice;
        explicitChoice.refreshModelList();
        auto* spin = pi4Widget<QSpinBox>(explicitChoice, "mapLoopMaxSteps");
        ASSERT_NE(spin, nullptr);
        EXPECT_EQ(spin->value(), 8);
        auto* decodeAll =
                pi4Widget<QCheckBox>(explicitChoice, "mapLoopDecodeAll");
        ASSERT_NE(decodeAll, nullptr);
        EXPECT_FALSE(decodeAll->isChecked());
        explicitChoice.close();
    }
}

TEST_F(MultiViewReconDialogPi4Test,
       RpcTransientAutoSaveDoesNotSuppressLaterSaves) {
    const QString transientDir = tmp.filePath("rpc-transient-autosave");
    {
        Dialog dialog;
        dialog.refreshModelList();
        auto* autoSave = pi4Widget<QCheckBox>(dialog, "mapLoopAutoSave");
        auto* maxSteps = pi4Widget<QSpinBox>(dialog, "mapLoopMaxSteps");
        ASSERT_NE(autoSave, nullptr);
        ASSERT_NE(maxSteps, nullptr);
        EXPECT_FALSE(autoSave->isChecked());
        dialog.setLoopAutoSaveConfigTransient(true, transientDir);
        EXPECT_TRUE(autoSave->isChecked());
        maxSteps->setValue(13);
        dialog.close();
    }
    {
        QSettings settings;
        settings.beginGroup(QStringLiteral("qMultiViewRecon"));
        EXPECT_EQ(settings.value(QStringLiteral("loopmap/maxSteps")).toInt(),
                  13)
                << "A transient RPC auto-save toggle must not discard "
                   "unrelated user edits on close";
        EXPECT_FALSE(settings.value(QStringLiteral("loopmap/autoSave"), false)
                             .toBool());
        EXPECT_TRUE(settings.value(QStringLiteral("loopmap/autoSaveDir"))
                            .toString()
                            .isEmpty());
        settings.endGroup();
    }
    {
        // An explicit user edit overrides the transient state and persists.
        Dialog dialog;
        dialog.refreshModelList();
        auto* autoSave = pi4Widget<QCheckBox>(dialog, "mapLoopAutoSave");
        ASSERT_NE(autoSave, nullptr);
        dialog.setLoopAutoSaveConfigTransient(true, transientDir);
        autoSave->setChecked(false);
        autoSave->setChecked(true);
        dialog.close();
    }
    {
        QSettings settings;
        settings.beginGroup(QStringLiteral("qMultiViewRecon"));
        EXPECT_TRUE(
                settings.value(QStringLiteral("loopmap/autoSave")).toBool());
        EXPECT_EQ(settings.value(QStringLiteral("loopmap/autoSaveDir"))
                          .toString(),
                  transientDir);
        settings.remove(QStringLiteral("loopmap"));
        settings.endGroup();
    }
}

// The shared scene combo follows the active page: entering pi4 selects
// the official example-video row (one click then prepares the official
// clip), leaving pi4 restores the user's last image scene.
TEST_F(MultiViewReconDialogPi4Test,
       SceneComboFollowsPageAndRestoresImageScene) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));  // shows the pi4 page
    auto* scenes = sceneCombo(dialog);
    ASSERT_NE(scenes, nullptr);
    EXPECT_EQ(scenes->currentIndex(), scenes->count() - 1)
            << "Entering pi4 must select the official example-video row";
    auto* list = modelList(dialog);
    ASSERT_NE(list, nullptr);
    list->setCurrentRow(0);  // back to the first image-family page
    EXPECT_EQ(scenes->currentIndex(), 0)
            << "Leaving pi4 must restore the previous image scene";
    scenes->setCurrentIndex(3);  // a deliberate user pick (facade)
    ASSERT_TRUE(showPi4Page(dialog));
    EXPECT_EQ(scenes->currentIndex(), scenes->count() - 1);
    list->setCurrentRow(0);
    EXPECT_EQ(scenes->currentIndex(), 3)
            << "The user's last image scene must survive a pi4 visit";
    EXPECT_FALSE(hasError(console.messages));
    EXPECT_FALSE(Repository::instance().isDownloadInProgress());
}

// An ETH3D image scene filled while the pi4 page is active becomes the
// input: Input type switches to Images and Run consumes the shared list
// (the reported defect: Video mode ignored the fill and Run errored with
// "Upload a video or select an example first").
TEST_F(MultiViewReconDialogPi4Test, ImageSceneOnPi4SwitchesInputTypeAndRuns) {
    const QString sceneExtract =
            Repository::extractPath(Dataset::MultiViewReconCourtyard);
    ASSERT_TRUE(writeMembers(sceneExtract + QStringLiteral("/courtyard/images"),
                             {"DSC_0001.jpg", "DSC_0002.jpg", "DSC_0003.jpg"}));
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    auto* scenes = sceneCombo(dialog);
    ASSERT_NE(scenes, nullptr);
    scenes->setCurrentIndex(0);  // courtyard, a deliberate image-scene pick
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onUseTestData",
                                          Qt::DirectConnection));
    EXPECT_EQ(inputTypeCombo(dialog)->currentIndex(), 1)
            << "Filling an image scene on pi4 must switch Input type to "
               "Images";
    int runs = 0;
    Settings requested;
    QObject::connect(&dialog, &Dialog::runRequested, &dialog,
                     [&](const Settings& settings) {
                         ++runs;
                         requested = settings;
                     });
    console.messages.clear();
    ASSERT_TRUE(
            QMetaObject::invokeMethod(&dialog, "onRun", Qt::DirectConnection));
    EXPECT_EQ(runs, 1);
    EXPECT_TRUE(requested.pi4Input);
    EXPECT_EQ(requested.inputType, 1);
    EXPECT_EQ(requested.imagePaths.size(), 3);
    EXPECT_TRUE(requested.videoPath.isEmpty());
    EXPECT_EQ(requested.modelPath, modelFile);
    EXPECT_FALSE(hasError(console.messages))
            << console.messages.join(QStringLiteral(" | ")).toStdString();
    EXPECT_FALSE(Repository::instance().isDownloadInProgress());
}

#ifdef HAS_OPENCV_FACE_CAPTURE
// Filling the official example on the pi4 Video page must surface the shared
// playback widget (draggable seek slider + playback), not the empty image
// transport; switching to Images restores the image preview.
TEST_F(MultiViewReconDialogPi4Test, VideoFillShowsScrubbablePlaybackPreview) {
    Dialog dialog;
    ASSERT_TRUE(prepare(dialog, modelFile));
    dialog.show();
    QApplication::processEvents();
    ASSERT_TRUE(QMetaObject::invokeMethod(&dialog, "onLoadPi4Example",
                                          Qt::DirectConnection));
    QApplication::processEvents();
    QWidget* preview =
            dialog.findChild<QWidget*>(QStringLiteral("mapPi4VideoPreview"));
    ASSERT_NE(preview, nullptr);
    EXPECT_TRUE(preview->isVisible())
            << "A filled pi4 video must show the playback preview";
    EXPECT_FALSE(videoEdit(dialog)->text().isEmpty());
    EXPECT_NE(preview->findChild<QSlider*>(), nullptr)
            << "The playback preview must expose a draggable seek slider";
    EXPECT_NE(preview->findChild<QPushButton*>(
                      QStringLiteral("videoBasePlayPause")),
              nullptr)
            << "The shared playback preview must expose the Play/Pause "
               "button (fills park on the first frame; playback is an "
               "explicit user click)";
    inputTypeCombo(dialog)->setCurrentIndex(1);
    QApplication::processEvents();
    EXPECT_FALSE(preview->isVisible())
            << "Images mode must hide the video playback preview";
    EXPECT_FALSE(hasError(console.messages));
    dialog.close();
}
#endif

}  // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    app.setOrganizationName(QStringLiteral("MultiViewReconContract"));
    app.setApplicationName(QStringLiteral("Dialog"));
    if (argc == 3 && QString::fromLocal8Bit(argv[1]) == "--sample-cache") {
        ConsoleCapture console;
        CVLog::RegisterInstance(&console);
        const int result =
                testRealSampleCache(QString::fromLocal8Bit(argv[2]), console);
        CVLog::RegisterInstance(nullptr);
        return result;
    }
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    std::puts(QJsonDocument(
                      QJsonObject{
                              {"kind",
                               "dialog-pi4-sample-workflow-not-native-"
                               "material"},
                              {"qpa_platform", QGuiApplication::platformName()},
                              {"qt_version", QString::fromLatin1(qVersion())},
                              {"failures", ::testing::UnitTest::GetInstance()
                                                   ->failed_test_count()}})
                      .toJson(QJsonDocument::Compact)
                      .constData());
    return result;
}
