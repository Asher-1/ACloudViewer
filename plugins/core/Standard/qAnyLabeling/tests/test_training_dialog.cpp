// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Window-level contract of the Ultralytics training dialog against upstream
// X-AnyLabeling-GGML anylabeling/views/training/ultralytics_dialog.py:
//   - b123e692/e725c365: a custom project directory survives Data > Next;
//     an empty field or another task's default directory is replaced.
//   - 53a902db: a stop that lands after the export worker already ended
//     still recovers the format dialog from its stop state, and
//     export_stopped resets a dialog that is still waiting on the stop.
// The real plugin is loaded through QPluginLoader; the dialog's private
// handlers are reached through the worker eventReceived signals and the
// real UI controls only. The first scenario injects worker events with a
// nonexistent interpreter. The opt-in scenario below runs real training
// and export with caller-supplied local assets and an external interpreter.

#include <ecvStdPluginInterface.h>
#include <ecvTestDataRepository.h>
#include <gtest/gtest.h>

#include <QApplication>
#include <QComboBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLineEdit>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPluginLoader>
#include <QProcess>
#include <QPushButton>
#include <QSettings>
#include <QTabWidget>
#include <QTemporaryDir>
#include <QTextEdit>
#include <QTimer>
#include <cstdio>
#include <functional>
#include <memory>

#define REQUIRE(...) ASSERT_TRUE((__VA_ARGS__))

namespace {
int probeArgc = 0;
char** probeArgv = nullptr;

bool waitFor(const std::function<bool()>& predicate, int timeoutMs = 15000) {
    QElapsedTimer time;
    time.start();
    while (!predicate() && time.elapsed() < timeoutMs)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
    return predicate();
}

// Answers every QMessageBox shown while alive with *button, each answer
// given inside the nested modal loop that QMessageBox::question() spins.
class QuestionAnswerer {
public:
    explicit QuestionAnswerer(QMessageBox::StandardButton button)
        : m_button(button) {
        QObject::connect(&m_poll, &QTimer::timeout, &m_poll, [this] {
            auto* box = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget());
            if (!box) return;
            ++m_answered;
            if (QAbstractButton* target = box->button(m_button))
                target->click();
            else
                box->accept();
        });
        m_poll.start(10);
    }
    int answered() const { return m_answered; }

private:
    QMessageBox::StandardButton m_button;
    QTimer m_poll;
    int m_answered = 0;
};

QDialog* trainDialog(QMainWindow* window) {
    for (QDialog* dialog : window->findChildren<QDialog*>())
        if (qstrcmp(dialog->metaObject()->className(),
                    "UltralyticsTrainDialog") == 0)
            return dialog;
    return nullptr;
}

// The button named *text on the tab page *index (the dialog's tab bar is
// disabled upstream, so only buttons on the current page are reachable).
QPushButton* tabButton(QTabWidget* tabs, int index, const QString& text) {
    QWidget* page = tabs->widget(index);
    for (QPushButton* button : page->findChildren<QPushButton*>())
        if (button->text() == text) return button;
    return nullptr;
}

// Emits eventReceived on every TrainingWorker child of the dialog: the
// probe lambda and onTrainingEvent ignore export_*/environment_* types
// they do not own, so only the owning connection reacts.
bool injectWorkerEvent(QWidget* dialog,
                       const QString& type,
                       const QJsonObject& data = QJsonObject()) {
    int delivered = 0;
    for (QObject* child : dialog->children()) {
        if (!child->inherits("TrainingWorker")) continue;
        if (QMetaObject::invokeMethod(
                    child, "eventReceived", Qt::DirectConnection,
                    Q_ARG(QString, type), Q_ARG(QJsonObject, data)))
            ++delivered;
    }
    return delivered == 3;
}
}  // namespace

TEST(TrainingDialogTest, ProjectDirectoryRetentionAndExportStopRecovery) {
    if (!ecvTestDataRepository::instance().isDatasetAvailable(
                ecvTestDataRepository::Dataset::AnyLabeling))
        GTEST_SKIP() << "AnyLabeling test-data cache is not prepared";
    QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const QString work = QDir(temp.path()).filePath("work");
    const QString trainer =
            QDir(work).filePath("xanylabeling_data/trainer/ultralytics");
    // An external interpreter enables the Stop state of the export format
    // dialog (upstream: a stop is only offered for external environments).
    // The path does not exist, so no worker can ever spawn a process.
    QFile settingsFile(QDir(trainer).filePath("settings.json"));
    REQUIRE(QDir().mkpath(trainer) && settingsFile.open(QIODevice::WriteOnly));
    settingsFile.write(
            R"({"basic": {"env": "/nonexistent/xanylabeling-python"}})");
    settingsFile.close();
    QCoreApplication::setOrganizationName("ACloudViewerTests");
    QCoreApplication::setApplicationName("qAnyLabelingTrainingDialog");
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, temp.path());
    QSettings startup;
    startup.setValue("qAnyLabeling/workDirectory", work);
    startup.sync();

    QPluginLoader loader(QString::fromLocal8Bit(probeArgv[1]));
    auto* plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
    REQUIRE(plugin);
    plugin->getActions().first()->trigger();
    QMainWindow* window = nullptr;
    for (auto* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == "qAnyLabelingWorkspace")
            window = qobject_cast<QMainWindow*>(widget);
    REQUIRE(window);
    QMenu* trainMenu = nullptr;
    for (QAction* action : window->menuBar()->actions())
        if (action->text() == QStringLiteral("Train"))
            trainMenu = action->menu();
    REQUIRE(trainMenu && trainMenu->actions().size() == 1);
    trainMenu->actions().first()->trigger();
    QCoreApplication::processEvents();
    QDialog* dialog = trainDialog(window);
    REQUIRE(dialog && dialog->isVisible());
    auto* tabs = dialog->findChild<QTabWidget*>();
    REQUIRE(tabs && tabs->count() == 3 && tabs->currentIndex() == 0);
    QPushButton* useTestData =
            tabButton(tabs, 0, QStringLiteral("Use Test Data"));
    REQUIRE(useTestData);
    useTestData->click();
    // One-click fill: Detect sample, dataset, options and Config > Next.
    REQUIRE(waitFor([tabs]() { return tabs->currentIndex() == 1; }));

    // b123e692: project-directory retention across Data > Next.
    QLineEdit* project = nullptr;
    const QString detectSuffix = QStringLiteral("/runs/detect");
    for (QLineEdit* edit : dialog->findChildren<QLineEdit*>())
        if (edit->text().endsWith(detectSuffix)) project = edit;
    REQUIRE(project);
    const QString runsDir = project->text().left(
            project->text().size() - QStringLiteral("/detect").size());
    QPushButton* dataNext = tabButton(tabs, 0, QStringLiteral("Next"));
    QPushButton* configPrevious =
            tabButton(tabs, 1, QStringLiteral("Previous"));
    QPushButton* configNext = tabButton(tabs, 1, QStringLiteral("Next"));
    REQUIRE(dataNext && configPrevious && configNext);
    const QString custom = QDir(temp.path()).filePath("custom-project");
    const auto reenterConfig = [&]() {
        configPrevious->click();
        const bool back = tabs->currentIndex() == 0;
        if (back) dataNext->click();
        return back && tabs->currentIndex() == 1;
    };
    const auto reentered = [&](const QString& expected, int line) {
        const bool ok = reenterConfig() && project->text() == expected;
        if (!ok)
            std::fprintf(stderr,
                         "re-enter line %d: tab=%d text=%s expected=%s\n", line,
                         tabs->currentIndex(), qPrintable(project->text()),
                         qPrintable(expected));
        return ok;
    };
    project->setText(custom);
    REQUIRE(reentered(custom, __LINE__));
    project->setText(QDir(runsDir).filePath("segment"));
    REQUIRE(reentered(QDir(runsDir).filePath("detect"), __LINE__));
    project->setText(QString());
    REQUIRE(reentered(QDir(runsDir).filePath("detect"), __LINE__));

    // Export without training: an existing weights/best.pt under
    // project/name lets Config > Next load the existing model directly.
    // The fill chooses a fresh run name; read it back from the Name field.
    QLineEdit* runName = nullptr;
    for (QLineEdit* edit : dialog->findChildren<QLineEdit*>())
        if (edit->text().startsWith(QStringLiteral("anylabeling_test")))
            runName = edit;
    REQUIRE(runName);
    project->setText(runsDir);
    const QString bestPath = QDir(runsDir).filePath(
            runName->text() + QStringLiteral("/weights/best.pt"));
    REQUIRE(QDir().mkpath(QFileInfo(bestPath).absolutePath()));
    QFile best(bestPath);
    REQUIRE(best.open(QIODevice::WriteOnly));
    best.write("stub");
    best.close();
    REQUIRE(injectWorkerEvent(dialog, "environment_detected",
                              {{"cpu_available", true},
                               {"torch_version", "stub"},
                               {"ultralytics_version", "stub"}}));
    {
        QuestionAnswerer existingModel(QMessageBox::Yes);
        configNext->click();  // Existing Model Detected -> Yes
        REQUIRE(existingModel.answered() == 1 && tabs->currentIndex() == 2)
                << "answered=" << existingModel.answered()
                << " tab=" << tabs->currentIndex()
                << " run=" << qPrintable(runName->text());
    }
    QPushButton* exportButton = nullptr;
    for (QPushButton* button : dialog->findChildren<QPushButton*>())
        if (button->text() == QStringLiteral("Export") && button->isVisible())
            exportButton = button;
    REQUIRE(exportButton && exportButton->isEnabled());

    // 53a902db: the format dialog is driven inside its own exec() loop.
    QDialog* format = nullptr;
    QPushButton* ok = nullptr;
    QPushButton* cancel = nullptr;
    const auto formatButtons = [&]() {
        format = nullptr;
        for (QDialog* child : dialog->findChildren<QDialog*>())
            if (qstrcmp(child->metaObject()->className(),
                        "ExportFormatDialog") == 0)
                format = child;
        ok = cancel = nullptr;
        if (!format) return false;
        for (QPushButton* button : format->findChildren<QPushButton*>()) {
            if (button->text() == QStringLiteral("Cancel"))
                cancel = button;
            else
                ok = button;
        }
        return ok && cancel;
    };
    bool scenarioPassed = false;
    QString scenarioFailure;
    QTimer::singleShot(0, [&]() {
        const auto fail = [&](const char* where) {
            scenarioFailure = QString::fromLatin1(where);
            // reject() is blocked in the stop state; done() is not.
            if (format) format->done(QDialog::Rejected);
        };
        if (!formatButtons()) return fail("format dialog not created");
        if (ok->text() != QStringLiteral("Export") || !ok->isEnabled() ||
            !cancel->isEnabled())
            return fail("initial state is not export");
        if (!injectWorkerEvent(dialog, "export_started") ||
            ok->text() != QStringLiteral("Stop") || !ok->isEnabled() ||
            cancel->isEnabled() ||
            exportButton->text() != QStringLiteral("Stop Export"))
            return fail("export_started did not enter the stop state");
        // Stop landing after the worker already ended: Confirm Stop -> Yes.
        {
            QuestionAnswerer confirmStop(QMessageBox::Yes);
            ok->click();
            if (confirmStop.answered() != 1)
                return fail("Confirm Stop question not shown");
        }
        if (ok->text() != QStringLiteral("Export") || !ok->isEnabled() ||
            !cancel->isEnabled() ||
            exportButton->text() != QStringLiteral("Export"))
            return fail("stop after worker end did not recover");
        bool loggedNoExport = false;
        for (QTextEdit* log : dialog->findChildren<QTextEdit*>())
            loggedNoExport |= log->toPlainText().contains(
                    QStringLiteral("No export is in progress"));
        if (!loggedNoExport) return fail("no-export log line missing");
        if (!injectWorkerEvent(dialog, "export_started") ||
            ok->text() != QStringLiteral("Stop"))
            return fail("second export_started did not enter the stop state");
        if (!injectWorkerEvent(dialog, "export_stopped") ||
            ok->text() != QStringLiteral("Export") || !ok->isEnabled() ||
            !cancel->isEnabled() ||
            exportButton->text() != QStringLiteral("Export"))
            return fail("export_stopped did not reset the waiting dialog");
        scenarioPassed = true;
        cancel->click();
    });
    exportButton->click();  // runs dialog->exec() with the scenario above
    REQUIRE(scenarioPassed) << scenarioFailure.toStdString();
    QCoreApplication::processEvents();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    REQUIRE(!formatButtons());

    dialog->close();
    window->close();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
}

// Opt in with --gtest_also_run_disabled_tests and this test's exact filter.
// Positional arguments: plugin, saved training settings JSON, evidence folder.
// The caller supplies real local weights, a prepared dataset and interpreter;
// no worker events are injected. --stop-after-checkpoint exercises the real
// Stop Training confirmation before a separate invocation resumes last.pt.
TEST(TrainingDialogTest, DISABLED_RealTrainingAndExport) {
    REQUIRE(probeArgc >= 4);
    bool stopAfterCheckpoint = false;
    QString exportFormat = QStringLiteral("torchscript");
    QString task = QStringLiteral("Detect");
    for (int i = 4; i < probeArgc; ++i) {
        const QString argument = QString::fromLocal8Bit(probeArgv[i]);
        if (argument == "--stop-after-checkpoint")
            stopAfterCheckpoint = true;
        else if (argument.startsWith("--export-format="))
            exportFormat = argument.mid(16);
        else if (argument.startsWith("--task="))
            task = argument.mid(7);
    }
    REQUIRE(exportFormat == "torchscript" || exportFormat == "onnx" ||
            exportFormat == "engine" || exportFormat == "coreml" ||
            exportFormat == "tfjs" || exportFormat == "paddle");
    const QString evidence = QString::fromLocal8Bit(probeArgv[3]);
    REQUIRE(!QFileInfo::exists(evidence));
    REQUIRE(QDir().mkpath(evidence));
    QFile configFile(QString::fromLocal8Bit(probeArgv[2]));
    REQUIRE(configFile.open(QIODevice::ReadOnly));
    const QByteArray configBytes = configFile.readAll();
    const QJsonObject config = QJsonDocument::fromJson(configBytes).object();
    const QJsonObject basic = config.value("basic").toObject();
    REQUIRE(QFileInfo::exists(basic.value("env").toString()));
    REQUIRE(QFileInfo::exists(basic.value("model").toString()));
    REQUIRE(QFileInfo::exists(basic.value("data").toString()));
    const QString run = QDir(basic.value("project").toString())
                                .filePath(basic.value("name").toString());
    REQUIRE(config.value("checkpoint").toObject().value("resume").toBool() ||
            !QFileInfo::exists(run));
    const QString work = QDir(evidence).filePath("work");
    const QString trainer =
            QDir(work).filePath("xanylabeling_data/trainer/ultralytics");
    REQUIRE(QDir().mkpath(trainer));
    QFile settings(QDir(trainer).filePath("settings.json"));
    REQUIRE(settings.open(QIODevice::WriteOnly));
    REQUIRE(settings.write(configBytes) == configBytes.size());
    settings.close();
    QCoreApplication::setOrganizationName("ACloudViewerTests");
    QCoreApplication::setApplicationName("qAnyLabelingRealTraining");
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, evidence);
    QSettings startup;
    startup.setValue("qAnyLabeling/workDirectory", work);
    startup.sync();
    QPluginLoader loader(QString::fromLocal8Bit(probeArgv[1]));
    auto* plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
    REQUIRE(plugin);
    plugin->getActions().first()->trigger();
    QMainWindow* window = nullptr;
    for (auto* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == "qAnyLabelingWorkspace")
            window = qobject_cast<QMainWindow*>(widget);
    REQUIRE(window);
    // Own this standalone workspace so a failed assertion also destroys its
    // workers and cannot leave an external training/export interpreter alive.
    const std::unique_ptr<QMainWindow> ownedWindow(window);
    QFile maps(QStringLiteral("/proc/self/maps"));
    if (maps.open(QIODevice::ReadOnly)) {
        QFile loaded(QDir(evidence).filePath("loaded-libraries.txt"));
        REQUIRE(loaded.open(QIODevice::WriteOnly));
        loaded.write(maps.readAll());
    }
    QMenu* menu = nullptr;
    for (QAction* action : window->menuBar()->actions())
        if (action->text() == QStringLiteral("Train")) menu = action->menu();
    REQUIRE(menu && !menu->actions().isEmpty());
    menu->actions().first()->trigger();
    QDialog* dialog = trainDialog(window);
    REQUIRE(dialog && dialog->isVisible());
    auto* tabs = dialog->findChild<QTabWidget*>();
    REQUIRE(tabs);
    auto* taskButton = tabButton(tabs, 0, task);
    REQUIRE(taskButton);
    if (!taskButton->isChecked()) taskButton->click();
    auto* next = tabButton(tabs, 0, QStringLiteral("Next"));
    REQUIRE(next);
    next->click();
    REQUIRE(tabs->currentIndex() == 1);
    auto* start = tabButton(tabs, 2, QStringLiteral("Start Training"));
    REQUIRE(start && waitFor([&]() { return start->isEnabled(); }, 30000));
    next = tabButton(tabs, 1, QStringLiteral("Next"));
    REQUIRE(next);
    {
        // An unexpected overwrite prompt must never delete a resume checkpoint.
        QuestionAnswerer answer(QMessageBox::No);
        next->click();
    }
    REQUIRE(tabs->currentIndex() == 2);
    {
        QuestionAnswerer answer(QMessageBox::No);
        start->click();
    }
    auto* exportButton = tabButton(tabs, 2, QStringLiteral("Export"));
    REQUIRE(exportButton);
    const auto saveLog = [&]() {
        QFile log(QDir(evidence).filePath("training-ui.log"));
        if (log.open(QIODevice::WriteOnly))
            for (auto* edit : dialog->findChildren<QTextEdit*>())
                log.write(edit->toPlainText().toUtf8());
    };
    const auto stoppedProcesses = [&]() {
        for (auto* process : dialog->findChildren<QProcess*>())
            if (process->state() != QProcess::NotRunning) return false;
        return true;
    };
    if (stopAfterCheckpoint) {
        auto* stop = tabButton(tabs, 2, QStringLiteral("Stop Training"));
        REQUIRE(stop);
        const bool checkpointReady = waitFor(
                [&]() {
                    return stop->isVisible() &&
                           QFileInfo(QDir(run).filePath("weights/epoch0.pt"))
                                           .size() > 0;
                },
                300000);
        saveLog();
        REQUIRE(checkpointReady);
        {
            QuestionAnswerer answer(QMessageBox::Yes);
            stop->click();
            REQUIRE(answer.answered() == 1);
        }
        REQUIRE(waitFor(
                [&]() { return !stop->isVisible() && stoppedProcesses(); },
                30000));
        saveLog();
        REQUIRE(!exportButton->isVisible());
        REQUIRE(QFileInfo(QDir(run).filePath("weights/last.pt")).size() > 0);
        REQUIRE(dialog->grab().save(
                QDir(evidence).filePath("training-ui.png")));
        dialog->close();
        window->close();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        return;
    }
    const bool completed =
            waitFor([&]() { return exportButton->isVisible(); }, 300000);
    saveLog();
    REQUIRE(completed);
    const QString best = QDir(run).filePath("weights/best.pt");
    REQUIRE(QFileInfo(best).size() > 0);
    bool requested = false;
    QTimer selectFormat;
    QObject::connect(&selectFormat, &QTimer::timeout, &selectFormat, [&]() {
        for (auto* child : dialog->findChildren<QDialog*>()) {
            if (qstrcmp(child->metaObject()->className(),
                        "ExportFormatDialog") != 0 ||
                !child->isVisible() || requested)
                continue;
            auto* formats = child->findChild<QComboBox*>();
            if (!formats) continue;
            const int index = formats->findData(exportFormat);
            if (index < 0) continue;
            formats->setCurrentIndex(index);
            for (auto* button : child->findChildren<QPushButton*>())
                if (button->text() == QStringLiteral("Export")) {
                    requested = true;
                    button->click();
                    return;
                }
        }
    });
    selectFormat.start(10);
    bool exportTimedOut = false;
    QTimer deadline;
    deadline.setSingleShot(true);
    QObject::connect(&deadline, &QTimer::timeout, &deadline, [&]() {
        exportTimedOut = true;
        for (auto* child : dialog->findChildren<QDialog*>())
            if (child->isVisible()) child->done(QDialog::Rejected);
    });
    deadline.start(150000);
    {
        QuestionAnswerer answer(QMessageBox::Ok);
        exportButton->click();
    }
    deadline.stop();
    selectFormat.stop();
    saveLog();
    REQUIRE(!exportTimedOut);
    REQUIRE(requested);
    QString exported = QStringLiteral("weights/best.torchscript");
    if (exportFormat == "onnx")
        exported = QStringLiteral("weights/best.onnx");
    else if (exportFormat == "engine")
        exported = QStringLiteral("weights/best.engine");
    else if (exportFormat == "coreml")
        exported = QStringLiteral(
                "weights/best.mlpackage/Data/"
                "com.apple.CoreML/model.mlmodel");
    else if (exportFormat == "tfjs")
        exported = QStringLiteral("weights/best_web_model/model.json");
    else if (exportFormat == "paddle")
        exported = QStringLiteral(
                "weights/best_paddle_model/inference_model/model.json");
    REQUIRE(QFileInfo(QDir(run).filePath(exported)).size() > 0);
    if (exportFormat == "paddle")
        REQUIRE(QFileInfo(QDir(run).filePath(
                                  "weights/best_paddle_model/inference_model/"
                                  "model.pdiparams"))
                        .size() > 0);
    if (exportFormat == "tfjs") {
        QFile manifest(QDir(run).filePath(exported));
        REQUIRE(manifest.open(QIODevice::ReadOnly));
        const QJsonObject model =
                QJsonDocument::fromJson(manifest.readAll()).object();
        REQUIRE(model.value("format").toString() == "graph-model");
        const QJsonArray groups = model.value("weightsManifest").toArray();
        REQUIRE(!groups.isEmpty());
        for (const auto& group : groups) {
            const QJsonArray shards = group.toObject().value("paths").toArray();
            REQUIRE(!shards.isEmpty());
            for (const auto& shard : shards)
                REQUIRE(QFileInfo(QDir(QFileInfo(manifest).absolutePath())
                                          .filePath(shard.toString()))
                                .size() > 0);
        }
    }
    REQUIRE(waitFor(stoppedProcesses));
    REQUIRE(dialog->grab().save(QDir(evidence).filePath("training-ui.png")));
    dialog->close();
    window->close();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
}

int main(int argc, char** argv) {
    probeArgc = argc;
    probeArgv = argv;
    ::testing::InitGoogleTest(&argc, argv);
    // QApplication keeps a reference to argc: the buffers must outlive it.
    static int appArgc = argc;
    static char** appArgv = argv;
    QApplication app(appArgc, appArgv);
    return RUN_ALL_TESTS();
}
