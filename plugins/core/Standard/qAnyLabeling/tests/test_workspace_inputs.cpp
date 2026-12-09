// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <Shortcuts/ecvKeySequences.h>
#include <ecvStdPluginInterface.h>
#include <ecvTestDataRepository.h>
#include <gtest/gtest.h>

#include <QAction>
#include <QApplication>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QListWidget>
#include <QMainWindow>
#include <QPluginLoader>
#include <QPushButton>
#include <QSettings>
#include <QTemporaryDir>
#include <QXmlStreamReader>

#include "test_utility/QtEvents.h"

namespace {
QString pluginPath;

TEST(AnyLabelingWorkspace, HostScopesSampleButtonAndAutomaticFill) {
    QMainWindow host;
    auto& registry = ecvKeySequences::instance();
    const QStringList hostIds = {"actionZoomAndCenter",
                                 "actionDelete",
                                 "actionLockRotationAxis",
                                 "actionTracePolyline",
                                 "actionFullScreen",
                                 "actionApplyTransformation",
                                 "actionSetUniqueColor",
                                 "actionToggleActiveSFColorScale",
                                 "actionExit"};
    QFile source(
            QStringLiteral(QANY_SOURCE_ROOT "/app/ui_templates/MainWindow.ui"));
    ASSERT_TRUE(source.open(QIODevice::ReadOnly));
    QXmlStreamReader xml(&source);
    QString id, property, key, context;
    QMap<QString, QAction*> hostActions;
    while (!xml.atEnd()) {
        xml.readNext();
        if (xml.isStartElement() && xml.name() == QStringLiteral("action")) {
            id = xml.attributes().value("name").toString();
            key.clear();
            context.clear();
        } else if (xml.isStartElement() &&
                   xml.name() == QStringLiteral("property")) {
            property = xml.attributes().value("name").toString();
        } else if (xml.isStartElement() && property == "shortcut" &&
                   xml.name() == QStringLiteral("string")) {
            key = xml.readElementText();
        } else if (xml.isStartElement() && property == "shortcutContext" &&
                   xml.name() == QStringLiteral("enum")) {
            context = xml.readElementText();
        } else if (xml.isEndElement() &&
                   xml.name() == QStringLiteral("action") &&
                   hostIds.contains(id)) {
            ASSERT_EQ(context, QString("Qt::ShortcutContext::WindowShortcut"));
            auto* action = new QAction(id, &host);
            host.addAction(action);
            action->setShortcut(QKeySequence(key));
            action->setShortcutContext(Qt::WindowShortcut);
            ASSERT_TRUE(registry.registerCommand(id, action, "Host"));
            hostActions.insert(id, action);
        }
    }
    ASSERT_FALSE(xml.hasError());
    ASSERT_EQ(hostActions.size(), hostIds.size());

    QPluginLoader loader(pluginPath);
    auto* plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
    ASSERT_NE(plugin, nullptr) << qPrintable(loader.errorString());
    const auto launchers = plugin->getActions();
    ASSERT_EQ(launchers.size(), 1);
    launchers.first()->trigger();
    QCoreApplication::processEvents();
    QMainWindow* window = nullptr;
    for (auto* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == "qAnyLabelingWorkspace")
            window = qobject_cast<QMainWindow*>(widget);
    ASSERT_NE(window, nullptr);
    int checked = 0;
    QAction* navigator = nullptr;
    for (auto* action : window->findChildren<QAction*>()) {
        const QString command =
                action->property("shortcutCommandId").toString();
        if (!command.startsWith(
                    "plugin/cvcorp.cloudviewer.plugin.qAnyLabeling/"))
            continue;
        const auto defaults = registry.defaultBindings().value(command);
        if (!defaults.isEmpty()) {
            EXPECT_EQ(registry.bindings().value(command), defaults)
                    << qPrintable(command);
            ++checked;
        }
        if (action->property("qAnyShortcutId").toString() == "show_navigator")
            navigator = action;
    }
    EXPECT_GT(checked, 20);
    EXPECT_TRUE(registry.conflicts(registry.bindings()).isEmpty());
    ASSERT_NE(navigator, nullptr);
    cloudviewer::tests::SignalCounter hostHits(hostActions["actionFullScreen"],
                                               &QAction::triggered);
    cloudviewer::tests::SignalCounter pluginHits(navigator,
                                                 &QAction::triggered);
    host.show();
    host.activateWindow();
    host.setFocus();
    ASSERT_TRUE(cloudviewer::tests::waitForWindowActive(&host));
    cloudviewer::tests::pressSequence(&host, QKeySequence("F9"));
    EXPECT_EQ(hostHits.count(), 1);
    EXPECT_EQ(pluginHits.count(), 0);
    window->activateWindow();
    window->setFocus();
    ASSERT_TRUE(cloudviewer::tests::waitForWindowActive(window));
    cloudviewer::tests::pressSequence(window, QKeySequence("F9"));
    EXPECT_EQ(hostHits.count(), 1);
    EXPECT_EQ(pluginHits.count(), 1);

    auto* button =
            window->findChild<QPushButton*>("AnnotationUseTestDataButton");
    ASSERT_NE(button, nullptr);
    window->resize(900, 600);
    QCoreApplication::processEvents();
    EXPECT_TRUE(button->isVisible());
    EXPECT_EQ(button->property("ecvRole").toString(), QString("sample-data"));
    EXPECT_TRUE(window->rect().contains(button->mapTo(window, QPoint(0, 0))));
    EXPECT_TRUE(window->rect().contains(
            button->mapTo(window, button->rect().bottomRight())));

    const auto dataset = ecvTestDataRepository::Dataset::AnyLabeling;
    const bool cold = !QFile::exists(ecvTestDataRepository::zipPath(dataset));
    qInfo("Sample data before click: %s", cold ? "cold" : "warm");
    auto* family = window->findChild<QComboBox*>("AnnotationModelFamily");
    auto* panel = window->findChild<QWidget*>("AIModel");
    ASSERT_NE(family, nullptr);
    ASSERT_NE(panel, nullptr);
    int downloads = 0;
    auto& repo = ecvTestDataRepository::instance();
    QObject::connect(
            &repo, &ecvTestDataRepository::downloadLogMessage, window,
            [](const QString& message) { qInfo("%s", qPrintable(message)); });
    QObject::connect(&repo, &ecvTestDataRepository::downloadFinished, window,
                     [&](bool ok, ecvTestDataRepository::Dataset kind) {
                         if (kind != dataset) return;
                         EXPECT_TRUE(ok);
                         ++downloads;
                     });
    button->click();
    // The click captured the drawing task. Changing to an AI task while the
    // real cold download is pending must not retarget that request.
    if (cold) {
        EXPECT_FALSE(button->isEnabled());
        const int model = family->findText("depth-anything-nested-anyview");
        ASSERT_GE(model, 0);
        family->setCurrentIndex(model);
        panel->show();
    }
    auto* status = window->findChild<QLabel*>("AnnotationStatus");
    ASSERT_NE(status, nullptr);
    QElapsedTimer timer;
    timer.start();
    while (!button->isEnabled() && timer.elapsed() < 120000) {
        QCoreApplication::processEvents();
        QThread::msleep(1);
    }
    ASSERT_TRUE(button->isEnabled()) << qPrintable(status->text());
    EXPECT_TRUE(status->text().contains("Official test data"))
            << qPrintable(status->text());
    EXPECT_TRUE(QFile::exists(ecvTestDataRepository::zipPath(dataset)));
    auto* files = window->findChild<QListWidget*>("AnnotationFiles");
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    ASSERT_NE(files, nullptr);
    ASSERT_NE(objects, nullptr);
    EXPECT_EQ(files->count(), 26);
    EXPECT_EQ(files->currentRow(), 0);
    EXPECT_GT(objects->count(), 0);
    EXPECT_EQ(downloads, cold ? 1 : 0);
    panel->hide();
    const auto currentImage = [&]() {
        return files->currentItem() ? QFileInfo(files->currentItem()
                                                        ->data(Qt::UserRole)
                                                        .toString())
                                              .fileName()
                                    : QString();
    };
    const auto toolAction = [&](const QString& tool) -> QAction* {
        for (auto* action : window->findChildren<QAction*>())
            if (action->property("qAnyToolbarId").toString() == "tool_" + tool)
                return action;
        return nullptr;
    };
    const QList<QPair<QString, QString>> tools = {
            {"rectangle", "01_rectangle_demo.jpg"},
            {"polygon", "02_polygon_cat_dog.webp"},
            {"rotation", "03_rotation_harbor.png"},
            {"line", "04_line_lane.jpg"},
            {"linestrip", "04_line_lane.jpg"},
            {"point", "05_point_pose.jpg"},
            {"cuboid", "14_cuboid_street.jpg"},
            {"circle", "16_circle_pandas.jpg"},
            {"quadrilateral", "17_quadrilateral_car.jpg"},
    };
    for (const auto& sample : tools) {
        SCOPED_TRACE(qPrintable(sample.first));
        auto* action = toolAction(sample.first);
        ASSERT_NE(action, nullptr);
        ASSERT_TRUE(action->isEnabled());
        action->trigger();
        button->click();
        EXPECT_TRUE(button->isEnabled());
        EXPECT_EQ(currentImage(), sample.second);
    }
    // Public model catalog families already exercised by the plugin gate.
    // No model is loaded or downloaded: only the input task changes.
    const QList<QPair<QString, QString>> models = {
            {"depth-anything-nested-anyview", "21_depth_painting.jpg"},
            {"buffalo_sc", "20_face_demo.jpg"},
            {"deeplsd_wireframe", "04_line_lane.jpg"},
            {"aliked-n16rot", "05_point_pose.jpg"},
            {"PP-OCRv4 (ch)", "11_ocr_document.png"},
            {"yolov8s-world", "01_rectangle_demo.jpg"},
            {"yoloe-26n-seg-pf", "02_polygon_cat_dog.webp"},
            {"ram_plus_swin_large_14m", "10_tags_image_street.jpg"},
            {"rfdetr-seg-small", "02_polygon_cat_dog.webp"},
            {"relsgg-vits16plus", "23_tags_shape_parlor.jpeg"},
    };
    panel->show();
    for (const auto& sample : models) {
        SCOPED_TRACE(qPrintable(sample.first));
        const int model = family->findText(sample.first);
        ASSERT_GE(model, 0);
        family->setCurrentIndex(model);
        button->click();
        EXPECT_TRUE(button->isEnabled());
        EXPECT_EQ(currentImage(), sample.second) << qPrintable(status->text());
    }
    const QString root = ecvTestDataRepository::dataRoot();
    const QString session = QDir(root).filePath("anylabeling_demo");
    const QString annotation =
            QDir(session).filePath("image_modes/01_rectangle_demo.json");
    const QString pristine =
            QDir(ecvTestDataRepository::extractPath(dataset))
                    .filePath("image_modes/01_rectangle_demo.json");
    const auto bytes = [](const QString& path) {
        QFile file(path);
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    };
    const QByteArray pristineBytes = bytes(pristine);
    QJsonObject edited = QJsonDocument::fromJson(bytes(annotation)).object();
    edited.insert("description", "Preserve this task sample edit");
    const QByteArray editedBytes = QJsonDocument(edited).toJson();
    QFile output(annotation);
    ASSERT_TRUE(output.open(QIODevice::WriteOnly));
    ASSERT_EQ(output.write(editedBytes), editedBytes.size());
    output.close();
    // A partially populated session is merged, not replaced or skipped.
    const QString missing =
            QDir(session).filePath("image_modes/20_face_demo.jpg");
    ASSERT_TRUE(missing.startsWith(root + QLatin1Char('/')));
    ASSERT_TRUE(QFile::remove(missing));
    button->click();
    EXPECT_TRUE(QFileInfo(missing).isFile());
    EXPECT_EQ(bytes(annotation), editedBytes);
    EXPECT_EQ(bytes(pristine), pristineBytes);
    const QString archive = ecvTestDataRepository::zipPath(dataset);
    const auto zipTime = QFileInfo(archive).lastModified();
    const QString extracted = ecvTestDataRepository::extractPath(dataset);
    ASSERT_TRUE(extracted.startsWith(root + QLatin1Char('/')));
    ASSERT_EQ(QFileInfo(extracted).fileName(), "anylabeling_test_data_v2");
    ASSERT_TRUE(QDir(extracted).removeRecursively());
    // Verified ZIP-only cache is not an extracted-ready tree. Change the
    // selected AI task during real synchronous extraction to verify intent.
    family->setCurrentIndex(family->findText("aliked-n16rot"));
    const auto switchDuringExtraction = QObject::connect(
            &repo, &ecvTestDataRepository::extractionFinished, window,
            [&](bool, ecvTestDataRepository::Dataset kind) {
                if (kind == dataset)
                    family->setCurrentIndex(
                            family->findText("depth-anything-nested-anyview"));
            });
    button->click();
    QObject::disconnect(switchDuringExtraction);
    EXPECT_EQ(currentImage(), "05_point_pose.jpg");
    EXPECT_TRUE(QFileInfo(pristine).isFile());
    EXPECT_EQ(bytes(annotation), editedBytes);
    EXPECT_EQ(QFileInfo(archive).lastModified(), zipTime);
    // Hiding the workspace before settlement cancels only its UI intent;
    // the repository still repairs the shared cache for later reuse.
    const QString repair =
            QDir(extracted).filePath("image_modes/20_face_demo.jpg");
    ASSERT_TRUE(repair.startsWith(extracted + QLatin1Char('/')));
    ASSERT_TRUE(QFile::remove(repair));
    const auto hideDuringExtraction = QObject::connect(
            &repo, &ecvTestDataRepository::extractionFinished, window,
            [&](bool, ecvTestDataRepository::Dataset kind) {
                if (kind == dataset) window->hide();
            });
    button->click();
    QObject::disconnect(hideDuringExtraction);
    EXPECT_FALSE(window->isVisible());
    EXPECT_TRUE(button->isEnabled());
    EXPECT_EQ(currentImage(), "05_point_pose.jpg");
    EXPECT_TRUE(QFileInfo(repair).isFile());
    window->show();
    button->click();
    EXPECT_EQ(currentImage(), "21_depth_painting.jpg");
    EXPECT_EQ(objects->count(), 0);
    EXPECT_TRUE(status->text().contains("input only"));
    EXPECT_EQ(downloads, cold ? 1 : 0);
    EXPECT_EQ(QFileInfo(archive).lastModified(), zipTime);
    EXPECT_EQ(bytes(annotation), editedBytes);
    EXPECT_TRUE(window->close());
}
}  // namespace

int main(int argc, char** argv) {
    QTemporaryDir settings, data;
    if (!settings.isValid() || !data.isValid() || argc < 2) return 2;
    pluginPath = QString::fromLocal8Bit(argv[1]);
    qputenv("CLOUDVIEWER_DATA_ROOT", data.path().toUtf8());
    // Keep all shortcut settings isolated before constructing any singleton.
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settings.path());
    QSettings::setPath(QSettings::IniFormat, QSettings::SystemScope,
                       settings.path());
    qputenv("XDG_CONFIG_HOME", settings.path().toUtf8());
    QApplication app(argc, argv);
    QCoreApplication::setOrganizationName("ACloudViewerTests");
    QCoreApplication::setApplicationName("AnyLabelingWorkspace");
    QSettings check;
    check.setFallbacksEnabled(false);
    if (!check.fileName().startsWith(settings.path() + '/')) return 2;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
