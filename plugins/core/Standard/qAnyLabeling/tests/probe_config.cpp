// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <aicore/rfdetr_capi.h>
#include <aicore/yolo_capi.h>
#include <ecvStdPluginInterface.h>
#include <gtest/gtest.h>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDialog>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QFrame>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QPluginLoader>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QTemporaryDir>
#include <QTimer>
#include <QVBoxLayout>
#include <cstdio>

#include "AnnotationClassifierPrompt.h"
#include "AnnotationConfig.h"
#include "RemoteServerClient.h"

namespace {
int probeArgc = 0;
char** probeArgv = nullptr;
}  // namespace

TEST(AnnotationConfigContractTest, PluginDefaultsAndAppearance) {
    int argc = probeArgc;
    char** argv = probeArgv;
    QApplication app(argc, argv);
    ASSERT_GE(argc, 2);
    ASSERT_LE(argc, 4);
    QTemporaryDir settingsDir;
    if (!settingsDir.isValid()) FAIL();
    QCoreApplication::setOrganizationName(QStringLiteral("ACloudViewerTests"));
    QCoreApplication::setApplicationName(
            QStringLiteral("qAnyLabelingDefaults"));
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settingsDir.path());
    QPluginLoader loader(
            QFileInfo(QString::fromLocal8Bit(argv[1])).absoluteFilePath());
    auto* plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
    if (!plugin) {
        std::fprintf(stderr, "%s\n", qPrintable(loader.errorString()));
        FAIL();
    }
    plugin->getActions().first()->trigger();
    QApplication::processEvents();
    QMainWindow* window = nullptr;
    for (QWidget* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == QStringLiteral("qAnyLabelingWorkspace"))
            window = qobject_cast<QMainWindow*>(widget);
    if (!window) FAIL();
    QJsonObject report, shortcuts, checks;
    // A proxy action (e.g. undo_last_point) clears its own key sequence and
    // shares the owning command's binding. Map each command id to its effective
    // sequences so a proxy reports the binding it actually triggers.
    QMap<QString, QJsonArray> commandSequences;
    for (QAction* action : window->findChildren<QAction*>()) {
        const QString command =
                action->property("shortcutCommandId").toString();
        if (command.isEmpty() || action->shortcuts().isEmpty()) continue;
        QJsonArray sequences;
        for (const QKeySequence& key : action->shortcuts())
            sequences.append(key.toString(QKeySequence::PortableText));
        commandSequences.insert(command, sequences);
    }
    for (QAction* action : window->findChildren<QAction*>()) {
        const QString id = action->property("qAnyShortcutId").toString();
        if (id.isEmpty()) {
            const QMap<QString, QString> configActions = {
                    {QStringLiteral("Save Automatically"),
                     QStringLiteral("auto_save")},
                    {QStringLiteral("Save With Image Data"),
                     QStringLiteral("store_data")},
                    {QStringLiteral("Keep Previous Brightness"),
                     QStringLiteral("keep_prev_brightness")},
                    {QStringLiteral("Keep Previous Contrast"),
                     QStringLiteral("keep_prev_contrast")},
                    {QStringLiteral("Keep Previous Scale"),
                     QStringLiteral("keep_prev_scale")}};
            if (configActions.contains(action->text()))
                checks.insert(configActions.value(action->text()),
                              action->isChecked());
            continue;
        }
        QJsonArray sequences;
        for (const QKeySequence& key : action->shortcuts())
            sequences.append(key.toString(QKeySequence::PortableText));
        if (sequences.isEmpty()) {
            const QString command =
                    action->property("shortcutCommandId").toString();
            if (commandSequences.contains(command))
                sequences = commandSequences.value(command);
        }
        shortcuts.insert(id, sequences);
        if (action->isCheckable()) checks.insert(id, action->isChecked());
    }
    auto* model = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationModelFamily"));
    auto* confidence = window->findChild<QDoubleSpinBox*>(
            QStringLiteral("AnnotationConfidence"));
    auto* iou =
            window->findChild<QDoubleSpinBox*>(QStringLiteral("AnnotationIou"));
    if (!model || !confidence || !iou) FAIL();
    // The workspace defers model/backend discovery until the first event-loop
    // tick. A single processEvents() call need not deliver that queued timer.
    QElapsedTimer startup;
    startup.start();
    while (model->count() == 0 && startup.elapsed() < 30000)
        QApplication::processEvents(QEventLoop::AllEvents, 10);
    ASSERT_GT(model->count(), 0);
    QJsonObject models;
    for (int i = 0; i < model->count(); ++i) {
        model->setCurrentIndex(i);
        QJsonObject defaults;
        defaults.insert(QStringLiteral("confidence"), confidence->value());
        if (!iou->isHidden())
            defaults.insert(QStringLiteral("iou"), iou->value());
        models.insert(model->itemText(i), defaults);
    }
    QJsonObject docks;
    for (QDockWidget* dock : window->findChildren<QDockWidget*>()) {
        QJsonObject state;
        state.insert(QStringLiteral("show"), !dock->isHidden());
        state.insert(QStringLiteral("closable"),
                     bool(dock->features() & QDockWidget::DockWidgetClosable));
        state.insert(QStringLiteral("movable"),
                     bool(dock->features() & QDockWidget::DockWidgetMovable));
        state.insert(QStringLiteral("floatable"),
                     bool(dock->features() & QDockWidget::DockWidgetFloatable));
        docks.insert(dock->objectName(), state);
    }
    report.insert(QStringLiteral("defaults"), annotationConfig::defaults());
    report.insert(QStringLiteral("shortcuts"), shortcuts);
    report.insert(QStringLiteral("checks"), checks);
    report.insert(QStringLiteral("models"), models);
    report.insert(QStringLiteral("docks"), docks);
    QJsonArray classifierPrompts;
    for (const QStringList& labels :
         {QStringList{},
          QStringList{QStringLiteral("cat"), QStringLiteral("dog")},
          QStringList{QString::fromUtf8("类别甲"), QStringLiteral("a\"b")}}) {
        for (const bool singleLabel : {true, false})
            classifierPrompts.append(QJsonObject{
                    {"labels", QJsonArray::fromStringList(labels)},
                    {"single_label", singleLabel},
                    {"prompt",
                     annotationClassifierPrompt(labels, singleLabel)}});
    }
    report.insert(QStringLiteral("classifier_prompts"), classifierPrompts);
    report.insert(QStringLiteral("qt_version"),
                  QString::fromLatin1(qVersion()));
    report.insert(QStringLiteral("window_font"),
                  QJsonObject{{"family", window->font().family()},
                              {"point_size", window->font().pointSizeF()},
                              {"pixel_size", window->font().pixelSize()},
                              {"logical_dpi", window->logicalDpiY()}});
    auto* dark =
            window->findChild<QAction*>(QStringLiteral("AnnotationTheme_dark"));
    auto* light = window->findChild<QAction*>(
            QStringLiteral("AnnotationTheme_light"));
    if (!dark || !light) FAIL();
    const auto initialPalette = window->palette();
    const auto initialStyle = window->styleSheet();
    QJsonArray themeChoices;
    const auto chooseTheme = [&](QAction* action, bool accept) {
        bool matched = false;
        QTimer drive;
        drive.setSingleShot(true);
        QObject::connect(&drive, &QTimer::timeout, window, [&]() {
            auto* dialog =
                    qobject_cast<QDialog*>(QApplication::activeModalWidget());
            if (!dialog) return;
            auto* layout = qobject_cast<QVBoxLayout*>(dialog->layout());
            const auto labels = dialog->findChildren<QLabel*>();
            const auto buttons = dialog->findChildren<QPushButton*>();
            std::fprintf(stderr,
                         "Theme dialog: %s width=%d help=%d layout=%d "
                         "labels=%d buttons=%d cancel_width=%d ok_width=%d\n",
                         qPrintable(dialog->objectName()), dialog->width(),
                         bool(dialog->windowFlags() &
                              Qt::WindowContextHelpButtonHint),
                         layout ? layout->spacing() : -1, int(labels.size()),
                         int(buttons.size()),
                         buttons.isEmpty() ? -1 : buttons[0]->width(),
                         buttons.size() < 2 ? -1 : buttons[1]->width());
            matched = dialog->objectName() == "AnnotationThemeDialog" &&
                      dialog->windowTitle() == "Theme" &&
                      dialog->width() == 360 &&
                      !(dialog->windowFlags() &
                        Qt::WindowContextHelpButtonHint) &&
                      layout && layout->spacing() == 16 &&
                      layout->contentsMargins() == QMargins(20, 20, 20, 20) &&
                      labels.size() == 1 && labels[0]->wordWrap() &&
                      labels[0]->text().contains("after restarting") &&
                      buttons.size() == 2 && buttons[0]->text() == "Cancel" &&
                      buttons[1]->text() == "OK";
            if (matched)
                themeChoices.append(QJsonObject{
                        {"mode",
                         window->palette().color(QPalette::Window).lightness() <
                                         128
                                 ? "dark"
                                 : "light"},
                        {"accepted", accept},
                        {"width", dialog->width()},
                        {"spacing", layout->spacing()},
                        {"margins",
                         QJsonArray{layout->contentsMargins().left(),
                                    layout->contentsMargins().top(),
                                    layout->contentsMargins().right(),
                                    layout->contentsMargins().bottom()}},
                        {"label", labels[0]->text()},
                        {"dialog_style", dialog->styleSheet()},
                        {"cancel_style", buttons[0]->styleSheet()},
                        {"ok_style", buttons[1]->styleSheet()},
                        {"button_widths", QJsonArray{buttons[0]->width(),
                                                     buttons[1]->width()}}});
            if (argc >= 3)
                dialog->grab().save(
                        QString::fromLocal8Bit(argv[2]) +
                        (accept ? ".theme-accept.png" : ".theme-cancel.png"));
            if (buttons.size() == 2)
                buttons[accept ? 1 : 0]->click();
            else
                dialog->reject();
        });
        drive.start(0);
        action->trigger();
        return matched;
    };
    ASSERT_TRUE(chooseTheme(dark, false));
    ASSERT_FALSE(QSettings().contains("qAnyLabeling/theme"));
    ASSERT_TRUE(
            window->findChild<QAction*>("AnnotationTheme_auto")->isChecked());
    ASSERT_EQ(window->palette(), initialPalette);
    ASSERT_EQ(window->styleSheet(), initialStyle);
    ASSERT_TRUE(chooseTheme(dark, true));
    ASSERT_EQ(QSettings().value("qAnyLabeling/theme").toString(), "dark");
    ASSERT_TRUE(dark->isChecked());
    ASSERT_EQ(window->palette(), initialPalette);
    ASSERT_EQ(window->styleSheet(), initialStyle);
    auto* popup = window->findChild<QWidget*>("AnnotationThemePopup");
    ASSERT_TRUE(popup && popup->isVisible());
    ASSERT_EQ(popup->mapToGlobal(QPoint()),
              window->mapToGlobal(
                      QPoint((window->width() - popup->width()) / 2,
                             (window->height() - popup->height()) / 2)));
    const auto restart = [&]() {
        // A process restart constructs a fresh workspace from the saved theme.
        delete window;
        window = nullptr;
        plugin->getActions().first()->trigger();
        QApplication::processEvents();
        for (auto* widget : QApplication::topLevelWidgets())
            if (widget->objectName() == "qAnyLabelingWorkspace")
                window = qobject_cast<QMainWindow*>(widget);
    };
    restart();
    ASSERT_NE(window, nullptr);
    model = window->findChild<QComboBox*>("AnnotationModelFamily");
    ASSERT_NE(model, nullptr);
    auto panelStyles = [&]() {
        QJsonObject styles;
        auto* dock =
                window->findChild<QDockWidget*>(QStringLiteral("Description"));
        auto* panel = window->findChild<QFrame*>(
                QStringLiteral("AnnotationSidebarSection"));
        auto* description = window->findChild<QPlainTextEdit*>(
                QStringLiteral("AnnotationDescription"));
        auto* checkbox = window->findChild<QCheckBox*>(
                QStringLiteral("AnnotationDescriptionVisibility"));
        auto* canvas =
                window->findChild<QWidget*>(QStringLiteral("AnnotationCanvas"));
        if (!dock || !panel || !description || !checkbox || !canvas)
            return styles;
        styles.insert("dock", dock->styleSheet());
        styles.insert("panel", panel->styleSheet());
        styles.insert("description", description->styleSheet());
        styles.insert("checkbox", checkbox->styleSheet());
        QApplication::processEvents();
        const auto pixels = canvas->grab().toImage();
        styles.insert("canvas_background",
                      pixels.pixelColor(pixels.width() / 2, pixels.height() / 2)
                              .name());
        return styles;
    };
    const auto darkPanels = panelStyles();
    if (argc == 4) {
        model->setCurrentIndex(0);
        window->resize(1280, 800);
        QApplication::processEvents();
        if (!window->grab().save(QString::fromLocal8Bit(argv[3]))) FAIL();
    }
    QJsonObject colors;
    const QPalette palette = window->palette();
    const QMap<QString, QPalette::ColorRole> roles = {
            {"Window", QPalette::Window},
            {"WindowText", QPalette::WindowText},
            {"Base", QPalette::Base},
            {"AlternateBase", QPalette::AlternateBase},
            {"Text", QPalette::Text},
            {"BrightText", QPalette::BrightText},
            {"Button", QPalette::Button},
            {"ButtonText", QPalette::ButtonText},
            {"Highlight", QPalette::Highlight},
            {"HighlightedText", QPalette::HighlightedText},
            {"ToolTipBase", QPalette::ToolTipBase},
            {"ToolTipText", QPalette::ToolTipText},
            {"PlaceholderText", QPalette::PlaceholderText},
            {"Mid", QPalette::Mid},
            {"Dark", QPalette::Dark},
            {"Shadow", QPalette::Shadow}};
    const QMap<QString, QPalette::ColorGroup> groups = {
            {"Active", QPalette::Active},
            {"Inactive", QPalette::Inactive},
            {"Disabled", QPalette::Disabled}};
    for (auto group = groups.begin(); group != groups.end(); ++group)
        for (auto role = roles.begin(); role != roles.end(); ++role)
            colors.insert(group.key() + '/' + role.key(),
                          palette.color(group.value(), role.value()).name());
    report.insert(QStringLiteral("dark_palette"), colors);
    report.insert(QStringLiteral("dark_stylesheet_sha256"),
                  QString::fromLatin1(QCryptographicHash::hash(
                                              window->styleSheet().toUtf8(),
                                              QCryptographicHash::Sha256)
                                              .toHex()));
    light = window->findChild<QAction*>("AnnotationTheme_light");
    ASSERT_NE(light, nullptr);
    ASSERT_TRUE(chooseTheme(light, true));
    ASSERT_EQ(window->palette(), palette);
    restart();
    ASSERT_NE(window, nullptr);
    model = window->findChild<QComboBox*>("AnnotationModelFamily");
    ASSERT_NE(model, nullptr);
    report.insert(QStringLiteral("panel_styles"),
                  QJsonObject{{"dark", darkPanels}, {"light", panelStyles()}});
    report.insert(QStringLiteral("light_stylesheet_empty"),
                  window->styleSheet().isEmpty());
    report.insert(QStringLiteral("theme_choices"), themeChoices);
    if (shortcuts.size() < 80 || models.isEmpty() ||
        !checks.value(QStringLiteral("auto_save")).toBool() ||
        checks.value(QStringLiteral("store_data")).toBool() ||
        !checks.value(QStringLiteral("show_labels")).toBool()) {
        std::fprintf(stderr,
                     "Cold-start workspace configuration is incomplete: "
                     "shortcuts=%d models=%d checks=%s\n",
                     shortcuts.size(), models.size(),
                     QJsonDocument(checks)
                             .toJson(QJsonDocument::Compact)
                             .constData());
        FAIL();
    }
    // Reach settings through the same model/run controls as a user. The
    // settings handler is a private C++ method, not a Qt meta-object slot.
    const QString imagePath = settingsDir.filePath("remote-settings.png");
    QImage image(16, 16, QImage::Format_RGB888);
    image.fill(Qt::white);
    ASSERT_TRUE(image.save(imagePath));
    ASSERT_TRUE(QMetaObject::invokeMethod(window, "openImage",
                                          Qt::DirectConnection,
                                          Q_ARG(QString, imagePath)));
    const int remoteIndex = model->findText(QStringLiteral("Remote Server"));
    ASSERT_GE(remoteIndex, 0);
    model->setCurrentIndex(remoteIndex);
    auto* runButton = window->findChild<QPushButton*>(
            QStringLiteral("AnnotationRunModel"));
    ASSERT_NE(runButton, nullptr);
    ASSERT_TRUE(runButton->isEnabled());
    QJsonObject remoteSettings;
    for (const int savedTimeout : {0, 47}) {
        QSettings settings;
        if (savedTimeout)
            settings.setValue(
                    QStringLiteral("qAnyLabeling/remoteServerTimeout"),
                    savedTimeout);
        int actualTimeout = -1;
        QTimer::singleShot(0, window, [&actualTimeout]() {
            auto* dialog =
                    qobject_cast<QDialog*>(QApplication::activeModalWidget());
            if (!dialog) return;
            if (dialog->objectName() == QStringLiteral("RemoteServerDialog")) {
                if (auto* timeout = dialog->findChild<QSpinBox*>(
                            QStringLiteral("RemoteServerTimeout")))
                    actualTimeout = timeout->value();
            }
            dialog->reject();
        });
        runButton->click();
        ASSERT_EQ(actualTimeout,
                  savedTimeout ? savedTimeout
                               : RemoteServerClient::Settings{}.timeoutSec);
        remoteSettings.insert(savedTimeout ? QStringLiteral("saved_timeout")
                                           : QStringLiteral("default_timeout"),
                              actualTimeout);
    }
    QSettings().remove(QStringLiteral("qAnyLabeling/remoteServerTimeout"));
    report.insert(QStringLiteral("remote_server"), remoteSettings);
    const QByteArray data = QJsonDocument(report).toJson();
    if (argc >= 3) {
        QFile file(QString::fromLocal8Bit(argv[2]));
        if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size())
            FAIL();
    }
    std::printf("Default probe: %d shortcuts, %d model families, %d docks\n",
                shortcuts.size(), models.size(), docks.size());
    window->close();
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) return 2;
    probeArgc = argc;
    probeArgv = argv;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
