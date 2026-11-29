// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "qAnyLabeling.h"

#include <QCoreApplication>
#include <QIcon>
#include <QSettings>

#include "AnnotationWindow.h"
#include "AnyLabelingBatchCommand.h"
#include "LLMBatchCommand.h"

qAnyLabeling::qAnyLabeling(QObject* parent)
    : QObject(parent),
      ccStdPluginInterface(":/CC/plugin/qAnyLabeling/info.json") {
    // Source language-menu parity: load the persisted translation catalog
    // before any workspace widget is created. Untranslated strings fall
    // back to the English source text.
    applyPersistedLanguage();
    m_action = new QAction(tr("X-AnyLabeling Annotation"), this);
    m_action->setIcon(QIcon(":/CC/plugin/qAnyLabeling/images/icon.png"));
    m_action->setToolTip(tr("Open the X-AnyLabeling annotation workspace"));
    connect(m_action, &QAction::triggered, this, [this]() {
        // Re-read the persisted language so a change made in the Language
        // menu applies on the next open (close + reopen), matching the
        // prompt shown when the language is switched. A changed catalog
        // requires a rebuild; otherwise the closed workspace is reused.
        const QString language =
                QSettings()
                        .value(QStringLiteral("qAnyLabeling/language"),
                               QStringLiteral("en_US"))
                        .toString();
        if (m_window && language != m_windowLanguage) {
            m_window->deleteLater();
            m_window = nullptr;
        }
        if (!m_window) {
            applyPersistedLanguage();
            m_window = new AnnotationWindow(m_app ? m_app->getMainWindow()
                                                  : nullptr);
            // Source parity: the annotation workspace is a top-level OS
            // window with its own title bar, never a child embedded inside
            // the main-window client area. Closing hides the workspace so
            // reopening restores it without rebuilding the widget tree;
            // the parent main window owns its final teardown.
            m_window->setWindowFlag(Qt::Window, true);
            m_window->setAppInterface(m_app);
            m_windowLanguage = language;
        }
        // Upstream app.py opens the labeling window maximized; a hidden
        // workspace that already carries a window state is simply reshown.
        if (!m_window->isVisible() &&
            m_window->windowState() == Qt::WindowNoState)
            m_window->showMaximized();
        else
            m_window->show();
        m_window->raise();
        m_window->activateWindow();
    });
}

void qAnyLabeling::setMainAppInterface(ecvMainAppInterface* app) {
    ccStdPluginInterface::setMainAppInterface(app);
    if (m_window) m_window->setAppInterface(m_app);
}

void qAnyLabeling::applyPersistedLanguage() {
    const QString language =
            QSettings()
                    .value(QStringLiteral("qAnyLabeling/language"),
                           QStringLiteral("en_US"))
                    .toString();
    QCoreApplication::removeTranslator(&m_translator);
    if (language != QStringLiteral("en_US") &&
        m_translator.load(
                QStringLiteral(":/qAnyLabeling/translations/qanylabeling_%1.qm")
                        .arg(language))) {
        QCoreApplication::installTranslator(&m_translator);
    }
}

QList<QAction*> qAnyLabeling::getActions() { return {m_action}; }

void qAnyLabeling::registerCommands(ccCommandLineInterface* cmd) {
    if (cmd == nullptr) {
        return;
    }
    cmd->registerCommand(
            ccCommandLineInterface::Command::Shared(new CommandAnyLabelInfer));
    cmd->registerCommand(
            ccCommandLineInterface::Command::Shared(new CommandLLMGenerate));
}
