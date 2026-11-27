// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvTabbedMultiViewWidget.h"

#include <CVLog.h>
#include <QtCompat.h>
#include <Shortcuts/ecvKeySequences.h>
#include <Visualization/vtkGLView.h>
#include <ecvViewLayoutProxy.h>
#include <ecvViewManager.h>

#include <QAction>
#include <QApplication>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QKeyEvent>
#include <QLabel>
#include <QMenu>
#include <QMouseEvent>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWindow>

#include "ecvMultiViewWidget.h"

ecvTabbedMultiViewWidget::ecvTabbedMultiViewWidget(QWidget* parent)
    : QWidget(parent) {
    auto* mainLayout = new QGridLayout(this);
    mainLayout->setContentsMargins(0, 0, 0, 0);
    mainLayout->setSpacing(0);

    m_tabWidget = new QTabWidget(this);
    m_tabWidget->setTabsClosable(false);
    m_tabWidget->setMovable(true);
    m_tabWidget->setDocumentMode(true);
    mainLayout->addWidget(m_tabWidget, 0, 0);

    m_tabWidget->tabBar()->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_tabWidget->tabBar(), &QWidget::customContextMenuRequested, this,
            [this](const QPoint& pos) {
                QTabBar* tb = m_tabWidget->tabBar();
                int tabIdx = tb->tabAt(pos);
                if (tabIdx < 0) return;
                if (m_tabWidget->widget(tabIdx) == m_newTabWidget) return;

                auto* mvw = qobject_cast<ecvMultiViewWidget*>(
                        m_tabWidget->widget(tabIdx));
                if (!mvw || !mvw->layoutManager()) return;

                QMenu menu;

                menu.addAction(tr("Rename Tab"), [this, tabIdx]() {
                    bool ok = false;
                    QString current = m_tabWidget->tabText(tabIdx);
                    QString newName = QInputDialog::getText(
                            this, tr("Rename Tab"), tr("New name:"),
                            QLineEdit::Normal, current, &ok);
                    if (ok && !newName.isEmpty()) {
                        m_tabWidget->setTabText(tabIdx, newName);
                        auto* w = qobject_cast<ecvMultiViewWidget*>(
                                m_tabWidget->widget(tabIdx));
                        if (w && w->layoutManager()) {
                            w->layoutManager()->setName(newName);
                        }
                    }
                });

                if (!m_readOnly) {
                    auto* closeAct = menu.addAction(
                            tr("Close Tab"),
                            [this, tabIdx]() { closeTab(tabIdx); });
                    Q_UNUSED(closeAct);
                }

                auto* eqMenu = menu.addMenu(tr("Equalize Views"));
                eqMenu->addAction(tr("Horizontally"), [mvw]() {
                    mvw->layoutManager()->equalize(
                            ecvViewLayoutProxy::HORIZONTAL);
                });
                eqMenu->addAction(tr("Vertically"), [mvw]() {
                    mvw->layoutManager()->equalize(
                            ecvViewLayoutProxy::VERTICAL);
                });
                eqMenu->addAction(tr("Both"), [mvw]() {
                    mvw->layoutManager()->equalize();
                });

                menu.exec(tb->mapToGlobal(pos));
            });

    addNewTabWidget();

    auto command = [this](const QString& id, const QString& label,
                          const QKeySequence& key, auto trigger) {
        auto* action = new QAction(label, this);
        action->setObjectName(id);
        action->setShortcut(key);
        action->setShortcutContext(Qt::WindowShortcut);
        addAction(action);
        ecvKeySequences::instance().registerCommand(id, action, tr("Layout"));
        connect(action, &QAction::triggered, this, trigger);
    };
    command("actionPreviousTab", tr("Previous Tab"),
            QKeySequence(Qt::CTRL | Qt::Key_PageUp), [this]() {
                int cur = m_tabWidget->currentIndex();
                if (tabCount() > 1 && cur > 0) setCurrentTab(cur - 1);
            });
    command("actionNextTab", tr("Next Tab"),
            QKeySequence(Qt::CTRL | Qt::Key_PageDown), [this]() {
                int cur = m_tabWidget->currentIndex();
                if (tabCount() > 1 && cur < tabCount() - 1)
                    setCurrentTab(cur + 1);
            });
    command("actionNewTab", tr("New Tab"),
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_T),
            [this]() { createTab(); });
    command("actionCloseTab", tr("Close Tab"),
            QKeySequence(Qt::CTRL | Qt::Key_W), [this]() {
                if (!m_readOnly && tabCount() > 0)
                    closeTab(m_tabWidget->currentIndex());
            });

    connect(m_tabWidget, &QTabWidget::currentChanged, this,
            &ecvTabbedMultiViewWidget::onCurrentTabChanged);

    connect(m_tabWidget, &QTabWidget::tabBarClicked, this, [this](int index) {
        if (m_tabWidget->currentIndex() == 0 && m_tabWidget->count() == 1) {
            createTab();
        }
        Q_UNUSED(index);
    });
}

ecvTabbedMultiViewWidget::~ecvTabbedMultiViewWidget() {
    exitFullScreenIfActive();
}

// ============================================================================
// Tab creation
// ============================================================================

int ecvTabbedMultiViewWidget::createTab() {
    auto* layout = new ecvViewLayoutProxy(this);

    QSet<int> usedNumbers;
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        QString text = m_tabWidget->tabText(i);
        const auto rx = qtCompatRegExp(
                QRegularExpression::anchoredPattern("Layout #(\\d+)"));
        const auto match = rx.match(text);
        if (match.hasMatch()) {
            usedNumbers.insert(match.captured(1).toInt());
        }
    }
    int nextNum = 1;
    while (usedNumbers.contains(nextNum)) ++nextNum;
    m_layoutCounter = qMax(m_layoutCounter, nextNum);
    layout->setName(tr("Layout #%1").arg(nextNum));
    CVLog::PrintDebug("[Tab] createTab: name='%s' usedNumbers=%d nextNum=%d",
                      qPrintable(layout->name()), usedNumbers.size(), nextNum);

    ecvViewManager::instance().registerLayout(layout);

    auto* mvw = createMultiViewWidget(layout);

    int insertPos = m_newTabWidget ? m_tabWidget->indexOf(m_newTabWidget)
                                   : m_tabWidget->count();
    if (insertPos < 0) insertPos = m_tabWidget->count();

    int idx = m_tabWidget->insertTab(insertPos, mvw, layout->name());
    setupTabButtons(idx);
    m_tabWidget->setCurrentIndex(idx);

    return idx;
}

int ecvTabbedMultiViewWidget::createTabWithView(vtkGLView* view) {
    int idx = createTab();
    auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(idx));
    if (mvw && mvw->layoutManager() && view) {
        mvw->layoutManager()->assignView(0, view);
    }
    return idx;
}

ecvMultiViewWidget* ecvTabbedMultiViewWidget::createMultiViewWidget(
        ecvViewLayoutProxy* layout) {
    auto* mvw = new ecvMultiViewWidget(m_tabWidget);
    mvw->setViewFactory(m_viewFactory);
    mvw->setFrameFactory(m_frameFactory);
    mvw->setFrameWiredCallback(m_frameWiredCallback);
    mvw->setLayoutManager(layout);
    mvw->setDecorationsVisibility(m_decorationsVisible);

    connect(mvw, &ecvMultiViewWidget::frameActivated, this, [this, mvw]() {
        int idx = m_tabWidget->indexOf(mvw);
        if (idx >= 0 && m_tabWidget->currentIndex() != idx) {
            m_tabWidget->setCurrentIndex(idx);
        }
    });

    connect(layout, &ecvViewLayoutProxy::nameChanged, this,
            [this, mvw](const QString& name) {
                int idx = m_tabWidget->indexOf(mvw);
                if (idx >= 0) m_tabWidget->setTabText(idx, name);
            });

    connect(mvw, &ecvMultiViewWidget::viewClosing, this,
            &ecvTabbedMultiViewWidget::viewClosing);

    return mvw;
}

// ============================================================================
// Tab operations
// ============================================================================

void ecvTabbedMultiViewWidget::closeTab(int index) {
    CVLog::PrintDebug("[Tab] closeTab: index=%d count=%d", index,
                      m_tabWidget->count());
    if (index < 0 || index >= m_tabWidget->count()) return;
    if (m_tabWidget->widget(index) == m_newTabWidget) return;

    auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(index));
    if (!mvw) return;

    CVLog::PrintDebug("[Tab] closeTab: closing '%s'",
                      qPrintable(m_tabWidget->tabText(index)));

    // Suppress auto-creation in onCurrentTabChanged while closing
    m_closingTab = true;

    QList<vtkGLView*> orphanedViews = mvw->destroyAllViews();

    for (auto* glView : orphanedViews) {
        if (!glView) continue;
        ecvViewManager::instance().unregisterView(glView);
        QWidget* vw = glView->asWidget();
        if (vw) {
            vw->setParent(nullptr);
            vw->hide();
        }
    }

    auto* layout = mvw->layoutManager();
    if (layout) ecvViewManager::instance().unregisterLayout(layout);
    m_tabWidget->removeTab(index);
    mvw->deleteLater();
    if (layout) layout->deleteLater();

    // Select the first real tab if available BEFORE clearing the guard
    // to prevent premature rebindToolsToActiveView on destroyed views
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        if (m_tabWidget->widget(i) != m_newTabWidget) {
            m_tabWidget->setCurrentIndex(i);
            break;
        }
    }

    // Clear the guard AFTER tab switch is complete
    m_closingTab = false;

    int realCount = tabCount();
    if (!m_readOnly && realCount == 0) {
        m_layoutCounter = 0;
        createTab();
    }

    if (!orphanedViews.isEmpty()) {
        QTimer::singleShot(0, this, [orphanedViews]() {
            for (auto* glView : orphanedViews) {
                if (glView) glView->deleteLater();
            }
        });
    }
}

void ecvTabbedMultiViewWidget::setCurrentTab(int index) {
    if (index >= 0 && index < m_tabWidget->count()) {
        m_tabWidget->setCurrentIndex(index);
    }
}

void ecvTabbedMultiViewWidget::onCurrentTabChanged(int index) {
    if (index < 0) return;

    CVLog::PrintDebug(
            "[Tab] onCurrentTabChanged: index=%d closingTab=%d count=%d", index,
            m_closingTab, m_tabWidget->count());

    // Don't auto-create a new tab when closing shifts selection to "+"
    if (m_closingTab) return;

    QWidget* currentWidget = m_tabWidget->widget(index);
    if (auto* mvw = qobject_cast<ecvMultiViewWidget*>(currentWidget)) {
        mvw->makeFrameActive();
        // QTabWidget hides non-current pages, which invalidates VTK
        // framebuffers.  makeFrameActive() only redraws the active view.
        // Schedule a deferred redraw for ALL views so non-active split
        // panes also repaint their VTK content.
        mvw->redrawAllViews();
    } else if (currentWidget == m_newTabWidget && m_tabWidget->count() > 1) {
        int newIdx = createTab();
        setCurrentTab(newIdx);
        return;
    }

    emit currentTabChanged(index);
}

void ecvTabbedMultiViewWidget::onTabCloseRequested(int index) {
    closeTab(index);
}

// ============================================================================
// "+" tab management (ParaView pattern)
// ============================================================================

void ecvTabbedMultiViewWidget::addNewTabWidget() {
    if (m_newTabWidget) return;

    m_newTabWidget = new QWidget(m_tabWidget);
    m_newTabWidget->setObjectName("NewTabPlaceholder");
    m_tabWidget->addTab(m_newTabWidget, QStringLiteral("+"));

    int idx = m_tabWidget->indexOf(m_newTabWidget);
    m_tabWidget->tabBar()->setTabButton(idx, QTabBar::LeftSide, nullptr);
    m_tabWidget->tabBar()->setTabButton(idx, QTabBar::RightSide, nullptr);
    m_tabWidget->tabBar()->setTabToolTip(idx, tr("New Layout Tab"));
}

void ecvTabbedMultiViewWidget::removeNewTabWidget() {
    if (!m_newTabWidget) return;
    m_tabWidget->removeTab(m_tabWidget->indexOf(m_newTabWidget));
    delete m_newTabWidget;
    m_newTabWidget = nullptr;
}

// ============================================================================
// Tab buttons (popout + close per tab, ParaView pqTabWidget pattern)
// ============================================================================

void ecvTabbedMultiViewWidget::setupTabButtons(int tabIndex) {
    auto* popoutLabel = new QLabel();
    popoutLabel->setObjectName("popout");
    popoutLabel->setToolTip(popoutTooltip(false));
    popoutLabel->setPixmap(
            popoutLabel->style()
                    ->standardIcon(popoutPixmap(false))
                    .pixmap(TAB_BUTTON_PIXMAP_SIZE, TAB_BUTTON_PIXMAP_SIZE));
    m_tabWidget->tabBar()->setTabButton(tabIndex, QTabBar::LeftSide,
                                        popoutLabel);
    popoutLabel->installEventFilter(this);

    auto* closeLabel = new QLabel();
    closeLabel->setObjectName("close");
    closeLabel->setToolTip(tr("Close Tab"));
    closeLabel->setPixmap(
            closeLabel->style()
                    ->standardIcon(QStyle::SP_TitleBarCloseButton)
                    .pixmap(TAB_BUTTON_PIXMAP_SIZE, TAB_BUTTON_PIXMAP_SIZE));
    m_tabWidget->tabBar()->setTabButton(tabIndex, QTabBar::RightSide,
                                        closeLabel);
    closeLabel->installEventFilter(this);
    closeLabel->setVisible(!m_readOnly);
}

int ecvTabbedMultiViewWidget::tabButtonIndex(
        QWidget* button, QTabBar::ButtonPosition pos) const {
    auto* bar = m_tabWidget->tabBar();
    for (int i = 0; i < bar->count(); ++i) {
        if (bar->tabButton(i, pos) == button) return i;
    }
    return -1;
}

QString ecvTabbedMultiViewWidget::popoutTooltip(bool poppedOut) {
    return poppedOut ? tr("Bring popped out window back to the frame")
                     : tr("Pop out layout in separate window");
}

QStyle::StandardPixmap ecvTabbedMultiViewWidget::popoutPixmap(bool poppedOut) {
    return poppedOut ? QStyle::SP_TitleBarNormalButton
                     : QStyle::SP_TitleBarMaxButton;
}

static bool belongsToWindowHost(QObject* object, QWidget* host) {
    if (!object || !host) return false;
    auto* hostWindow = host->windowHandle();
    if (object == host || object == hostWindow) return true;
    if (auto* widget = qobject_cast<QWidget*>(object)) {
        for (auto* parent = widget; parent; parent = parent->parentWidget())
            if (parent == host) return true;
        object = widget->window()->windowHandle();
    }
    auto* window = qobject_cast<QWindow*>(object);
    for (auto* current = window; current;) {
        if (current == hostWindow) return true;
        current = current->parent() ? current->parent()
                                    : current->transientParent();
    }
    return false;
}

bool ecvTabbedMultiViewWidget::eventFilter(QObject* obj, QEvent* evt) {
    if (m_fullScreenWindow && (evt->type() == QEvent::ShortcutOverride ||
                               evt->type() == QEvent::KeyPress)) {
        auto* host = m_fullScreenWindow.data();
        QWidget* popup = QApplication::activePopupWidget();
        if (popup && belongsToWindowHost(popup, host)) return false;
        QWidget* modal = QApplication::activeModalWidget();
        if (modal && belongsToWindowHost(modal, host)) return false;
        if (belongsToWindowHost(obj, host)) {
            auto* key = static_cast<QKeyEvent*>(evt);
            // Escape is contextual cancellation. Configurable fullscreen
            // toggles (including chords) are dispatched by their QActions.
            if (key->key() == Qt::Key_Escape &&
                key->modifiers() == Qt::NoModifier) {
                key->accept();
                if (evt->type() == QEvent::KeyPress && !key->isAutoRepeat()) {
                    const QPointer<QWidget> exiting(host);
                    QTimer::singleShot(0, this, [this, exiting]() {
                        if (!exiting || m_fullScreenWindow != exiting) return;
                        if (m_fullScreenActiveFrame)
                            toggleFullScreenActiveView();
                        else
                            toggleFullScreen();
                    });
                }
                return true;
            }
        }
    }
    if (evt->type() == QEvent::MouseButtonRelease &&
        qobject_cast<QLabel*>(obj) &&
        static_cast<QWidget*>(obj)->parentWidget() == m_tabWidget->tabBar()) {
        auto* me = dynamic_cast<QMouseEvent*>(evt);
        if (me && me->button() == Qt::LeftButton) {
            int closeIdx = tabButtonIndex(qobject_cast<QWidget*>(obj),
                                          QTabBar::RightSide);
            CVLog::PrintDebug(
                    "[Tab] eventFilter: close button click, closeIdx=%d",
                    closeIdx);
            if (closeIdx != -1) {
                closeTab(closeIdx);
                return true;
            }

            int popoutIdx = tabButtonIndex(qobject_cast<QWidget*>(obj),
                                           QTabBar::LeftSide);
            if (popoutIdx != -1) {
                auto* mvw = qobject_cast<ecvMultiViewWidget*>(
                        m_tabWidget->widget(popoutIdx));
                if (mvw) {
                    auto* label = qobject_cast<QLabel*>(obj);
                    bool poppedOut = mvw->togglePopout();
                    label->setPixmap(
                            label->style()
                                    ->standardIcon(popoutPixmap(poppedOut))
                                    .pixmap(TAB_BUTTON_PIXMAP_SIZE,
                                            TAB_BUTTON_PIXMAP_SIZE));
                    label->setToolTip(popoutTooltip(poppedOut));
                }
                return true;
            }
        }
    }
    return QWidget::eventFilter(obj, evt);
}

// ============================================================================
// Query
// ============================================================================

ecvViewLayoutProxy* ecvTabbedMultiViewWidget::layoutProxy() const {
    auto* mvw = currentMultiView();
    return mvw ? mvw->layoutManager() : nullptr;
}

ecvMultiViewWidget* ecvTabbedMultiViewWidget::currentMultiView() const {
    return qobject_cast<ecvMultiViewWidget*>(m_tabWidget->currentWidget());
}

ecvMultiViewWidget* ecvTabbedMultiViewWidget::findTab(
        ecvViewLayoutProxy* layout) const {
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (mvw && mvw->layoutManager() == layout) return mvw;
    }
    return nullptr;
}

QList<ecvViewLayoutProxy*> ecvTabbedMultiViewWidget::allLayouts() const {
    QList<ecvViewLayoutProxy*> result;
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (mvw && mvw->layoutManager()) result.append(mvw->layoutManager());
    }
    return result;
}

QList<ecvGenericGLDisplay*> ecvTabbedMultiViewWidget::allViews() const {
    QList<ecvGenericGLDisplay*> result;
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (mvw) result.append(mvw->viewProxies());
    }
    return result;
}

int ecvTabbedMultiViewWidget::tabCount() const {
    return m_tabWidget->count() - (m_newTabWidget ? 1 : 0);
}

QSize ecvTabbedMultiViewWidget::clientSize() const {
    if (m_tabWidget->currentWidget()) {
        return m_tabWidget->currentWidget()->size();
    }
    return size();
}

// ============================================================================
// Read-only mode
// ============================================================================

void ecvTabbedMultiViewWidget::setReadOnly(bool val) {
    if (m_readOnly == val) return;
    m_readOnly = val;

    QList<QLabel*> closeLabels = m_tabWidget->findChildren<QLabel*>("close");
    for (QLabel* label : closeLabels) {
        label->setVisible(!val);
    }

    if (val) {
        removeNewTabWidget();
    } else {
        addNewTabWidget();
    }
}

// ============================================================================
// Decorations
// ============================================================================

void ecvTabbedMultiViewWidget::setTabVisibility(bool visible) {
    m_tabBarVisible = visible;
    m_tabWidget->tabBar()->setVisible(visible);
}

void ecvTabbedMultiViewWidget::setDecorationsVisibility(bool visible) {
    m_decorationsVisible = visible;
    m_tabWidget->tabBar()->setVisible(visible);

    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (mvw) mvw->setDecorationsVisibility(visible);
    }
}

void ecvTabbedMultiViewWidget::toggleWidgetDecoration() {
    setDecorationsVisibility(!m_decorationsVisible);
}

void ecvTabbedMultiViewWidget::lockViewSize(const QSize& size) {
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (mvw) mvw->lockViewSize(size);
    }
    emit viewSizeLocked(!size.isEmpty());
}

void ecvTabbedMultiViewWidget::exitFullScreenIfActive() {
    if (!m_fullScreenWindow) return;
    qApp->removeEventFilter(this);
    // Hide the old hierarchy first so style focus frames detach before
    // reparenting.
    m_fullScreenWindow->hide();

    if (m_fullScreenActiveFrame) {
        auto widgets = m_fullScreenWindow->findChildren<QWidget*>(
                QString(), Qt::FindDirectChildrenOnly);
        for (auto* wid : widgets) {
            if (wid->objectName() == "QVTKWidgetCustom" ||
                wid->inherits("QVTKOpenGLNativeWidget")) {
                if (auto* layout = m_fullScreenActiveFrame->layout()) {
                    layout->addWidget(wid);
                }
            }
        }
    }

    if (m_fullScreenWindow->layout()) {
        m_fullScreenWindow->layout()->removeWidget(m_tabWidget);
    }
    restoreTabWidgetToLayout();
    if (m_fullScreenWindow) {
        m_fullScreenWindow->hide();
        delete m_fullScreenWindow.data();
    }
    m_fullScreenActiveFrame = nullptr;
}

void ecvTabbedMultiViewWidget::restoreTabWidgetToLayout() {
    if (auto* grid = qobject_cast<QGridLayout*>(layout())) {
        grid->addWidget(m_tabWidget, 0, 0);
    } else {
        layout()->addWidget(m_tabWidget);
    }
    m_tabWidget->show();
    layout()->activate();
    updateGeometry();
}

void ecvTabbedMultiViewWidget::refreshLayoutAfterFullScreen() {
    if (!m_tabWidget || m_fullScreenWindow ||
        ecvViewManager::instance().isShuttingDown())
        return;

    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (!mvw) continue;
        mvw->normalizeViewFrameLayout();
        for (auto* display : mvw->viewProxies()) {
            if (!display) continue;
            QWidget* vw = display->asWidget();
            if (!vw) continue;
#ifdef USE_VTK_BACKEND
            auto* glView = dynamic_cast<vtkGLView*>(display);
            if (glView && vw->width() > 1 && vw->height() > 1) {
                glView->resizeGL(vw->width(), vw->height());
                glView->redraw(false, true);
            }
#endif
        }
    }
    layout()->activate();
    updateGeometry();
    update();
}

void ecvTabbedMultiViewWidget::addFullScreenExitButton(QWidget* host) {
    // Reparenting a render widget changes Qt's shortcut window. Associate
    // the existing command objects with this host instead of cloning keys.
    QWidget* mainWindow = window();
    for (auto* action : mainWindow->findChildren<QAction*>())
        if (action->property("shortcutViewCommand").toBool())
            host->addAction(action);
    if (m_fullScreenActiveFrame && m_fullScreenActiveFrame->parentWidget()) {
        for (auto* action : m_fullScreenActiveFrame->parentWidget()->actions())
            host->addAction(action);
    }
    auto* button = new QToolButton(host);
    button->setObjectName(QStringLiteral("FullScreenExitButton"));
    button->setIcon(QIcon(
            QStringLiteral(":/Resources/images/svg/main/toolMainExit.svg")));
    button->setToolTip(tr("Exit full screen (Esc)"));
    button->setAccessibleName(tr("Exit full screen"));
    button->setAutoRaise(false);
    button->move(8, 8);
    button->show();
    button->raise();
    connect(
            button, &QToolButton::clicked, this,
            [this]() {
                if (m_fullScreenActiveFrame)
                    toggleFullScreenActiveView();
                else
                    toggleFullScreen();
            },
            Qt::QueuedConnection);
}

void ecvTabbedMultiViewWidget::toggleFullScreen() {
    if (m_fullScreenWindow && !m_fullScreenActiveFrame) {
        exitFullScreenIfActive();
        emit fullScreenEnabled(false);
        QTimer::singleShot(
                0, this,
                &ecvTabbedMultiViewWidget::refreshLayoutAfterFullScreen);
    } else if (!m_fullScreenWindow) {
        auto* fsw = new QWidget(this, Qt::Window);
        m_fullScreenWindow = fsw;
        fsw->setObjectName("FullScreenWindow");
        m_tabWidget->hide();
        layout()->removeWidget(m_tabWidget);

        auto* gl = new QGridLayout(fsw);
        gl->setSpacing(0);
        gl->setContentsMargins(0, 0, 0, 0);
        gl->addWidget(m_tabWidget, 0, 0);
        m_tabWidget->show();
        qApp->installEventFilter(this);
        fsw->showFullScreen();
        fsw->activateWindow();
        addFullScreenExitButton(fsw);
        emit fullScreenEnabled(true);
    }

    setDecorationsVisibility(m_fullScreenWindow == nullptr);
}

void ecvTabbedMultiViewWidget::toggleFullScreenActiveView() {
    if (m_fullScreenWindow) {
        qApp->removeEventFilter(this);
        auto widgets = m_fullScreenWindow->findChildren<QWidget*>(
                QString(), Qt::FindDirectChildrenOnly);
        if (m_fullScreenActiveFrame) {
            for (auto* wid : widgets) {
                if (wid->objectName() == "QVTKWidgetCustom" ||
                    wid->inherits("QVTKOpenGLNativeWidget")) {
                    m_fullScreenActiveFrame->layout()->addWidget(wid);
                }
            }
        }
        restoreTabWidgetToLayout();
        if (m_fullScreenWindow) {
            m_fullScreenWindow->hide();
            delete m_fullScreenWindow.data();
        }
        m_fullScreenActiveFrame = nullptr;
        emit fullScreenActiveViewEnabled(false);
        setDecorationsVisibility(true);
        QTimer::singleShot(
                0, this,
                &ecvTabbedMultiViewWidget::refreshLayoutAfterFullScreen);
        return;
    }

    layout()->removeWidget(m_tabWidget);

    auto* fsw = new QWidget(this, Qt::Window);
    m_fullScreenWindow = fsw;
    fsw->setObjectName("FullScreenWindow");

    auto* gl = new QGridLayout(fsw);
    gl->setSpacing(0);
    gl->setContentsMargins(0, 0, 0, 0);

    auto* mvw = currentMultiView();
    QWidget* activeFrame = mvw ? mvw->activeFrame() : nullptr;
    if (!activeFrame) {
        delete m_fullScreenWindow;
        restoreTabWidgetToLayout();
        return;
    }

    auto vtkWidgets = activeFrame->findChildren<QWidget*>();
    for (auto* wid : vtkWidgets) {
        if (wid->objectName() == "QVTKWidgetCustom" ||
            wid->inherits("QVTKOpenGLNativeWidget")) {
            m_fullScreenActiveFrame =
                    qobject_cast<QFrame*>(wid->parentWidget());
            gl->addWidget(wid, 0, 0);
            break;
        }
    }

    if (!m_fullScreenActiveFrame) {
        delete m_fullScreenWindow;
        restoreTabWidgetToLayout();
        return;
    }

    qApp->installEventFilter(this);
    fsw->showFullScreen();
    fsw->activateWindow();
    addFullScreenExitButton(fsw);
    emit fullScreenActiveViewEnabled(true);
}

void ecvTabbedMultiViewWidget::reset() {
    for (int cc = m_tabWidget->count() - 1; cc > 1; --cc) {
        if (m_tabWidget->widget(cc) != m_newTabWidget) {
            closeTab(cc);
        }
    }

    auto* mvw = currentMultiView();
    if (mvw) mvw->reset();
}

QSize ecvTabbedMultiViewWidget::preview(const QSize& previewSize) {
    if (auto* mvw = currentMultiView()) {
        mvw->lockViewSize(previewSize);
        return previewSize.isEmpty() ? QSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX)
                                     : previewSize;
    }
    return QSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX);
}

// ============================================================================
// Session persistence
// ============================================================================

QJsonObject ecvTabbedMultiViewWidget::saveLayoutState() const {
    QJsonObject state;
    state["tab_count"] = tabCount();
    state["current_tab"] = m_tabWidget->currentIndex();

    QJsonArray tabs;
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        if (m_tabWidget->widget(i) == m_newTabWidget) continue;
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        QJsonObject tabState;
        if (mvw && mvw->layoutManager()) {
            tabState["layout"] = mvw->layoutManager()->saveState();
        }
        tabs.append(tabState);
    }
    state["tabs"] = tabs;
    return state;
}

bool ecvTabbedMultiViewWidget::restoreLayoutState(const QJsonObject& state) {
    int tc = state["tab_count"].toInt(1);
    int currentTab = state["current_tab"].toInt(0);
    QJsonArray tabs = state["tabs"].toArray();

    if (tc <= 1 && tabs.size() <= 1) {
        auto layoutObj = tabs.isEmpty()
                                 ? QJsonObject()
                                 : tabs[0].toObject()["layout"].toObject();
        auto cells = layoutObj["cells"].toArray();
        if (cells.size() <= 1) return false;
    }

    for (int i = tabCount() - 1; i >= 1; --i) {
        int widgetIdx = -1;
        int real = 0;
        for (int j = 0; j < m_tabWidget->count(); ++j) {
            if (m_tabWidget->widget(j) == m_newTabWidget) continue;
            if (real == i) {
                widgetIdx = j;
                break;
            }
            ++real;
        }
        if (widgetIdx >= 0) {
            auto* mvw = qobject_cast<ecvMultiViewWidget*>(
                    m_tabWidget->widget(widgetIdx));
            if (mvw) {
                mvw->destroyAllViews();
                auto* layout = mvw->layoutManager();
                if (layout) ecvViewManager::instance().unregisterLayout(layout);
                m_tabWidget->removeTab(widgetIdx);
                mvw->deleteLater();
                if (layout) layout->deleteLater();
            }
        }
    }

    // ParaView restores the layout STRUCTURE (splits, fractions, tab names)
    // but does NOT create views for every saved cell. Views are reconnected
    // by the caller (MainWindow assigns the primary view, user creates new
    // ones via "Create Render View" placeholders or the view factory).
    for (int i = 0; i < tc; ++i) {
        int tabIdx;
        if (i == 0) {
            tabIdx = 0;
        } else {
            tabIdx = createTab();
        }

        if (i < tabs.size()) {
            QJsonObject tabState = tabs[i].toObject();
            QJsonObject layoutState = tabState["layout"].toObject();

            auto* mvw = qobject_cast<ecvMultiViewWidget*>(
                    m_tabWidget->widget(tabIdx));
            if (mvw && mvw->layoutManager() && !layoutState.isEmpty()) {
                mvw->layoutManager()->loadState(layoutState);
            }
        }
    }

    if (currentTab >= 0 && currentTab < m_tabWidget->count())
        m_tabWidget->setCurrentIndex(currentTab);

    return true;
}

void ecvTabbedMultiViewWidget::setViewCloseButtonsEnabled(bool enabled) {
    for (int i = 0; i < m_tabWidget->count(); ++i) {
        auto* mvw = qobject_cast<ecvMultiViewWidget*>(m_tabWidget->widget(i));
        if (mvw) mvw->setViewCloseButtonsEnabled(enabled);
    }
}
