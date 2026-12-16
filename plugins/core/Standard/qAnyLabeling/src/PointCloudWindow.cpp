// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PointCloudWindow.h"

#include <QAbstractItemView>
#include <QActionGroup>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontMetrics>
#include <QFormLayout>
#include <QFrame>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QLocale>
#include <QMatrix4x4>
#include <QMenu>
#include <QMessageBox>
#include <QMouseEvent>
#include <QOpenGLBuffer>
#include <QOpenGLFramebufferObject>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLVertexArrayObject>
#include <QOpenGLWidget>
#include <QPainter>
#include <QPen>
#include <QPolygonF>
#include <QProgressDialog>
#include <QPushButton>
#include <QResizeEvent>
#include <QSaveFile>
#include <QScopedValueRollback>
#include <QScrollArea>
#include <QSet>
#include <QSettings>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSplitter>
#include <QStandardItemModel>
#include <QStatusBar>
#include <QSurfaceFormat>
#include <QTabBar>
#include <QTabWidget>
#include <QThread>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>
#include <QVariantAnimation>
#include <QVector2D>
#include <QWheelEvent>
#include <QtConcurrent>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <memory>

#include "AnnotationChatConfig.h"
#include "PointCloudCameraPanel.h"
#include "PointCloudColors.h"
#include "PointCloudControls.h"
#include "PointCloudCuboidView.h"
#include "PointCloudDatasetExporter.h"
#include "PointCloudIcons.h"
#include "PointCloudTaskDialog.h"
#include "PointCloudView.h"
#include "PointCloudViewTransform.h"
#include "QtCompat.h"

namespace {
bool windowFailure(QString* error, const QString& message) {
    if (error) *error = message;
    return false;
}

QVector<PointCloudDatasetImportClass> datasetClasses(
        const QMap<quint16, QString>& names,
        const QMap<quint16, QColor>& colors) {
    QVector<PointCloudDatasetImportClass> result;
    for (auto it = names.cbegin(); it != names.cend(); ++it)
        result.append({int(it.key()), it.value(),
                       colors.value(it.key(), pointCloudIdColor(it.key()))});
    return result;
}

// Upstream _frame_label_path: <stem>.label inside the label output directory.
QString labelOutput(const QString& path, const QString& directory) {
    return directory.isEmpty()
                   ? QString()
                   : QDir(directory).filePath(
                             QFileInfo(path).completeBaseName() + ".label");
}

// The source labels of a point cloud (upstream label_candidates without a
// directory): the label next to it, else the dataset's labels/ folder.
void sourceLabelPaths(const QString& path, QString* direct, QString* sibling) {
    const QFileInfo source(path);
    const QDir base =
            source.dir().dirName() == QStringLiteral("velodyne")
                    ? QDir(source.dir().absolutePath() + QStringLiteral("/.."))
                    : source.dir();
    *direct = source.dir().filePath(source.completeBaseName() + ".label");
    *sibling = base.filePath("labels/" + source.completeBaseName() + ".label");
}

// Upstream _output_directory_key: the setting that remembers the output
// directory of a dataset (_dataset_path: the parent of a velodyne scan).
QString outputDirectoryKey(const QString& path) {
    const QFileInfo source(path);
    const QString dataset =
            source.dir().dirName() == QStringLiteral("velodyne")
                    ? QDir(source.dir().absolutePath() + QStringLiteral("/.."))
                              .absolutePath()
                    : source.dir().absolutePath();
    return QStringLiteral("output_directories/") +
           QString::fromLatin1(
                   QCryptographicHash::hash(QFile::encodeName(dataset),
                                            QCryptographicHash::Sha256)
                           .toHex());
}

// Upstream _request_frame: an absent output-directory label is read from the
// source labels instead, while it remains the frame's unsaved target.
bool outputLabelAbsent(const QString& path,
                       const QString& labelPath,
                       const QString& directory) {
    const QString output = labelOutput(path, directory);
    const QFileInfo info(labelPath);
    return !output.isEmpty() && labelPath == output && !info.exists() &&
           !info.isSymLink();
}

// Upstream _review_signature: the source plus every existing result file.
QString reviewSignature(const QString& path, const QString& target) {
    const QString boxes = pointCloudCuboidPath(target);
    const QFileInfo source(path), labels(target), cuboids(boxes);
    if (!source.exists() || (!labels.exists() && !cuboids.exists())) return {};
    QString signature =
            QString::number(source.size()) + QLatin1Char(':') +
            QString::number(source.lastModified().toMSecsSinceEpoch());
    for (const QFileInfo& member : {labels, cuboids})
        if (member.exists())
            signature +=
                    QLatin1Char(':') + QString::number(member.size()) +
                    QLatin1Char(':') +
                    QString::number(member.lastModified().toMSecsSinceEpoch());
    return signature;
}

QString reviewKey(const QString& target) {
    return QStringLiteral("reviewed/") +
           QString::fromLatin1(
                   QCryptographicHash::hash(QFile::encodeName(target),
                                            QCryptographicHash::Sha256)
                           .toHex());
}

// Python's f"{n:,}": thousands separators for the default locale.
QString groupedCount(int count) { return QLocale().toString(count); }

// Upstream _list: the shared configuration of every point cloud list.
void setupList(QListWidget* list, const QString& title) {
    list->setObjectName(QStringLiteral("pointcloudList"));
    list->setProperty("pointcloudList", true);
    list->setAccessibleName(title);
    list->setUniformItemSizes(true);
    list->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Ignored);
    list->setVerticalScrollMode(QAbstractItemView::ScrollPerPixel);
    list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setTextElideMode(Qt::ElideRight);
}

// Upstream set_header: the panel header row sits at layout index 0; binding
// it keeps the header buttons over the row control columns.
void bindListHeader(PointCloudListWidget* list, QVBoxLayout* host) {
    list->setHeaderLayout(
            qobject_cast<QHBoxLayout*>(host->itemAt(0)->layout()));
}

// Upstream _update_file_item: name, result check state, reviewed dot, tooltip.
void updateFileItem(QListWidget* list,
                    int row,
                    const QString& path,
                    const QString& target,
                    bool current,
                    bool dirty) {
    const QString boxes = pointCloudCuboidPath(target);
    auto* item = list->item(row);
    item->setText(QFileInfo(path).fileName());
    item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
    item->setCheckState(QFileInfo::exists(target) || QFileInfo::exists(boxes)
                                ? Qt::Checked
                                : Qt::Unchecked);
    const QString signature = reviewSignature(path, target);
    bool reviewed =
            !signature.isEmpty() && QSettings(QStringLiteral("anylabeling"),
                                              QStringLiteral("pointcloud"))
                                                    .value(reviewKey(target))
                                                    .toString() == signature;
    if (current && dirty) reviewed = false;
    const bool dark = pointCloudDarkTheme(list);
    item->setIcon(pointCloudReviewedIcon(reviewed, dark));
    item->setData(Qt::UserRole, reviewed);
    item->setToolTip(path + QLatin1Char('\n') + target + QLatin1Char('\n') +
                     boxes + QLatin1Char('\n') +
                     (reviewed ? PointCloudWindow::tr("Reviewed")
                               : PointCloudWindow::tr("Not reviewed")));
}
}  // namespace

namespace {
// Upstream _icon: the themed drawer, else the shipped generic SVG set.
QIcon themedIcon(const QWidget* widget, const QString& name) {
    const bool dark = pointCloudDarkTheme(widget);
    QIcon icon = pointCloudIcon(name, pointCloudThemeColor("text", dark),
                                pointCloudThemeColor("primary", dark));
    return icon.isNull()
                   ? pointCloudSvgIcon(name, pointCloudThemeColor("text", dark))
                   : icon;
}

// Upstream _action: the tooltip repeats the native shortcut text.
QAction* shortcutAction(QWidget* owner,
                        const QString& text,
                        std::function<void()> callback,
                        const QKeySequence& shortcut,
                        bool viewport,
                        const char* icon = nullptr) {
    auto* action = new QAction(text, owner);
    if (icon) action->setIcon(themedIcon(owner, QString::fromLatin1(icon)));
    QObject::connect(action, &QAction::triggered, owner,
                     [callback]() { callback(); });
    action->setShortcut(shortcut);
    action->setShortcutContext(viewport ? Qt::WidgetWithChildrenShortcut
                                        : Qt::WindowShortcut);
    action->setToolTip(text + QStringLiteral(" (") +
                       shortcut.toString(QKeySequence::NativeText) +
                       QStringLiteral(")"));
    owner->addAction(action);
    return action;
}

struct HeaderButton {
    QAction* action = nullptr;
    QToolButton* button = nullptr;
};

// Upstream _tool_button plus the
// _panel_button/_header_action/_visibility_action sizing: one QToolButton bound
// to one action.
HeaderButton toolButton(QWidget* parent,
                        QLayout* layout,
                        const QString& title,
                        std::function<void()> callback,
                        int size,
                        const char* property,
                        int iconSize = 18,
                        const char* icon = nullptr) {
    auto* action = new QAction(title, parent);
    if (icon) action->setIcon(themedIcon(parent, QString::fromLatin1(icon)));
    QObject::connect(action, &QAction::triggered, parent,
                     [callback]() { callback(); });
    auto* button = pointCloudToolButton(action, parent, size, property);
    button->setIconSize(QSize(iconSize, iconSize));
    layout->addWidget(button);
    return {action, button};
}

// Upstream _header_action / _visibility_action: the action only. Its button is
// created by buildListPanel next to the heading, so building one here would
// leave a second, unmanaged button on the page.
QAction* headerAction(QWidget* parent,
                      const QString& title,
                      std::function<void()> callback,
                      const char* icon) {
    auto* action = new QAction(title, parent);
    if (icon) action->setIcon(themedIcon(parent, QString::fromLatin1(icon)));
    QObject::connect(action, &QAction::triggered, parent,
                     [callback]() { callback(); });
    return action;
}

// Upstream _scroll_page: the tab page behind the list panels.
QScrollArea* pageScrollArea(QWidget* parent, QVBoxLayout** layout) {
    auto* scroll = new QScrollArea(parent);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setWidgetResizable(true);
    auto* page = new QWidget(scroll);
    page->setObjectName(QStringLiteral("pointcloudPage"));
    *layout = new QVBoxLayout(page);
    (*layout)->setContentsMargins(12, 12, 12, 12);
    (*layout)->setSpacing(10);
    scroll->setWidget(page);
    return scroll;
}

QAction* cameraButton(QWidget* panel,
                      QGridLayout* layout,
                      const QString& key,
                      const QString& title,
                      int row,
                      int column,
                      PointCloudView* view,
                      std::function<void(const QString&)> move) {
    const bool arrow = key.size() > 1;
    const QKeySequence shortcut(
            (arrow ? QStringLiteral("Shift+") : QStringLiteral("Alt+")) + key);
    auto* action = shortcutAction(
            view, title, [move, key]() { move(key); }, shortcut, true);
    auto* button = new QToolButton(panel);
    button->setObjectName(QStringLiteral("pointcloudCameraButton"));
    button->setDefaultAction(action);
    button->setAccessibleName(title);
    button->setFocusPolicy(Qt::NoFocus);
    button->setFixedSize(32, 24);
    button->setIconSize(QSize(18, 18));
    if (arrow) {
        const QColor ink(0x1d, 0x1d, 0x1f);
        button->setIcon(pointCloudIcon(
                QStringLiteral("camera-") + key.toLower(), ink, ink));
    }
    layout->addWidget(button, row, column);
    return action;
}
}  // namespace

PointCloudWindow::PointCloudWindow(QWidget* parent) : QMainWindow(parent) {
    if (parent) setPalette(parent->palette());
    m_savedClasses = classDefinitions();
    setObjectName(QStringLiteral("pointcloudWorkspace"));
    setWindowTitle(tr("Point Cloud"));
    setMinimumSize(960, 480);
    // createPopupMenu -> None: the toolbar context menu is disabled.
    setContextMenuPolicy(Qt::NoContextMenu);
    // Upstream _autosave_timer: one 350 ms shot after each edit.
    m_autosave.setSingleShot(true);
    m_autosave.setInterval(350);
    connect(&m_autosave, &QTimer::timeout, this, &PointCloudWindow::autosave);
    resize(1280, 800);
    // The pointcloud stylesheet owns the window background: its
    // QMainWindow#pointcloudWorkspace rule polishes QPalette::Window to the
    // theme background before the native Show event.
    setStyleSheet(chatStyle("pointcloud", pointCloudDarkTheme(this)));
    m_splitter = new QSplitter(this);
    m_splitter->setChildrenCollapsible(false);
    setCentralWidget(m_splitter);
    buildFileToolbar();
    m_framesPanel = buildFramesPanel();
    m_splitter->addWidget(m_framesPanel);
    m_splitter->addWidget(buildCenter(m_splitter));
    m_splitter->addWidget(buildTaskPanel());
    setupCuboids(m_workspace);
    m_status = new QLabel(this);
    m_status->setTextFormat(Qt::PlainText);
    statusBar()->addWidget(m_status);
    m_summary = new QLabel(this);
    m_summary->setObjectName(QStringLiteral("pointcloudMuted"));
    m_summary->setTextFormat(Qt::PlainText);
    statusBar()->addPermanentWidget(m_summary);
    statusBar()->setSizeGripEnabled(false);
    m_splitter->setSizes(m_panelWidths);
    m_splitter->setStretchFactor(1, 1);
    connect(m_tabs, &QTabWidget::currentChanged, this,
            &PointCloudWindow::taskChanged);
    m_tabs->setCurrentIndex(0);
    taskChanged();
    refresh();
}

void PointCloudWindow::buildFileToolbar() {
    auto* toolbar = addToolBar(tr("Point cloud files"));
    toolbar->setObjectName(QStringLiteral("pointcloudFileTools"));
    toolbar->setMovable(false);
    toolbar->setIconSize(QSize(18, 18));
    toolbar->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    auto* create = new QAction(tr("Create task"), this);
    create->setIcon(themedIcon(this, "new"));
    connect(create, &QAction::triggered, this, &PointCloudWindow::createTask);
    toolbar->addAction(create);
    m_createTaskAction = create;
    auto* saveAs = new QAction(tr("Save as"), this);
    saveAs->setIcon(themedIcon(this, "save-plus"));
    saveAs->setToolTip(
            tr("Save point labels and associated 3D cuboids to "
               "another location."));
    connect(saveAs, &QAction::triggered, this, &PointCloudWindow::saveAs);
    toolbar->addAction(saveAs);
    m_saveAsAction = saveAs;
    m_uploadAction = toolbar->addAction(tr("Upload"));
    m_uploadAction->setObjectName(QStringLiteral("PointCloudDatasetImport"));
    m_uploadAction->setIcon(themedIcon(this, "pointcloud-upload"));
    m_uploadAction->setToolTip(
            tr("Import 3D objects into the current sequence."));
    connect(m_uploadAction, &QAction::triggered, this,
            [this] { datasetDialog(true); });
    m_exportAction = toolbar->addAction(tr("Export"));
    m_exportAction->setObjectName(QStringLiteral("PointCloudDatasetExport"));
    m_exportAction->setIcon(themedIcon(this, "pointcloud-download"));
    m_exportAction->setToolTip(tr("Export 3D objects from all frames."));
    connect(m_exportAction, &QAction::triggered, this,
            [this] { datasetDialog(false); });
    auto* spacer = new QWidget(this);
    spacer->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    toolbar->addWidget(spacer);
    const auto helpButton = [toolbar, this](const QString& title,
                                            const char* icon,
                                            std::function<void()> callback,
                                            QAction::MenuRole role) {
        auto* action = new QAction(title, this);
        action->setIcon(themedIcon(this, QString::fromLatin1(icon)));
        action->setMenuRole(role);
        connect(action, &QAction::triggered, this,
                [callback]() { callback(); });
        toolbar->addAction(action);
        auto* button =
                qobject_cast<QToolButton*>(toolbar->widgetForAction(action));
        if (!button) return;
        button->setToolButtonStyle(Qt::ToolButtonIconOnly);
        button->setAccessibleName(title);
        button->setObjectName(QStringLiteral("pointcloudHelpButton"));
        button->setFixedSize(26, 26);
        button->setFocusPolicy(Qt::NoFocus);
    };
    helpButton(
            tr("Keyboard shortcuts"), "command", [this] { showShortcuts(); },
            QAction::TextHeuristicRole);
    helpButton(
            tr("Help"), "help-circle", [this] { showHelp(); }, QAction::NoRole);
}

QWidget* PointCloudWindow::buildFramesPanel() {
    auto* panel = new QFrame(m_splitter);
    panel->setObjectName(QStringLiteral("pointcloudPanel"));
    panel->setMinimumWidth(184);
    auto* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto* header = new QFrame(panel);
    header->setObjectName(QStringLiteral("pointcloudPanelHeader"));
    header->setFixedHeight(42);
    auto* headerLayout = new QHBoxLayout(header);
    headerLayout->setContentsMargins(3, 5, 12, 5);
    headerLayout->setSpacing(0);
    toolButton(
            panel, headerLayout, tr("Toggle Frames panel"),
            [this] { togglePanel(0); }, 26, "panelHeader", 18, "panel-left");
    auto* heading = new QLabel(tr("Frames"), header);
    heading->setObjectName(QStringLiteral("pointcloudSectionTitle"));
    heading->setIndent(1);
    headerLayout->addWidget(heading);
    headerLayout->addStretch();
    m_frameProgress = new QLabel(QStringLiteral("0/0"), header);
    m_frameProgress->setObjectName(QStringLiteral("pointcloudMuted"));
    m_frameProgress->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    headerLayout->addWidget(m_frameProgress);
    layout->addWidget(header);
    m_fileList = new QListWidget(panel);
    setupList(m_fileList, tr("Frames"));
    m_fileList->setObjectName(QStringLiteral("FileList"));
    // Upstream _build_files_panel: the frame row padding and the flush
    // indicator keep the result checkbox under the panel toggle button.
    m_fileList->setStyleSheet(QStringLiteral(
            "QListWidget#FileList::item { padding-left: 3px; }"
            "QListWidget#FileList::indicator { margin-right: 0; }"));
    m_fileList->setIconSize(QSize(8, 8));
    m_fileList->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_fileList, &QListWidget::customContextMenuRequested, this,
            [this](const QPoint& position) {
                auto* item = m_fileList->itemAt(position);
                if (!item) return;
                const int row = m_fileList->row(item);
                const bool reviewed = item->data(Qt::UserRole).toBool();
                QMenu menu(this);
                menu.addAction(reviewed ? tr("Mark as not reviewed")
                                        : tr("Mark as reviewed"),
                               this, [this, row] { toggleReviewed(row); });
                menu.exec(m_fileList->viewport()->mapToGlobal(position));
            });
    layout->addWidget(m_fileList, 1);
    connect(m_fileList, &QListWidget::currentRowChanged, this,
            &PointCloudWindow::selectFrame);
    // Upstream _navigate_shortcut: the frame keys act only while the focus is
    // in the workspace, the frame list or the task panel, so they never reach
    // a text field.
    const auto navigate = [this](int delta) {
        QWidget* focus = m_loading ? m_navigationFocus.data()
                                   : QApplication::focusWidget();
        if (!focus) return;
        for (QWidget* owner :
             std::initializer_list<QWidget*>{m_workspace, m_fileList, m_tabs})
            if (owner && (focus == owner || owner->isAncestorOf(focus))) {
                navigateFrame(delta);
                return;
            }
    };
    m_previousFrame = shortcutAction(
            this, tr("Previous frame"), [navigate] { navigate(-1); },
            QKeySequence(QStringLiteral("A")), false);
    m_previousFrame->setShortcuts({QKeySequence(QStringLiteral("A")),
                                   QKeySequence(QStringLiteral("PgUp"))});
    m_nextFrame = shortcutAction(
            this, tr("Next frame"), [navigate] { navigate(1); },
            QKeySequence(QStringLiteral("D")), false);
    m_nextFrame->setShortcuts({QKeySequence(QStringLiteral("D")),
                               QKeySequence(QStringLiteral("PgDown"))});
    return panel;
}

QWidget* PointCloudWindow::buildCenter(QWidget* parent) {
    auto* center = new QWidget(parent);
    auto* layout = new QVBoxLayout(center);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto* viewHeader = new QHBoxLayout;
    viewHeader->setContentsMargins(0, 0, 0, 0);
    viewHeader->setSpacing(0);
    m_leftEntry = new QWidget(center);
    m_leftEntry->setFixedHeight(42);
    auto* leftLayout = new QHBoxLayout(m_leftEntry);
    leftLayout->setContentsMargins(3, 7, 0, 9);
    toolButton(
            m_leftEntry, leftLayout, tr("Toggle Frames panel"),
            [this] { togglePanel(0); }, 26, "panelHeader", 18, "panel-left");
    viewHeader->addWidget(m_leftEntry, 0, Qt::AlignTop);
    m_leftEntry->hide();
    m_view = new PointCloudView(center);
    m_view->setObjectName(QStringLiteral("PointCloudMainView"));
    buildViewToolbar(center);
    viewHeader->addWidget(m_viewToolbar, 1);
    auto* viewsEntry = new QFrame(center);
    viewsEntry->setFixedHeight(42);
    auto* viewsLayout = new QHBoxLayout(viewsEntry);
    viewsLayout->setContentsMargins(0, 5, 0, 5);
    viewsLayout->setSpacing(0);
    HeaderButton camera = toolButton(
            viewsEntry, viewsLayout, tr("Show camera controls"), [this] {}, 26,
            "panelHeader");
    m_cameraControls = camera.action;
    m_cameraControls->setCheckable(true);
    m_cameraControls->setIcon(themedIcon(center, "keyboard"));
    m_cameraControlsButton = camera.button;
    m_cameraControlsButton->setProperty("cameraControls", true);
    connect(m_cameraControls, &QAction::toggled, this,
            &PointCloudWindow::toggleCameraControls);
    HeaderButton images = toolButton(
            viewsEntry, viewsLayout, tr("Show camera images"), [this] {}, 26,
            "panelHeader");
    m_cameraToggle = images.action;
    m_cameraToggle->setObjectName(QStringLiteral("PointCloudCameraToggle"));
    m_cameraToggle->setCheckable(true);
    m_cameraToggle->setEnabled(false);
    m_cameraToggle->setIcon(themedIcon(center, "camera"));
    images.button->setProperty("cameraControls", true);
    connect(m_cameraToggle, &QAction::toggled, this, [this](bool visible) {
        m_cameraPanel->setVisible(visible);
        if (visible) m_cameraPanel->raise();
        m_cameraToggle->setText(visible ? tr("Hide camera images")
                                        : tr("Show camera images"));
        m_cameraToggle->setToolTip(m_cameraToggle->text());
        // set_images_visible refreshes the projection when the panel is shown.
        if (visible) updateCamera();
    });
    m_viewsButton = new QToolButton(viewsEntry);
    m_viewsButton->setObjectName(QStringLiteral("pointcloudIconButton"));
    m_viewsButton->setProperty("panelHeader", true);
    m_viewsButton->setFixedSize(26, 26);
    m_viewsButton->setIconSize(QSize(18, 18));
    m_viewsButton->setFocusPolicy(Qt::NoFocus);
    m_viewsButton->setAutoRaise(true);
    // The detection workspace opens with the orthographic pane shown at zero
    // height; the user drags the splitter to reveal it.
    m_viewsButton->setAccessibleName(tr("Hide three views"));
    m_viewsButton->setToolTip(tr("Hide three views"));
    m_viewsButton->setIcon(themedIcon(center, "panel-up"));
    connect(m_viewsButton, &QToolButton::clicked, this,
            [this] { toggleThreeViews(!m_threeViewsVisible); });
    viewsLayout->addWidget(m_viewsButton);
    viewHeader->addWidget(viewsEntry, 0, Qt::AlignTop);
    m_rightEntry = new QWidget(center);
    m_rightEntry->setFixedHeight(42);
    auto* rightLayout = new QHBoxLayout(m_rightEntry);
    rightLayout->setContentsMargins(0, 5, 6, 5);
    toolButton(
            m_rightEntry, rightLayout, tr("Toggle task panel"),
            [this] { togglePanel(2); }, 26, "panelHeader", 18, "panel-right");
    viewHeader->addWidget(m_rightEntry, 0, Qt::AlignTop);
    m_rightEntry->hide();
    layout->addLayout(viewHeader);
    m_workspace = new QSplitter(Qt::Vertical, center);
    m_workspace->setChildrenCollapsible(false);
    m_workspace->addWidget(m_view);
    layout->addWidget(m_workspace, 1);
    m_cameraPanel = new PointCloudCameraPanel(m_view);
    m_cameraPanel->attachToViewport(m_view);
    m_cameraPanel->hide();
    m_view->onCreationPreviewChanged = [this] {
        m_cameraPanel->setCreationPreview(m_view->creationPreview());
    };
    m_view->onSelectionError = [this](const QString& error) {
        m_status->setText(error);
    };
    m_view->onSelection = [this](const QVector<int>& selected) {
        applySelection(selected);
    };
    m_view->onSelectionStateChanged = [this] { updateSelectionActions(); };
    const auto cameraPanel =
            [this](QWidget* parent,
                   std::initializer_list<std::pair<const char*, QString>>
                           keys) {
                auto* widget = new QWidget(parent);
                widget->setObjectName(
                        QStringLiteral("pointcloudCameraControls"));
                auto* grid = new QGridLayout(widget);
                grid->setContentsMargins(0, 0, 0, 0);
                grid->setSpacing(4);
                int index = 0;
                for (const auto& key : keys) {
                    m_cameraMoveActions.append(cameraButton(
                            widget, grid, QString::fromLatin1(key.first),
                            key.second, index / 3, index % 3, m_view,
                            [this](const QString& command) {
                                moveCamera(command);
                            }));
                    ++index;
                }
                widget->setFixedSize(grid->sizeHint());
                widget->hide();
                return widget;
            };
    m_cameraPanels[0] = cameraPanel(m_view, {{"U", tr("Move camera up")},
                                             {"I", tr("Zoom camera in")},
                                             {"O", tr("Move camera down")},
                                             {"J", tr("Move camera left")},
                                             {"K", tr("Zoom camera out")},
                                             {"L", tr("Move camera right")}});
    m_cameraPanels[1] =
            cameraPanel(m_view, {{"Up", tr("Tilt camera up")},
                                 {"Left", tr("Rotate camera left")},
                                 {"Down", tr("Tilt camera down")},
                                 {"Right", tr("Rotate camera right")}});
    m_view->onResized = [this] { layoutCameraControls(); };
    return center;
}

void PointCloudWindow::buildViewToolbar(QWidget* parent) {
    auto* toolbar = new QFrame(parent);
    toolbar->setObjectName(QStringLiteral("pointcloudViewTools"));
    toolbar->setFixedHeight(42);
    toolbar->setAccessibleName(tr("Point cloud view"));
    auto* layout = new QHBoxLayout(toolbar);
    layout->setContentsMargins(8, 5, 8, 5);
    layout->setSpacing(2);
    const auto add = [toolbar, layout](QAction* action) {
        layout->addWidget(pointCloudToolButton(action, toolbar));
    };
    auto* toolGroup = new QActionGroup(toolbar);
    struct ToolSpec {
        QString title;
        QString name;
        QKeySequence shortcut;
        const char* icon;
        PointCloudView::Tool tool;
    };
    for (const auto& spec :
         {ToolSpec{tr("Browse: left drag to rotate; right drag to pan"),
                   "Browse", QKeySequence(QStringLiteral("V")), "click",
                   PointCloudView::Browse},
          ToolSpec{tr("Brush (Ctrl+wheel adjusts size)"), "Brush",
                   QKeySequence(QStringLiteral("B")), "brush",
                   PointCloudView::Brush},
          ToolSpec{tr("Polygon (Ctrl+left drag pans; wheel zooms)"), "Polygon",
                   QKeySequence(QStringLiteral("P")), "polygon",
                   PointCloudView::Polygon}}) {
        const PointCloudView::Tool tool = spec.tool;
        auto* action = shortcutAction(
                m_view, spec.title, [this, tool] { m_view->setTool(tool); },
                spec.shortcut, true, spec.icon);
        action->setObjectName(QStringLiteral("PointCloudTool") + spec.name);
        action->setCheckable(true);
        toolGroup->addAction(action);
        m_toolActions.append(action);
        add(action);
    }
    m_toolActions.first()->setChecked(true);
    m_finishAction = shortcutAction(
            m_view, tr("Finish polygon selection"),
            [this] { m_view->finishPolygon(); },
            QKeySequence(QStringLiteral("Return")), true);
    m_cancelAction = shortcutAction(
            m_view, tr("Cancel unfinished selection"),
            [this] { cancelCreation(); }, QKeySequence(Qt::Key_Escape), true);
    updateSelectionActions();
    m_undoAction = shortcutAction(
            m_view, tr("Undo"),
            [this] {
                // Upstream _set_loading leaves the file and edit actions
                // disabled, so a triggered undo cannot run during a load.
                if (m_loading) return;
                if (m_document.undo()) {
                    refresh();
                    updateCamera();
                }
            },
            QKeySequence::Undo, true, "undo");
    m_redoAction = shortcutAction(
            m_view, tr("Redo"),
            [this] {
                if (m_loading) return;
                if (m_document.redo()) {
                    refresh();
                    updateCamera();
                }
            },
            QKeySequence::Redo, true, "redo");
    m_fitAction = shortcutAction(
            m_view, tr("Fit all points"), [this] { m_view->fit(); },
            QKeySequence(QStringLiteral("F")), true, "fit");
    m_fitAction->setObjectName(QStringLiteral("PointCloudFit"));
    add(m_fitAction);
    auto* viewGroup = new QActionGroup(toolbar);
    const auto setView = [this](int view) {
        m_view->setView(view);
        for (auto* side : m_orthographic) side->update();
    };
    for (const auto& spec :
         {std::pair<QString, const char*>{tr("Top view"), "top"},
          {tr("Front view"), "front"},
          {tr("Side view"), "side"}}) {
        auto* action = new QAction(spec.first, toolbar);
        action->setIcon(themedIcon(toolbar, QString::fromLatin1(spec.second)));
        action->setCheckable(true);
        viewGroup->addAction(action);
        action->setObjectName(
                QStringLiteral("PointCloudView") +
                QString::fromLatin1(spec.second).left(1).toUpper() +
                QString::fromLatin1(spec.second).mid(1));
        m_viewActions.append(action);
        add(action);
    }
    const int views[] = {0, 1, 2};
    for (int i = 0; i < 3; ++i) {
        const int view = views[i];
        connect(m_viewActions[i], &QAction::triggered, this,
                [setView, view]() { setView(view); });
    }
    m_view->onViewChanged = [this, viewGroup](const QString& view) {
        // Upstream _camera_view_changed: the preset group unchecks on any
        // other camera move.
        static const char* const kNames[] = {"top", "front", "side"};
        viewGroup->setExclusive(false);
        for (int i = 0; i < m_viewActions.size(); ++i)
            m_viewActions[i]->setChecked(view ==
                                         QString::fromLatin1(kNames[i]));
        viewGroup->setExclusive(true);
    };
    auto* reset = new QAction(tr("Reset view"), toolbar);
    reset->setIcon(themedIcon(toolbar, "refresh"));
    connect(reset, &QAction::triggered, this, [this] { m_view->resetView(); });
    add(reset);
    add(m_undoAction);
    add(m_redoAction);
    auto* operationGroup = new QActionGroup(toolbar);
    struct OperationSpec {
        QString title;
        const char* name;
        const char* icon;
    };
    for (const auto& spec :
         {OperationSpec{tr("Assign semantic"), "Assign", "semantic"},
          OperationSpec{tr("Create instance"), "Create", "instance-new"},
          OperationSpec{tr("Add to current instance"), "Add", "instance-add"},
          OperationSpec{tr("Remove from current instance"), "Remove",
                        "instance-remove"},
          OperationSpec{tr("Split current instance"), "Split",
                        "instance-split"}}) {
        auto* action = new QAction(spec.title, toolbar);
        action->setIcon(themedIcon(toolbar, QString::fromLatin1(spec.icon)));
        action->setCheckable(true);
        action->setObjectName(QStringLiteral("PointCloudOperation") +
                              QString::fromLatin1(spec.name));
        operationGroup->addAction(action);
        m_operationActions.append(action);
        add(action);
    }
    m_operationActions.first()->setChecked(true);
    m_through = new QAction(
            tr("Through selection: select all depths; off selects the surface"),
            toolbar);
    m_through->setIcon(themedIcon(toolbar, "through"));
    m_through->setObjectName(QStringLiteral("PointCloudThrough"));
    m_through->setCheckable(true);
    connect(m_through, &QAction::toggled, m_view, &PointCloudView::setThrough);
    add(m_through);
    auto* separator = new QFrame(toolbar);
    separator->setObjectName(QStringLiteral("pointcloudToolSeparator"));
    separator->setFixedSize(1, 22);
    layout->addSpacing(6);
    layout->addWidget(separator);
    layout->addSpacing(6);
    m_colorMode = new QComboBox(toolbar);
    m_colorMode->setObjectName(QStringLiteral("PointCloudColorMode"));
    m_colorMode->setAccessibleName(tr("Color"));
    m_colorMode->addItem(tr("Semantic"));
    m_colorMode->addItem(tr("Intensity"));
    m_colorMode->addItem(tr("Original"));
    m_colorMode->addItem(tr("Instance"));
    m_colorMode->hide();
    auto* renderGroup = new QActionGroup(toolbar);
    const char* const renderIcons[] = {"render-semantic", "render-intensity",
                                       "render-rgb", "render-instance"};
    for (int index = 0; index < m_colorMode->count(); ++index) {
        auto* action = new QAction(
                tr("Rendering mode") + ": " + m_colorMode->itemText(index),
                toolbar);
        action->setIcon(
                themedIcon(toolbar, QString::fromLatin1(renderIcons[index])));
        action->setCheckable(true);
        renderGroup->addAction(action);
        m_renderActions.append(action);
        connect(action, &QAction::triggered, this,
                [this, index] { m_colorMode->setCurrentIndex(index); });
        add(action);
    }
    m_renderActions.first()->setChecked(true);
    connect(m_colorMode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &PointCloudWindow::setColorMode);
    layout->addSpacing(6);
    m_pointSizePopup = new PointCloudPointSizePopup(parent->window());
    connect(m_pointSizePopup, &PointCloudPointSizePopup::valueChanged, this,
            &PointCloudWindow::setPointCloudPointSize);
    m_pointSizePopup->setValue(
            qBound(1,
                   QSettings(QStringLiteral("anylabeling"),
                             QStringLiteral("pointcloud"))
                           .value(QStringLiteral("point_size"), 2)
                           .toInt(),
                   10));
    setPointCloudPointSize(m_pointSizePopup->value());
    auto* pointSize = new QAction(tr("Point size (px)"), toolbar);
    pointSize->setIcon(themedIcon(toolbar, "point-size"));
    auto* pointSizeButton = pointCloudToolButton(pointSize, toolbar);
    layout->addWidget(pointSizeButton);
    connect(pointSize, &QAction::triggered, this, [this, pointSizeButton] {
        m_pointSizePopup->showBelow(pointSizeButton);
    });
    layout->addStretch();
    layout->setSizeConstraint(QLayout::SetMinimumSize);
    m_viewToolbar = new PointCloudToolScrollArea(toolbar, parent);
    m_toolLayout = layout;
}

QWidget* PointCloudWindow::buildTaskPanel() {
    m_tabs = new QTabWidget(m_splitter);
    m_tabs->setObjectName(QStringLiteral("pointcloudTabs"));
    m_tabs->tabBar()->setFixedHeight(41);
    m_tabs->setMinimumWidth(280);
    auto* corner = new QWidget(m_tabs);
    corner->setFixedHeight(42);
    auto* cornerLayout = new QHBoxLayout(corner);
    cornerLayout->setContentsMargins(4, 8, 6, 8);
    toolButton(
            corner, cornerLayout, tr("Toggle task panel"),
            [this] { togglePanel(2); }, 26, "panelHeader", 18, "panel-right");
    m_tabs->setCornerWidget(corner);
    // Segmentation page: classes, then instances.
    QVBoxLayout* segmentationLayout = nullptr;
    auto* segmentation = pageScrollArea(m_tabs, &segmentationLayout);
    QWidget* segmentationPage = segmentation->widget();
    m_classVisibility = headerAction(
            segmentationPage, tr("Toggle all classes"),
            [this] { toggleListVisibility(m_classList); }, "eye");
    m_classVisibility->setCheckable(true);
    m_classVisibility->setChecked(true);
    // Upstream _build_class_list: the segmentation header carries the same
    // lock-all action as the detection labels header, next to the eye.
    m_lockClasses = headerAction(
            segmentationPage, tr("Lock all classes"),
            [this] {
                if (m_tabs->currentIndex() == 0)
                    lockAllCuboids();
                else
                    toggleAllClassLocks();
            },
            "unlock");
    m_classHost =
            buildListPanel(segmentationPage, tr("Classes"), &m_classHeading,
                           {m_lockClasses, m_classVisibility});
    m_classList =
            new PointCloudListWidget(false, false, QString(), segmentationPage);
    setupList(m_classList, tr("Classes: ID / name / full-frame points"));
    m_classList->setProperty("integratedPanel", true);
    m_classList->setMinimumHeight(130);
    connect(m_classList, &QListWidget::itemChanged, this,
            [this](QListWidgetItem* item) {
                if (m_tabs->currentIndex() == 0) {
                    // Upstream _label_visibility_changed: a label toggles the
                    // visibility of every object of its class.
                    const int classId = item->data(Qt::UserRole).toInt();
                    const QSignalBlocker blocker(m_cuboidList);
                    for (int row = 0; row < m_cuboidList->count(); ++row) {
                        auto* member = m_cuboidList->item(row);
                        if (member->data(Qt::UserRole + 1).toInt() == classId)
                            member->setCheckState(item->checkState());
                    }
                }
                updateVisibility();
            });
    // Upstream _lock_label: the label row locks every object of its class.
    connect(m_classList, &PointCloudListWidget::lockRequested, this,
            [this](QListWidgetItem* item) {
                const int classId = item->data(Qt::UserRole).toInt();
                if (m_tabs->currentIndex() != 0) {
                    toggleSegLock(quint16(classId), 0);
                    return;
                }
                QVector<int> ids;
                for (const auto& box : m_document.frame().cuboids)
                    if (box.classId == classId) ids.append(box.id);
                setCuboidsLocked(ids);
            });
    // Upstream _label_selected: choosing a label leaves creation and the
    // object selection.
    connect(m_classList, &QListWidget::currentItemChanged, this,
            [this](QListWidgetItem*, QListWidgetItem*) {
                if (m_tabs->currentIndex() != 0) {
                    // Upstream _target_changed: a class change also
                    // re-evaluates the segmentation operation enablement.
                    updateInstanceActions();
                    return;
                }
                cancelCreation();
                m_selectedCuboid = 0;
                refreshCuboids();
            });
    m_classHost->addWidget(m_classList, 1);
    bindListHeader(m_classList, m_classHost);
    m_locateAction = headerAction(
            segmentationPage, tr("Locate instance"),
            [this] { focusInstance(); }, "scan-search");
    m_mergeAction = headerAction(
            segmentationPage, tr("Merge into current instance"),
            [this] { mergeInstances(); }, "squares-unite");
    m_instanceVisibility = headerAction(
            segmentationPage, tr("Toggle all instances"),
            [this] { toggleListVisibility(m_instanceList); }, "eye");
    m_instanceVisibility->setCheckable(true);
    m_instanceVisibility->setChecked(true);
    QVBoxLayout* instanceHost = buildListPanel(
            segmentationPage, tr("Instances"), &m_instanceHeading,
            {m_locateAction, m_mergeAction, m_instanceVisibility});
    m_instanceList = new PointCloudListWidget(true, true, tr("Delete instance"),
                                              segmentationPage);
    setupList(m_instanceList, tr("Instances: class / ID / full-frame points"));
    m_instanceList->setObjectName(QStringLiteral("pointcloudInstanceList"));
    m_instanceList->setProperty("integratedPanel", true);
    m_instanceList->setMinimumHeight(120);
    instanceHost->addWidget(m_instanceList, 1);
    bindListHeader(m_instanceList, instanceHost);
    connect(m_instanceList, &QListWidget::itemChanged, this,
            [this](QListWidgetItem*) {
                m_instanceVisibility->setChecked(true);
                updateVisibility();
                syncListActions();
            });
    connect(m_instanceList, &PointCloudListWidget::lockRequested, this,
            [this](QListWidgetItem* item) {
                toggleSegLock(quint16(item->data(Qt::UserRole + 1).toInt()),
                              quint16(item->data(Qt::UserRole).toInt()));
            });
    connect(m_instanceList, &PointCloudListWidget::removeRequested, this,
            [this](QListWidgetItem* item) {
                deleteInstance(quint16(item->data(Qt::UserRole + 1).toInt()),
                               quint16(item->data(Qt::UserRole).toInt()));
            });
    // Upstream _target_changed: the instance selection drives the operation,
    // locate and merge enablement.
    connect(m_instanceList, &QListWidget::itemSelectionChanged, this,
            [this] { updateInstanceActions(); });
    m_tabs->addTab(segmentation, QStringLiteral("Seg"));
    m_tabs->setTabToolTip(0, tr("Segmentation"));
    // Detection page: labels (the shared class list), then objects.
    QVBoxLayout* detectionLayout = nullptr;
    auto* detection = pageScrollArea(m_tabs, &detectionLayout);
    QWidget* detectionPage = detection->widget();
    m_labelHost = buildListPanel(detectionPage, tr("Labels"), &m_labelHeading,
                                 {m_lockClasses, m_classVisibility});
    m_lockObjects = headerAction(
            detectionPage, tr("Lock all objects"), [this] { lockAllCuboids(); },
            "unlock");
    m_objectVisibility = headerAction(
            detectionPage, tr("Toggle all objects"),
            [this] { toggleListVisibility(m_cuboidList); }, "eye");
    m_objectVisibility->setCheckable(true);
    m_objectVisibility->setChecked(true);
    QVBoxLayout* objectsHost =
            buildListPanel(detectionPage, tr("Objects"), &m_objectsHeading,
                           {m_lockObjects, m_objectVisibility});
    m_cuboidList = new PointCloudListWidget(true, false, tr("Delete object"),
                                            detectionPage);
    setupList(m_cuboidList, tr("Objects"));
    m_cuboidList->setObjectName(QStringLiteral("PointCloudCuboids"));
    m_cuboidList->setProperty("integratedPanel", true);
    m_cuboidList->setMinimumHeight(130);
    m_cuboidList->setContextMenuPolicy(Qt::ActionsContextMenu);
    objectsHost->addWidget(m_cuboidList, 1);
    bindListHeader(m_cuboidList, objectsHost);
    connect(m_cuboidList, &QListWidget::itemChanged, this,
            [this](QListWidgetItem*) { updateVisibility(); });
    connect(m_cuboidList, &PointCloudListWidget::lockRequested, this,
            [this](QListWidgetItem* item) {
                setCuboidsLocked({item->data(Qt::UserRole).toInt()});
            });
    connect(m_cuboidList, &PointCloudListWidget::removeRequested, this,
            [this](QListWidgetItem* item) {
                deleteCuboid(item->data(Qt::UserRole).toInt());
            });
    m_tabs->insertTab(0, detection, QStringLiteral("Det"));
    m_tabs->setTabToolTip(0, tr("Detection"));
    return m_tabs;
}

QVBoxLayout* PointCloudWindow::buildListPanel(
        QWidget* page,
        const QString& headingName,
        QLabel** heading,
        std::initializer_list<QAction*> headerActions) {
    auto* panel = new QFrame(page);
    panel->setObjectName(QStringLiteral("pointcloudListPanel"));
    auto* body = new QVBoxLayout(panel);
    body->setContentsMargins(0, 0, 0, 0);
    body->setSpacing(0);
    auto* header = new QHBoxLayout;
    header->setContentsMargins(4, 2, 4, 2);
    header->setSpacing(0);
    *heading = new QLabel(headingName, panel);
    (*heading)->setObjectName(QStringLiteral("pointcloudSectionTitle"));
    header->addWidget(*heading, 1);
    for (QAction* action : headerActions) {
        auto* button = pointCloudToolButton(action, panel, 24, "panelHeader");
        button->setIconSize(QSize(16, 16));
        header->addWidget(button);
    }
    body->addLayout(header);
    // Upstream _build_class_list: layout.addWidget(panel, 1). Without this the
    // panel is an unmanaged child at (0,0), narrower than its rows, so the row
    // controls overflow the viewport and miss the header columns.
    if (auto* pageLayout = qobject_cast<QVBoxLayout*>(page->layout()))
        pageLayout->addWidget(panel, 1);
    return body;
}

void PointCloudWindow::createTask() {
    if (m_loading) return;
    if (!confirmSaved()) return;
    PointCloudTaskDialog dialog(this);
    if (dialog.exec() != QDialog::Accepted) return;
    const PointCloudTaskResult& task = dialog.result();
    // Upstream applies the task configuration only after the frame has loaded
    // (_load_finished), so a rejected setup or a failed load keeps the whole
    // previous task. The loading itself needs the new output directory, hence
    // the scoped rollback around it.
    QScopedValueRollback<QString> output(m_outputDirectory,
                                         task.outputDirectory);
    QScopedValueRollback<QMap<QString, QString>> overrides(m_labelOverrides);
    if (!task.files.isEmpty() && !loadFrame(task.files, 0)) return;
    output.commit();
    overrides.commit();
    m_taskLocked = false;
    for (int index = 0; index < 2; ++index) {
        m_tabs->setTabEnabled(index, true);
        m_tabs->setTabToolTip(index, QString());
    }
    switchTaskClasses(task.detection);
    m_classNames.clear();
    m_classColors.clear();
    for (const auto& definition : task.classes) {
        m_classNames.insert(quint16(definition.id), definition.name);
        m_classColors.insert(quint16(definition.id), definition.color);
    }
    if (task.detection) {
        m_otherClassNames = {{0, QStringLiteral("Unlabeled")}};
        m_otherClassColors = {{0, QColor(QStringLiteral("#808080"))}};
    }
    m_classConfigPath.clear();
    m_hiddenSemantics.clear();
    m_otherHiddenSemantics.clear();
    m_focusedInstances.clear();
    m_instanceVisibility->setChecked(true);
    // The directory is remembered for the dataset of the loaded frame.
    QSettings settings(QStringLiteral("anylabeling"),
                       QStringLiteral("pointcloud"));
    const QString key = outputDirectoryKey(m_document.frame().path);
    if (m_outputDirectory.isEmpty())
        settings.remove(key);
    else
        settings.setValue(key, m_outputDirectory);
    m_cameraPanel->setSources(task.cameras);
    m_cameraToggle->setEnabled(!task.cameras.isEmpty());
    m_cameraToggle->setChecked(!task.cameras.isEmpty());
    setDetectionTask(task.detection);
    // Upstream _load_finished: the tab switch restored the stored per-task
    // color mode, and the task's own mode is then pinned explicitly.
    m_taskColorModes[task.detection ? 0 : 1] = task.detection ? 2 : 0;
    {
        const QSignalBlocker blocker(m_colorMode);
        m_colorMode->setCurrentIndex(task.detection ? 2 : 0);
    }
    setColorMode(m_colorMode->currentIndex());
    // The load's refresh ran with the previous task's class tables.
    refresh();
    updateCamera();
}

void PointCloudWindow::showShortcuts() {
    const auto binding = [](QAction* action) {
        QStringList keys;
        for (const auto& shortcut : action->shortcuts())
            keys.append(shortcut.toString(QKeySequence::NativeText));
        return keys;
    };
    QVector<PointCloudShortcutGroup> groups;
    groups.append({tr("3D Detection"),
                   {{tr("Draw cuboid"), {"N"}},
                    {tr("Focus cuboid"), {"G"}},
                    {tr("Delete cuboid"), {"Delete"}},
                    {tr("Duplicate cuboid"), {"Ctrl+D"}},
                    {tr("Copy / Paste cuboid"), {"Ctrl+C", "Ctrl+V"}},
                    {tr("Pan 3D view"), {tr("Right drag")}},
                    {tr("Rotate 3D view"), {tr("Left drag")}},
                    {tr("Edit cuboid in side views"),
                     {tr("Left or right drag on the box or handles")}},
                    {tr("Move cuboid"), {tr("Arrow keys")}}}});
    PointCloudShortcutGroup camera{tr("3D camera"), {}};
    for (QAction* action : m_cameraMoveActions)
        if (action) camera.shortcuts.append({action->text(), binding(action)});
    groups.append(camera);
    PointCloudShortcutGroup tools{tr("Tools"), {}};
    for (QAction* action : m_toolActions)
        tools.shortcuts.append({action->text(), binding(action)});
    groups.append(tools);
    groups.append({tr("Editing"),
                   {{m_undoAction->text(), binding(m_undoAction)},
                    {m_redoAction->text(), binding(m_redoAction)},
                    {m_finishAction->text(), binding(m_finishAction)},
                    {m_cancelAction->text(), binding(m_cancelAction)}}});
    groups.append({tr("Navigation"),
                   {{m_previousFrame->text(), binding(m_previousFrame)},
                    {m_nextFrame->text(), binding(m_nextFrame)},
                    {m_fitAction->text(), binding(m_fitAction)}}});
    groups.append({tr("Mouse controls"),
                   {{tr("Pan (Browse)"), {tr("Right drag"), tr("Middle drag")}},
                    {tr("Rotate"), {tr("Left drag")}},
                    {tr("Zoom"), {tr("Wheel")}},
                    {tr("Adjust brush size"), {tr("Ctrl+Wheel")}},
                    {tr("Pan (Polygon)"), {tr("Ctrl+Left drag")}},
                    {tr("Finish polygon selection"), {tr("Double-click")}}}});
    pointCloudShowShortcuts(groups, this);
}

void PointCloudWindow::showHelp() {
    QDesktopServices::openUrl(
            QUrl(QStringLiteral("https://xanylabeling.com/docs/x-anylabeling/"
                                "point_cloud")));
}

void PointCloudWindow::togglePanel(int index) {
    QList<int> sizes = m_splitter->sizes();
    QWidget* panel = m_splitter->widget(index);
    const bool show = panel->isHidden();
    if (show) {
        sizes[index] = m_panelWidths[index];
        sizes[1] = std::max(1, sizes[1] - sizes[index]);
    } else {
        m_panelWidths[index] = sizes[index];
        sizes[1] += sizes[index];
        sizes[index] = 0;
    }
    panel->setVisible(show);
    m_splitter->setSizes(sizes);
    (index == 0 ? m_leftEntry : m_rightEntry)->setVisible(!show);
}

void PointCloudWindow::toggleCameraControls(bool visible) {
    for (QWidget* panel : m_cameraPanels) panel->setVisible(visible);
    if (visible) layoutCameraControls();
    const QString title =
            visible ? tr("Hide camera controls") : tr("Show camera controls");
    m_cameraControls->setText(title);
    m_cameraControls->setToolTip(title);
    m_cameraControlsButton->setAccessibleName(title);
}

void PointCloudWindow::toggleThreeViews(bool visible) {
    if (m_expandedCuboidView) toggleExpandedCuboidView(m_expandedCuboidView);
    if (visible) {
        // A first show keeps the splitter's stretch-factor distribution.
        m_cuboidViews->show();
        if (!m_threeViewSizes.isEmpty())
            m_workspace->setSizes(m_threeViewSizes);
    } else {
        m_threeViewSizes = m_workspace->sizes();
        m_cuboidViews->hide();
    }
    m_threeViewsVisible = visible;
    m_viewsButton->setAccessibleName(visible ? tr("Hide three views")
                                             : tr("Show three views"));
    m_viewsButton->setToolTip(visible ? tr("Hide three views")
                                      : tr("Show three views"));
    m_viewsButton->setIcon(
            themedIcon(m_viewsButton, visible ? "panel-up" : "panel-down"));
    if (visible)
        for (auto* view : m_orthographic) view->update();
}

void PointCloudWindow::moveCamera(const QString& command) {
    m_view->moveCamera(command);
}

void PointCloudWindow::layoutCameraControls() {
    for (int group = 0; group < 2; ++group) {
        QWidget* panel = m_cameraPanels[group];
        if (!panel) continue;
        const QSize size = panel->size();
        panel->move(group == 0 ? 12 : m_view->width() - size.width() - 12,
                    m_view->height() - size.height() - 12);
        panel->raise();
    }
}

void PointCloudWindow::setColorMode(int index) {
    const auto mode = PointCloudColorMode(qBound(0, index, 3));
    m_view->setColorMode(mode);
    for (auto* view : m_orthographic) view->update();
    syncRenderActions();
    updateCamera();
}

void PointCloudWindow::navigateFrame(int delta) {
    const int current =
            m_loading ? (m_queuedFrame >= 0 ? m_queuedFrame : m_loadingFrame)
                      : m_files.indexOf(m_document.frame().path);
    const int index = current + delta;
    if (current >= 0 && index >= 0 && index < m_files.size())
        selectFrame(index);
}

void PointCloudWindow::updateFrameItems() {
    if (!m_fileList) return;
    const int current = m_files.indexOf(m_document.frame().path);
    m_frameProgress->setText(
            QStringLiteral("%1/%2").arg(current + 1).arg(m_files.size()));
    const QSignalBlocker blocker(m_fileList);
    while (m_fileList->count() > m_files.size())
        delete m_fileList->takeItem(m_fileList->count() - 1);
    while (m_fileList->count() < m_files.size())
        new QListWidgetItem(m_fileList);
    for (int row = 0; row < m_files.size(); ++row) {
        const QString& path = m_files[row];
        updateFileItem(m_fileList, row, path,
                       row == current ? m_document.frame().labelPath
                                      : frameLabelPath(path),
                       row == current, m_document.dirty());
    }
    if (current >= 0) m_fileList->setCurrentRow(current);
}

void PointCloudWindow::taskChanged() {
    const int index = m_tabs->currentIndex();
    const bool detection = index == 0;
    if (m_taskLocked && index != m_lockedTab) {
        const QSignalBlocker blocker(m_tabs);
        m_tabs->setCurrentIndex(m_lockedTab);
        return;
    }
    m_taskColorModes[m_detectionClassesActive ? 0 : 1] =
            m_colorMode->currentIndex();
    if (detection) {
        for (QAction* action : m_toolActions)
            if (action->isChecked()) m_segmentationTool = action;
    }
    switchTaskClasses(detection);
    m_view->detection = detection;
    // The class list follows the active tab (upstream keeps one class list).
    (detection ? m_labelHost : m_classHost)->insertWidget(1, m_classList, 1);
    bindListHeader(m_classList, detection ? m_labelHost : m_classHost);
    m_view->setCreating(false);
    for (auto* view : m_orthographic) view->setCreating(false);
    if (m_drawAction) m_drawAction->setChecked(false);
    if (detection) {
        m_toolActions.first()->setChecked(true);
        m_view->setTool(PointCloudView::Browse);
    } else if (m_segmentationTool) {
        m_segmentationTool->setChecked(true);
        m_view->setTool(PointCloudView::Tool(
                m_toolActions.indexOf(m_segmentationTool)));
    }
    for (int i = 1; i < m_toolActions.size(); ++i) {
        m_toolActions[i]->setEnabled(!detection);
        m_toolActions[i]->setVisible(!detection);
    }
    for (QAction* action : m_operationActions) action->setVisible(!detection);
    m_through->setVisible(!detection);
    m_through->setEnabled(!detection);
    if (m_expandedCuboidView && !detection)
        toggleExpandedCuboidView(m_expandedCuboidView);
    if (m_drawAction) m_drawAction->setVisible(detection);
    if (m_viewsButton) m_viewsButton->setVisible(detection);
    // Upstream activate(): the three-view height survives task switches.
    if (m_cuboidViews) {
        if (!detection && m_threeViewsVisible && !m_cuboidViews->isHidden())
            m_threeViewSizes = m_workspace->sizes();
        m_cuboidViews->setVisible(detection && m_threeViewsVisible);
        if (detection)
            m_workspace->setSizes(m_threeViewSizes.isEmpty()
                                          ? QList<int>{m_view->height(), 0}
                                          : m_threeViewSizes);
    }
    {
        const QSignalBlocker blocker(m_colorMode);
        m_colorMode->setCurrentIndex(m_taskColorModes[index]);
    }
    setColorMode(m_colorMode->currentIndex());
    refresh();
}

void PointCloudWindow::syncRenderActions() {
    // Upstream _sync_render_actions: Intensity needs intensity data and the
    // detection tab keeps only the point-color modes.
    const int current = m_colorMode->currentIndex();
    const bool detection = m_tabs->currentIndex() == 0;
    for (int i = 0; i < m_renderActions.size(); ++i) {
        const bool allowed = (i != 1 || m_document.frame().hasIntensity) &&
                             (!detection || (i != 0 && i != 3));
        m_renderActions[i]->setEnabled(allowed);
        m_renderActions[i]->setVisible(allowed);
        m_renderActions[i]->setChecked(i == current);
    }
}

void PointCloudWindow::syncListActions() {
    const auto anyVisible = [this](QListWidget* list) {
        for (int row = 0; row < list->count(); ++row)
            if (list->item(row)->checkState() == Qt::Checked) return true;
        return false;
    };
    if (m_detectionClassesActive) {
        const bool objects = m_cuboidList->count() > 0;
        const bool visible = anyVisible(m_cuboidList);
        m_objectVisibility->setChecked(visible);
        m_objectVisibility->setEnabled(objects);
        m_objectVisibility->setIcon(
                themedIcon(this, visible ? "eye" : "eye-off"));
        const bool labels = m_classList->count() > 0;
        const bool labelsVisible = anyVisible(m_classList);
        m_classVisibility->setChecked(labelsVisible);
        m_classVisibility->setEnabled(labels);
        m_classVisibility->setIcon(
                themedIcon(this, labelsVisible ? "eye" : "eye-off"));
    } else {
        const bool classes = m_classList->count() > 0;
        const bool classesVisible = anyVisible(m_classList);
        m_classVisibility->setChecked(classesVisible);
        m_classVisibility->setEnabled(classes);
        m_classVisibility->setIcon(
                themedIcon(this, classesVisible ? "eye" : "eye-off"));
    }
    const bool instances = m_instanceList->count() > 0;
    const bool instancesVisible = m_instanceVisibility->isChecked();
    m_instanceVisibility->setEnabled(instances);
    m_instanceVisibility->setIcon(
            themedIcon(this, instancesVisible ? "eye" : "eye-off"));
}

void PointCloudWindow::toggleListVisibility(QListWidget* list) {
    QAction* action = nullptr;
    if (list == m_cuboidList)
        action = m_objectVisibility;
    else if (m_detectionClassesActive || list != m_instanceList)
        action = m_classVisibility;
    else
        action = m_instanceVisibility;
    const auto state = action->isChecked() ? Qt::Checked : Qt::Unchecked;
    const auto apply = [state](QListWidget* widget) {
        const QSignalBlocker blocker(widget);
        for (int row = 0; row < widget->count(); ++row)
            widget->item(row)->setCheckState(state);
    };
    apply(list);
    // Upstream _label_visibility_changed: a label toggles its objects.
    if (m_detectionClassesActive) {
        apply(m_classList);
        apply(m_cuboidList);
    }
    updateVisibility();
    syncListActions();
}

void PointCloudWindow::startCreation(bool checked) {
    if (!checked || m_tabs->currentIndex() != 0 ||
        m_document.frame().path.isEmpty() || m_classNames.isEmpty()) {
        if (m_drawAction) m_drawAction->setChecked(false);
        cancelCreation();
        return;
    }
    if (m_expandedCuboidView) toggleExpandedCuboidView(m_expandedCuboidView);
    m_toolActions.first()->setChecked(true);
    m_view->setTool(PointCloudView::Browse);
    if (!m_threeViewsVisible) toggleThreeViews(true);
    m_selectedCuboid = 0;
    refreshCuboids();
    m_view->setCreating(true);
    for (auto* view : m_orthographic) view->setCreating(true);
    m_view->setFocus();
    m_view->initializeCreationPreview();
    statusBar()->showMessage(
            tr("Move the preview in 3D and double-click to create; or draw a "
               "rectangle in Top, Front or Side. Esc cancels."),
            12000);
}

void PointCloudWindow::cancelCreation() {
    m_view->cancelPolygon();
    m_view->setCreating(false);
    for (auto* view : m_orthographic) view->setCreating(false);
    if (m_drawAction) m_drawAction->setChecked(false);
}

void PointCloudWindow::lockAllCuboids() {
    QVector<int> ids;
    for (const auto& box : m_document.frame().cuboids) ids.append(box.id);
    setCuboidsLocked(ids);
}

void PointCloudWindow::setCuboidsLocked(const QVector<int>& ids) {
    auto changed = m_document.frame().cuboids;
    bool allLocked = true;
    int members = 0;
    for (const auto& box : changed)
        if (ids.contains(box.id)) {
            ++members;
            allLocked &= box.locked;
        }
    if (!members) return;
    cancelCreation();
    for (auto& box : changed)
        if (ids.contains(box.id)) box.locked = !allLocked;
    QString error;
    if (!m_document.replaceCuboids(changed, &error) && !error.isEmpty())
        QMessageBox::warning(this, windowTitle(), error);
    refresh();
}

void PointCloudWindow::deleteCuboid(int id) {
    const auto& cuboids = m_document.frame().cuboids;
    const auto box = std::find_if(
            cuboids.cbegin(), cuboids.cend(),
            [id](const PointCloudCuboid& member) { return member.id == id; });
    // Upstream ignores the request for a locked object.
    if (box == cuboids.cend() || box->locked) return;
    cancelCreation();
    m_document.deleteCuboid(id, nullptr);
    m_view->hiddenCuboids.remove(id);
    if (m_selectedCuboid == id) m_selectedCuboid = 0;
    refresh();
}

void PointCloudWindow::toggleSegLock(quint16 semantic, quint16 instance) {
    const quint32 label = (quint32(instance) << 16) | semantic;
    if (instance && m_document.lockedClasses().contains(semantic)) {
        statusBar()->showMessage(
                tr("Unlock the class before unlocking its instances."), 12000);
        return;
    }
    m_view->cancelPolygon();
    if (instance) {
        auto& locked = m_document.lockedInstances();
        if (!locked.remove(label)) locked.insert(label);
    } else {
        auto& locked = m_document.lockedClasses();
        if (!locked.remove(semantic)) locked.insert(semantic);
    }
    refresh();
}

void PointCloudWindow::toggleAllClassLocks() {
    QSet<quint16> ids;
    for (int row = 0; row < m_classList->count(); ++row)
        ids.insert(quint16(m_classList->item(row)->data(Qt::UserRole).toInt()));
    auto& locked = m_document.lockedClasses();
    if (ids.isEmpty()) return;
    m_view->cancelPolygon();
    // Upstream: unlock every class when all are locked, else lock the rest.
    if (locked.contains(ids))
        locked.subtract(ids);
    else
        locked.unite(ids);
    refresh();
}

void PointCloudWindow::deleteInstance(quint16 semantic, quint16 instance) {
    const quint32 label = (quint32(instance) << 16) | semantic;
    if (m_document.instanceLocked(label)) {
        statusBar()->showMessage(
                tr("Unlock the class or instance before deleting it."), 12000);
        return;
    }
    const auto& labels = m_document.frame().labels;
    QVector<int> indices;
    for (int index = 0; index < labels.size(); ++index)
        if (labels[index] == label) indices.append(index);
    if (indices.isEmpty()) return;
    // O(k log m): a binary search over the sorted visible indices.
    const auto& visible = m_view->visibleIndices();
    const QVector<int> sorted = visible;
    int hidden = 0;
    for (int index : indices)
        hidden += !std::binary_search(sorted.cbegin(), sorted.cend(), index);
    if (QMessageBox::question(
                this, windowTitle(),
                tr("Delete instance %1 of class %2 from all %3 points, "
                   "including %4 hidden points? Semantic labels are "
                   "retained.")
                        .arg(instance)
                        .arg(semantic)
                        .arg(indices.size())
                        .arg(hidden),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    m_view->cancelPolygon();
    QString error;
    if (!m_document.deleteInstance(semantic, instance, &error) &&
        !error.isEmpty())
        QMessageBox::warning(this, windowTitle(), error);
    refresh();
}

void PointCloudWindow::focusInstance() {
    const auto key = currentInstanceKey();
    const quint16 semantic = key.first;
    const quint16 instance = key.second;
    if (!instance) return;
    if (m_hiddenInstances.contains((quint32(instance) << 16) | semantic) ||
        m_hiddenSemantics.contains(semantic)) {
        if (QMessageBox::question(
                    this, windowTitle(),
                    tr("Adjust display filters to reveal the entire current "
                       "instance?"),
                    QMessageBox::Yes | QMessageBox::No,
                    QMessageBox::Yes) != QMessageBox::Yes)
            return;
        restoreAll();
    }
    QVector3D low;
    QVector3D high;
    bool first = true;
    const auto& points = m_document.frame().points;
    for (int index = 0; index < points.size(); ++index) {
        const quint32 label = m_document.frame().labels.value(index);
        if ((label & 0xffffu) != semantic || (label >> 16) != instance)
            continue;
        const QVector3D point = points[index].toVector3D();
        if (first) {
            low = high = point;
            first = false;
            continue;
        }
        low.setX(std::min(low.x(), point.x()));
        low.setY(std::min(low.y(), point.y()));
        low.setZ(std::min(low.z(), point.z()));
        high.setX(std::max(high.x(), point.x()));
        high.setY(std::max(high.y(), point.y()));
        high.setZ(std::max(high.z(), point.z()));
    }
    if (first) return;
    PointCloudCuboid box;
    box.rotation = {{0, 0, 0}};
    for (int axis = 0; axis < 3; ++axis) {
        box.center[axis] = double(low[axis] + high[axis]) * 0.5;
        box.size[axis] = std::max(0.01, double(high[axis] - low[axis]));
    }
    m_view->focusCuboid(box);
}

void PointCloudWindow::mergeInstances() {
    QList<QListWidgetItem*> items = m_instanceList->selectedItems();
    auto* current = m_instanceList->currentItem();
    if (!current || items.size() < 2 || !items.contains(current)) {
        QMessageBox::warning(
                this, windowTitle(),
                tr("Select at least two instances. The current row is the "
                   "retained target."));
        return;
    }
    const quint16 targetSemantic =
            quint16(current->data(Qt::UserRole + 1).toInt());
    const quint16 targetId = quint16(current->data(Qt::UserRole).toInt());
    for (auto* item : items) {
        if (quint16(item->data(Qt::UserRole + 1).toInt()) != targetSemantic) {
            QMessageBox::warning(
                    this, windowTitle(),
                    tr("Instances from different semantic classes cannot be "
                       "merged."));
            return;
        }
    }
    // Upstream rejects the whole merge when any selected instance is locked,
    // before a point is changed.
    for (auto* item : items) {
        const quint32 label =
                (quint32(item->data(Qt::UserRole).toInt()) << 16) |
                quint16(item->data(Qt::UserRole + 1).toInt());
        if (m_document.instanceLocked(label)) {
            statusBar()->showMessage(
                    tr("Unlock the selected instances before merging."), 12000);
            return;
        }
    }
    // O(labels): one pass over the frame counts every selected instance
    // instead of rescanning it per instance.
    QHash<quint16, int> counts;
    for (auto* item : items)
        counts.insert(quint16(item->data(Qt::UserRole).toInt()), 0);
    for (quint32 label : m_document.frame().labels) {
        const quint16 id = quint16(label >> 16);
        if ((label & 0xffffu) == targetSemantic && counts.contains(id))
            ++counts[id];
    }
    int points = 0;
    int hidden = 0;
    for (auto it = counts.cbegin(); it != counts.cend(); ++it) {
        if (it.key() == targetId) continue;
        points += it.value();
        if (m_hiddenSemantics.contains(targetSemantic) ||
            m_hiddenInstances.contains((quint32(it.key()) << 16) |
                                       targetSemantic))
            hidden += it.value();
    }
    if (QMessageBox::question(
                this, windowTitle(),
                tr("Merge %1 points, including %2 hidden points, into "
                   "instance %3? The target ID is retained.")
                        .arg(points)
                        .arg(hidden)
                        .arg(targetId),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::Yes) != QMessageBox::Yes)
        return;
    m_view->cancelPolygon();
    QVector<QPair<quint16, quint16>> sources;
    for (auto* item : items)
        sources.append(
                {targetSemantic, quint16(item->data(Qt::UserRole).toInt())});
    QString error;
    if (!m_document.mergeInstances(targetSemantic, targetId, sources, &error) &&
        !error.isEmpty())
        QMessageBox::warning(this, windowTitle(), error);
    refresh();
}

quint16 PointCloudWindow::currentSemantic() const {
    if (const auto* item = m_classList->currentItem())
        return quint16(item->data(Qt::UserRole).toInt());
    return m_classNames.isEmpty() ? 0 : m_classNames.firstKey();
}

QPair<quint16, quint16> PointCloudWindow::currentInstanceKey() const {
    for (auto* item : m_instanceList->selectedItems())
        if (item == m_instanceList->currentItem())
            return {quint16(item->data(Qt::UserRole + 1).toInt()),
                    quint16(item->data(Qt::UserRole).toInt())};
    return {0, 0};
}

quint16 PointCloudWindow::currentInstance() const {
    return currentInstanceKey().second;
}

void PointCloudWindow::updateWindowTitle() {
    QString title = tr("Point Cloud");
    const QString suffix = dirty() ? QStringLiteral(" *") : QString();
    const QString path = m_document.frame().path;
    if (!path.isEmpty()) {
        title += QStringLiteral(" \u00b7 ");
        QString directory = QFileInfo(path).path();
        const QFontMetrics metrics(QApplication::font("QTitleBar"));
        const int width = int(this->width() * 0.9);
        if (metrics.horizontalAdvance(title + directory + suffix) > width) {
            int low = 0;
            int high = directory.size();
            while (low < high) {
                const int count = (low + high + 1) / 2;
                const int left = (count + 1) / 2;
                const int right = count / 2;
                const QString candidate =
                        directory.left(left) + QStringLiteral("../../") +
                        (right ? directory.right(right) : QString());
                if (metrics.horizontalAdvance(title + candidate + suffix) <=
                    width)
                    low = count;
                else
                    high = count - 1;
            }
            directory = directory.left((low + 1) / 2) +
                        QStringLiteral("../../") +
                        (low / 2 ? directory.right(low / 2) : QString());
        }
        title += directory;
    }
    setWindowTitle(title + suffix);
}

void PointCloudWindow::resizeEvent(QResizeEvent* event) {
    QMainWindow::resizeEvent(event);
    updateWindowTitle();
}

void PointCloudWindow::updateCamera() {
    if (!m_cameraPanel) return;
    m_cameraPanel->setFrame(&m_document.frame());
    QHash<quint16, QColor> pointColors;
    const auto& segmentationColors =
            m_detectionClassesActive ? m_otherClassColors : m_classColors;
    for (auto it = segmentationColors.cbegin(); it != segmentationColors.cend();
         ++it)
        pointColors.insert(it.key(), it.value());
    m_cameraPanel->setPointColorStyle(
            PointCloudColorMode(m_colorMode ? m_colorMode->currentIndex() : 0),
            pointColors);
    m_cameraPanel->setCreationPreview(m_view->creationPreview());
    QHash<int, QColor> colors;
    const auto& detectionColors =
            m_detectionClassesActive ? m_classColors : m_otherClassColors;
    for (auto it = detectionColors.cbegin(); it != detectionColors.cend(); ++it)
        colors.insert(it.key(), it.value());
    m_cameraPanel->setCuboidStyle(colors, m_selectedCuboid,
                                  m_detectionClassesActive);
    QSet<int> hiddenCuboids = m_view->hiddenCuboids;
    const auto& hiddenClasses = m_detectionClassesActive
                                        ? m_hiddenSemantics
                                        : m_otherHiddenSemantics;
    for (const auto& box : m_document.frame().cuboids)
        if (hiddenClasses.contains(quint16(box.classId)))
            hiddenCuboids.insert(box.id);
    m_cameraPanel->setVisibility(m_detectionClassesActive
                                         ? m_otherHiddenSemantics
                                         : m_hiddenSemantics,
                                 m_hiddenInstances, hiddenCuboids);
}

void PointCloudWindow::setDetectionTask(bool detection) {
    m_taskLocked = true;
    m_lockedTab = detection ? 0 : 1;
    m_tabs->setTabEnabled(m_lockedTab, true);
    m_tabs->setTabToolTip(m_lockedTab,
                          detection ? tr("Detection") : tr("Segmentation"));
    // The task type is fixed by the Create task wizard (upstream dialog).
    m_tabs->setTabEnabled(1 - m_lockedTab, false);
    m_tabs->setTabToolTip(1 - m_lockedTab,
                          tr("Create a new task to change the task type."));
    if (m_tabs->currentIndex() != m_lockedTab)
        m_tabs->setCurrentIndex(m_lockedTab);
    else
        taskChanged();
}

QString PointCloudWindow::frameLabelPath(const QString& path) const {
    if (path == m_document.frame().path) return m_document.frame().labelPath;
    const auto override =
            m_labelOverrides.constFind(QFileInfo(path).absoluteFilePath());
    if (override != m_labelOverrides.constEnd()) return override.value();
    const QString output = labelOutput(path, m_outputDirectory);
    if (!output.isEmpty()) return output;
    // Upstream label_candidates: the first present source label, else the
    // label next to the point cloud.
    QString direct, sibling;
    sourceLabelPaths(path, &direct, &sibling);
    const auto present = [](const QString& candidate) {
        const QFileInfo info(candidate);
        return info.exists() || info.isSymLink();
    };
    return present(direct) || !present(sibling) ? direct : sibling;
}

// Upstream show: settle the window geometry before it is mapped.
void PointCloudWindow::show() {
    if (!isVisible()) {
        // Upstream show(): settle the polish and layout before mapping the
        // window. The upstream grab() is not portable: rendering a hidden
        // QOpenGLWidget offscreen initializes it against a throwaway context,
        // and the stale GL pointers crash the real initializeGL on show.
        ensurePolished();
        if (layout()) layout()->activate();
    }
    QMainWindow::show();
}

bool PointCloudWindow::openFile(const QString& path) {
    if (m_loading) return false;
    const QFileInfo info(path);
    // Upstream open_directory: the frames of a directory in natural order,
    // entering velodyne when present. open_file: a single file outside a
    // sequence loads on its own.
    QString error;
    const QStringList frames = pointCloudDiscoverFrames(
            info.isDir() ? path : info.absolutePath(), &error);
    if (!error.isEmpty()) {
        QMessageBox::warning(this, tr("Point Cloud"), error);
        return false;
    }
    // Upstream open_paths: the output directory remembered for the dataset.
    // A load that does not happen leaves the session as it was.
    const auto openPaths = [&](const QStringList& files, int index) {
        QScopedValueRollback<QString> output(
                m_outputDirectory,
                QSettings(QStringLiteral("anylabeling"),
                          QStringLiteral("pointcloud"))
                        .value(outputDirectoryKey(files.first()))
                        .toString());
        if (!loadFrame(files, index)) return false;
        output.commit();
        return true;
    };
    if (info.isDir()) return openPaths(frames, 0);
    const QString targetPath = info.canonicalFilePath().isEmpty()
                                       ? info.absoluteFilePath()
                                       : info.canonicalFilePath();
    for (int row = 0; row < frames.size(); ++row) {
        const QFileInfo candidate(frames[row]);
        const QString candidatePath = candidate.canonicalFilePath().isEmpty()
                                              ? candidate.absoluteFilePath()
                                              : candidate.canonicalFilePath();
        if (candidatePath == targetPath) return openPaths(frames, row);
    }
    // Upstream open_file: the file loads alone without an output directory,
    // bound to the label next to it; the other associations are kept.
    const QString direct = labelOutput(path, QString());
    QScopedValueRollback<QString> output(m_outputDirectory);
    QScopedValueRollback<QMap<QString, QString>> overrides(m_labelOverrides);
    m_labelOverrides.insert(QFileInfo(path).absoluteFilePath(), direct);
    if (!loadFrame({path}, 0)) return false;
    output.commit();
    overrides.commit();
    return true;
}

void PointCloudWindow::selectFrame(int index) {
    if (m_changingFile || index < 0 || index >= m_files.size()) return;
    if (m_loading) {
        if (m_loadingFrame >= 0) m_queuedFrame = index;
        return;
    }
    if (!loadFrame(m_files, index)) {
        const QScopedValueRollback<bool> changing(m_changingFile, true);
        m_fileList->setCurrentRow(m_files.indexOf(m_document.frame().path));
    }
}

namespace {
QString framePrefetchKey(const QString& path, const QString& output) {
    // A cached frame includes annotations: reject results produced before a
    // save/import or an external file change, including optional sidecars.
    QString key =
            QFileInfo(path).absoluteFilePath() + QLatin1Char('|') + output;
    QString direct, sibling;
    sourceLabelPaths(path, &direct, &sibling);
    for (const QString& candidate :
         {path, output, direct, sibling, pointCloudCuboidPath(output),
          pointCloudCuboidPath(direct), pointCloudCuboidPath(sibling)}) {
        const QFileInfo info(candidate);
        key += QLatin1Char('|') + QString::number(info.exists()) +
               QLatin1Char(':') + QString::number(info.size()) +
               QLatin1Char(':') +
               QString::number(info.lastModified().toMSecsSinceEpoch());
    }
    return key;
}
}  // namespace

bool PointCloudWindow::loadFrame(const QStringList& files, int index) {
    if (m_loading || index < 0 || index >= files.size() || !confirmSaved())
        return false;
    const QScopedValueRollback<bool> loading(m_loading, true);
    m_loadingFrame = files == m_files ? index : -1;
    bool loaded = false;
    // Upstream _set_loading brackets the whole load; the guard restores the
    // actions, toolbars and the navigation focus on every return path, and
    // re-derives the action states the bracket has overridden.
    struct LoadingGuard {
        PointCloudWindow* window;
        bool& loaded;
        ~LoadingGuard() {
            const int queued = window->m_queuedFrame;
            window->m_queuedFrame = -1;
            window->m_loadingFrame = -1;
            window->setLoading(false);
            window->refresh();
            if (loaded && queued >= 0)
                QTimer::singleShot(0, window, [window = window, queued] {
                    window->selectFrame(queued);
                });
        }
    } loadingGuard{this, loaded};
    setLoading(true);
    const QString path = files[index];
    const QByteArray snapshot = datasetSnapshot();
    PointCloudFrame frame;
    QString error;
    // Upstream _resolve_label_path: a bound Save As target wins, else the
    // output directory, else the source labels.
    const QString labelPath = frameLabelPath(path);
    // An absent output label is read from the source labels (upstream
    // _request_frame) and stays the frame's unsaved target.
    const bool outputFallback =
            outputLabelAbsent(path, labelPath, m_outputDirectory);
    const QString cacheKey = framePrefetchKey(path, labelPath);
    auto cached = m_prefetch.find(cacheKey);
    if (cached != m_prefetch.end()) {
        frame = std::move(cached.value());
        m_prefetch.erase(cached);
    } else {
        QProgressDialog progress(tr("Loading and validating point cloud…"),
                                 tr("Cancel"), 0, 0, this);
        progress.setObjectName(QStringLiteral("PointCloudLoadProgress"));
        progress.setWindowModality(Qt::WindowModal);
        progress.setMinimumDuration(500);
        progress.setAutoClose(false);
        m_loadProgress = &progress;
        std::atomic<bool> cancelled{false};
        connect(&progress, &QProgressDialog::canceled, this,
                [&] { cancelled.store(true); });
        QTimer cancellationPoll;
        connect(&cancellationPoll, &QTimer::timeout, this, [&] {
            if (progress.wasCanceled()) cancelled.store(true);
        });
        cancellationPoll.start(10);
        bool success = false;
        // One candidate frame, plus bounded parser staging; no worker touches
        // Qt UI or the current document. wait() joins all accesses before local
        // teardown.
        std::unique_ptr<QThread> reader(QThread::create([&] {
            try {
                success = loadPointCloudFrame(
                        path, &frame, &error, labelPath,
                        [&] { return cancelled.load(); }, outputFallback);
            } catch (const std::exception& exception) {
                error = QString::fromUtf8(exception.what());
            } catch (...) {
                error = tr("Point-cloud loading failed");
            }
        }));
        QEventLoop loop;
        connect(reader.get(), &QThread::finished, &loop, &QEventLoop::quit);
        reader->start();
        progress.setValue(0);
        loop.exec();
        reader->wait();
        cancellationPoll.stop();
        const bool wasCancelled = cancelled.load() || progress.wasCanceled();
        m_loadProgress = nullptr;
        progress.close();
        if (wasCancelled) {
            m_status->setText(tr("Point-cloud loading cancelled"));
            return false;
        }
        if (snapshot != datasetSnapshot()) {
            m_status->setText(
                    tr("The point-cloud workspace changed during loading"));
            return false;
        }
        if (!success) {
            QMessageBox::warning(this, windowTitle(), error);
            return false;
        }
    }
    if (!m_view->prepareFrame(&frame, &error)) {
        QMessageBox::warning(this, windowTitle(), error);
        return false;
    }
    // A successful save already reset the baseline. Remaining config edits
    // were discarded; restore them only after the replacement can render.
    if (configDirty()) {
        for (bool detection : {false, true}) {
            auto& names = detection == m_detectionClassesActive
                                  ? m_classNames
                                  : m_otherClassNames;
            auto& colors = detection == m_detectionClassesActive
                                   ? m_classColors
                                   : m_otherClassColors;
            names.clear();
            colors.clear();
            loadPointCloudClassSection(
                    m_savedClasses
                            .value(detection ? QStringLiteral("detection")
                                             : QStringLiteral("segmentation"))
                            .toObject()
                            .value(QStringLiteral("classes")),
                    detection, &names, &colors, nullptr);
        }
    }
    m_document.setFrame(std::move(frame));
    m_view->setFrame(&m_document.frame());
    // Upstream _load_finished: the loaded frame is bound to its label path.
    m_labelOverrides.insert(m_document.frame().path,
                            m_document.frame().labelPath);
    {
        const QScopedValueRollback<bool> changing(m_changingFile, true);
        m_files = files;
        updateFrameItems();
    }
    m_displayRevision = m_document.revision();
    refresh();
    updateCamera();
    // Upstream: a loaded frame reports its warnings through the dialog.
    if (!m_document.frame().warnings.isEmpty())
        QMessageBox::warning(
                this, tr("Point Cloud"),
                m_document.frame().warnings.join(QLatin1Char('\n')));
    schedulePrefetch(index);
    loaded = true;
    return true;
}

PointCloudWindow::~PointCloudWindow() {
    // Join plugin-owned code before the window and plugin may be unloaded.
    m_prefetchCancelled.store(true);
    for (auto& job : m_prefetchJobs) job.waitForFinished();
}

void PointCloudWindow::schedulePrefetch(int index) {
    m_prefetchJobs.erase(
            std::remove_if(m_prefetchJobs.begin(), m_prefetchJobs.end(),
                           [](const auto& job) { return job.isFinished(); }),
            m_prefetchJobs.end());
    for (int offset : {-1, 1, -2, 2}) {
        const int target = index + offset;
        if (target < 0 || target >= m_files.size()) continue;
        const QString path = m_files[target];
        const QString labelPath = frameLabelPath(path);
        const bool outputFallback =
                outputLabelAbsent(path, labelPath, m_outputDirectory);
        const QString key = framePrefetchKey(path, labelPath);
        if (path == m_document.frame().path || m_prefetch.contains(key) ||
            m_prefetching.contains(key) || m_prefetching.size() >= 4)
            continue;
        m_prefetching.insert(key);
        auto* watcher =
                new QFutureWatcher<QPair<PointCloudFrame, QString>>(this);
        connect(watcher,
                &QFutureWatcher<QPair<PointCloudFrame, QString>>::finished,
                this, [this, watcher, key, path, labelPath, outputFallback]() {
                    watcher->deleteLater();
                    m_prefetching.remove(key);
                    const auto result = watcher->result();
                    if (!result.second.isEmpty() ||
                        key != framePrefetchKey(path, labelPath) ||
                        !m_files.contains(path))
                        return;
                    while (m_prefetch.size() >= 4)
                        m_prefetch.erase(m_prefetch.begin());
                    m_prefetch.insert(key, result.first);
                });
        auto future = QtConcurrent::run([path, labelPath, outputFallback,
                                         cancelled = &m_prefetchCancelled]() {
            PointCloudFrame frame;
            QString error;
            try {
                if (!loadPointCloudFrame(
                            path, &frame, &error, labelPath,
                            [cancelled] { return cancelled->load(); },
                            outputFallback) &&
                    error.isEmpty())
                    error = QStringLiteral("Point-cloud prefetch failed");
            } catch (const std::exception& exception) {
                error = QString::fromUtf8(exception.what());
            } catch (...) {
                error = QStringLiteral("Point-cloud prefetch failed");
            }
            return qMakePair(frame, error);
        });
        m_prefetchJobs.append(future);
        watcher->setFuture(future);
    }
}

bool PointCloudWindow::saveWork(bool onlyChanged) {
    // Upstream save_work: the timer stays off until the next edit.
    m_autosave.stop();
    cancelCreation();
    if (!m_document.frame().path.isEmpty() &&
        (!onlyChanged || m_document.dirty()) &&
        !saveAnnotations(m_document.frame().labelPath, onlyChanged)) {
        m_autosave.stop();
        return false;
    }
    if (configDirty()) {
        const QString path =
                m_classConfigPath.isEmpty()
                        ? QDir(QFileInfo(
                                       QSettings(QStringLiteral("anylabeling"),
                                                 QStringLiteral("pointcloud"))
                                               .fileName())
                                       .absolutePath())
                                  .filePath(QStringLiteral(
                                          "pointcloud_classes.json"))
                        : m_classConfigPath;
        QString error;
        if (!saveClassDefinitions(path, &error)) {
            m_autosave.stop();
            QMessageBox::warning(
                    this, windowTitle(),
                    tr("Could not save class definitions to %1: %2")
                            .arg(path, error));
            return false;
        }
    }
    m_autosave.stop();
    return true;
}

void PointCloudWindow::saveAs() {
    if (m_loading || m_document.frame().path.isEmpty()) return;
    // Upstream save_as: autosave stays off while the dialog is open.
    m_autosave.stop();
    cancelCreation();
    const QString path = QFileDialog::getSaveFileName(
            this, tr("Save complete frame labels"),
            m_document.frame().labelPath, tr("Point labels (*.label)"), nullptr,
            QFileDialog::DontUseNativeDialog |
                    QFileDialog::DontUseCustomDirectoryIcons);
    if (path.isEmpty()) {
        scheduleAutosave();
        return;
    }
    const QString cloud = QFileInfo(m_document.frame().path).fileName();
    const QString label = QFileInfo(path).fileName();
    if (QFileInfo(path).completeBaseName() !=
                QFileInfo(m_document.frame().path).completeBaseName() &&
        QMessageBox::question(
                this, tr("Point Cloud"),
                tr("Save labels for %1 as %2? Keep this association when "
                   "reopening.")
                        .arg(cloud)
                        .arg(label),
                QMessageBox::Ok | QMessageBox::Cancel,
                QMessageBox::Cancel) != QMessageBox::Ok) {
        scheduleAutosave();
        return;
    }
    // Upstream save_as writes over an existing file without asking again.
    if (!saveAnnotations(path, false, true)) return;
    statusBar()->showMessage(
            tr("Labels: %1. Class definitions: %2.")
                    .arg(path)
                    .arg(m_classConfigPath.isEmpty() ? tr("Unlabeled only")
                                                     : m_classConfigPath),
            12000);
}

void PointCloudWindow::changeOutputDirectory() {
    if (m_document.frame().path.isEmpty()) return;
    // Upstream _change_output_directory: the frame is saved into the chosen
    // directory first; only a successful save changes the session.
    m_autosave.stop();
    cancelCreation();
    const QString chosen = QFileDialog::getExistingDirectory(
            this, tr("Change output directory"),
            m_outputDirectory.isEmpty()
                    ? QFileInfo(m_document.frame().labelPath).absolutePath()
                    : m_outputDirectory,
            QFileDialog::DontUseNativeDialog |
                    QFileDialog::DontUseCustomDirectoryIcons);
    if (chosen.isEmpty()) {
        scheduleAutosave();
        return;
    }
    const QFileInfo info(chosen);
    const QString directory = info.canonicalFilePath().isEmpty()
                                      ? info.absoluteFilePath()
                                      : info.canonicalFilePath();
    const QString target = QDir(directory).filePath(
            QFileInfo(m_document.frame().path).completeBaseName() +
            QStringLiteral(".label"));
    if (!saveAnnotations(target)) return;
    m_outputDirectory = directory;
    // The directory is remembered for the dataset of the current frame.
    QSettings(QStringLiteral("anylabeling"), QStringLiteral("pointcloud"))
            .setValue(outputDirectoryKey(m_document.frame().path), directory);
    // Upstream drops the associations of this sequence and binds the current
    // frame to its new target.
    for (const QString& path : m_files)
        m_labelOverrides.remove(QFileInfo(path).absoluteFilePath());
    m_labelOverrides.insert(m_document.frame().path, target);
    updateFrameItems();
    scheduleAutosave();
}

bool PointCloudWindow::confirmSaved() {
    // Upstream _leave_decision: autosave first, ask only when it fails. Only
    // the cuboid creation is cancelled here — an active polygon keeps
    // deferring the autosave, so the user is asked instead of losing it.
    m_autosave.stop();
    m_view->setCreating(false);
    for (auto* view : m_orthographic) view->setCreating(false);
    if (m_drawAction) m_drawAction->setChecked(false);
    if (!dirty()) return true;
    if (autosave()) return true;
    const auto choice = QMessageBox::warning(
            this, tr("Unsaved point cloud work"),
            tr("Labels or class definitions have unsaved changes. Save before "
               "leaving?"),
            QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel,
            QMessageBox::Cancel);
    if (choice == QMessageBox::Discard) return true;
    return choice == QMessageBox::Save && saveWork(true);
}

// Upstream close_after_approval: the workspace close chain already ran the
// leave decision (confirmSaved), so approve the close, stop the autosave and
// close without prompting again. WA_DeleteOnClose then destroys the window.
void PointCloudWindow::closeAfterApproval() {
    m_closeApproved = true;
    setAttribute(Qt::WA_DeleteOnClose);
    m_autosave.stop();
    close();
}

// Upstream _toggle_reviewed: flips the stored review signature of one frame
// and refreshes its row icon.
void PointCloudWindow::toggleReviewed(int row) {
    const bool reviewed = m_fileList->item(row)->data(Qt::UserRole).toBool();
    const bool current = row == m_files.indexOf(m_document.frame().path);
    if (!reviewed && current && !saveWork()) return;
    const QString path = m_files.value(row);
    const QString target =
            current ? m_document.frame().labelPath : frameLabelPath(path);
    const QString signature = reviewSignature(path, target);
    if (!reviewed && signature.isEmpty()) {
        statusBar()->showMessage(
                tr("Open this frame before marking it as reviewed."), 12000);
        return;
    }
    QSettings(QStringLiteral("anylabeling"), QStringLiteral("pointcloud"))
            .setValue(reviewKey(target), reviewed ? QString() : signature);
    updateFrameItems();
}

// Upstream _set_loading: disables the file and edit actions, the central
// widget and the toolbars; the navigation focus is restored afterwards. The
// flag also drives the slot guards, so a triggered action stays inert.
void PointCloudWindow::setLoading(bool loading) {
    m_loading = loading;
    if (loading) m_navigationFocus = QApplication::focusWidget();
    for (QAction* action : {m_createTaskAction, m_saveAsAction, m_uploadAction,
                            m_exportAction, m_undoAction, m_redoAction})
        action->setEnabled(!loading);
    centralWidget()->setEnabled(!loading);
    if (!loading && m_navigationFocus) {
        m_navigationFocus->setFocus();
        m_navigationFocus = nullptr;
    }
    for (auto* toolbar : findChildren<QToolBar*>())
        toolbar->setEnabled(!loading);
}

void PointCloudWindow::scheduleAutosave() {
    if (dirty()) m_autosave.start();
}

bool PointCloudWindow::autosave() {
    if (m_loading) return false;
    // Upstream detection.active: a cuboid being drawn or a selection in
    // progress defers the save. A modal dialog pauses the timer the way
    // upstream _confirm does.
    if (editActive() || QApplication::activeModalWidget()) {
        m_autosave.start();
        return false;
    }
    return saveWork(true);
}

bool PointCloudWindow::editActive() const {
    if (m_view->creating() || m_view->selectionActive()) return true;
    for (auto* view : m_orthographic)
        if (view->creating()) return true;
    return false;
}

void PointCloudWindow::applySelection(const QVector<int>& indices) {
    if (m_tabs->currentIndex() == 0) return;
    // The operation actions follow PointCloudDocument::Operation's order.
    int operation = 0;
    for (int i = 0; i < m_operationActions.size(); ++i)
        if (m_operationActions[i]->isChecked()) {
            operation = i;
            break;
        }
    const auto& labels = m_document.frame().labels;
    // Upstream _apply_selection: assign and create target the selected
    // class; add, remove and split target the class of the selected
    // instance (key[0]) and ignore the class list.
    const auto key = currentInstanceKey();
    const auto operationId = PointCloudDocument::Operation(operation);
    quint16 semantic = currentSemantic();
    if (operationId == PointCloudDocument::AddToInstance ||
        operationId == PointCloudDocument::RemoveFromInstance ||
        operationId == PointCloudDocument::SplitInstance) {
        if (!key.second) {
            statusBar()->showMessage(tr("Select an instance first."), 12000);
            return;
        }
        semantic = key.first;
    }
    QString error;
    // Upstream editable_indices: locked classes and instances are not painted.
    QVector<int> editable;
    for (int index : indices)
        if (index >= 0 && index < labels.size() &&
            !m_document.instanceLocked(labels[index]))
            editable.append(index);
    if (editable.isEmpty()) {
        statusBar()->showMessage(tr("No editable points selected."), 12000);
        return;
    }
    if (operationId == PointCloudDocument::AddToInstance) {
        // Upstream confirm: adding points that already belong to other
        // instances of the same class transfers them.
        int transferred = 0;
        for (int index : editable) {
            const quint32 label = labels[index];
            const quint16 instance = quint16(label >> 16);
            if (quint16(label & 0xffffu) == semantic && instance &&
                instance != key.second)
                ++transferred;
        }
        if (transferred &&
            QMessageBox::question(
                    this, windowTitle(),
                    tr("Transfer %1 points from their existing instances? "
                       "Other semantic classes are excluded.")
                            .arg(transferred),
                    QMessageBox::Yes | QMessageBox::No,
                    // Upstream _confirm defaults to the conservative reject.
                    QMessageBox::No) == QMessageBox::No)
            return;
    }
    QVector<int> unique;
    QVector<quint32> before;
    for (int index : indices) {
        if (index < 0 || index >= labels.size() || unique.contains(index))
            continue;
        unique.append(index);
        before.append(labels[index]);
    }
    if (!m_document.operate(editable, semantic, key.second, operationId,
                            &error)) {
        if (!error.isEmpty()) QMessageBox::warning(this, windowTitle(), error);
        return;
    }
    int changed = 0;
    for (int i = 0; i < unique.size(); ++i)
        changed += labels[unique[i]] != before[i];
    refresh();
    updateCamera();
    QString message = tr("Modified %1 points.").arg(changed);
    if (operationId == PointCloudDocument::AddToInstance ||
        operationId == PointCloudDocument::CreateInstance) {
        // Upstream message suffix: the selected points of other classes
        // were left alone.
        int excluded = 0;
        for (int index : editable)
            if (quint16(labels[index] & 0xffffu) != semantic) ++excluded;
        if (excluded)
            message +=
                    " " + tr("Excluded %1 points belonging to other semantic "
                             "classes.")
                                  .arg(excluded);
    }
    statusBar()->showMessage(message, 12000);
}

void PointCloudWindow::refresh() {
    const auto& frame = m_document.frame();
    const bool detection = m_tabs->currentIndex() == 0;
    const bool loaded = !frame.path.isEmpty();
    updateWindowTitle();
    const int currentClass =
            m_classList->currentItem()
                    ? m_classList->currentItem()->data(Qt::UserRole).toInt()
                    : -1;
    QSet<quint32> selectedInstances;
    for (auto* item : m_instanceList->selectedItems())
        selectedInstances.insert(
                (quint32(item->data(Qt::UserRole).toInt()) << 16) |
                quint16(item->data(Qt::UserRole + 1).toInt()));
    const quint32 currentInstanceId =
            m_instanceList->currentItem()
                    ? (quint32(m_instanceList->currentItem()
                                       ->data(Qt::UserRole)
                                       .toInt())
                       << 16) |
                              quint16(m_instanceList->currentItem()
                                              ->data(Qt::UserRole + 1)
                                              .toInt())
                    : 0;
    QHash<quint16, int> counts;
    QMap<QPair<quint16, quint16>, int> instanceCounts;
    for (quint32 label : frame.labels) {
        const quint16 semantic = quint16(label & 0xffffu);
        ++counts[semantic];
        if (label >> 16) ++instanceCounts[{semantic, quint16(label >> 16)}];
    }
    QHash<quint16, bool> anyCuboidVisible;
    QList<quint16> ids = m_classNames.keys();
    if (detection) {
        // Upstream detection._refresh_lists lists the detection definitions
        // and the object classes; point labels do not count here.
        counts.clear();
        ids.removeAll(0);
        for (const auto& box : frame.cuboids) {
            ++counts[quint16(box.classId)];
            anyCuboidVisible[quint16(box.classId)] |=
                    !m_view->hiddenCuboids.contains(box.id);
        }
    }
    for (auto it = counts.cbegin(); it != counts.cend(); ++it)
        if (!m_classNames.contains(it.key())) ids.append(it.key());
    std::sort(ids.begin(), ids.end());
    // Upstream derives a stable color from the ID when no class defines one.
    const auto derivedColor = [](quint32 code) {
        return QColor(int((code * 37 + 83) % 191 + 64),
                      int((code * 73 + 41) % 191 + 64),
                      int((code * 109 + 19) % 191 + 64));
    };
    {
        const QSignalBlocker blocker(m_classList);
        m_classList->clear();
        for (quint16 id : ids) {
            const QString name = m_classNames.value(id, tr("Unknown"));
            QColor color = m_classColors.value(id);
            if (!m_classColors.contains(id))
                color = detection ? QColor(0x60, 0xa5, 0xfa) : derivedColor(id);
            auto* item = new QListWidgetItem(
                    detection ? tr("%1 (%2)").arg(name).arg(id)
                              : tr("%1 (%2) \302\267 %3")
                                        .arg(name)
                                        .arg(id)
                                        .arg(groupedCount(counts.value(id))),
                    m_classList);
            item->setData(Qt::UserRole, int(id));
            item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
            item->setBackground(color);
            // A label is visible when it has no object or one is visible.
            if (detection) {
                item->setCheckState(
                        (!counts.contains(id) || anyCuboidVisible.value(id))
                                ? Qt::Checked
                                : Qt::Unchecked);
                item->setData(Qt::UserRole + 1,
                              item->checkState() == Qt::Checked);
                // Upstream _refresh_lists: a label is locked when it has
                // objects and every one is locked.
                bool locked = counts.contains(id);
                for (const auto& box : frame.cuboids)
                    if (box.classId == id) locked &= box.locked;
                item->setData(PointCloudListWidget::LockedRole, locked);
            } else {
                item->setCheckState(m_hiddenSemantics.contains(id)
                                            ? Qt::Unchecked
                                            : Qt::Checked);
                // Upstream _update_file_item: the shared row refresh marks
                // every row locked/removable — class 0 is not removable.
                const bool locked = m_document.lockedClasses().contains(id);
                item->setData(PointCloudListWidget::LockedRole, locked);
                item->setData(PointCloudListWidget::RemovableRole,
                              !locked && id != 0);
            }
            if (int(id) == currentClass) m_classList->setCurrentItem(item);
        }
    }
    if (!detection) {
        m_classHeading->setText(
                tr("Classes (%1)").arg(ids.count() - ids.contains(0)));
    }
    // Upstream _refresh rebuilds the instance list in both tasks. The
    // detection box from the current instance (upstream from_instance) reads
    // the selection of this list.
    {
        const QSignalBlocker blocker(m_instanceList);
        m_instanceList->clear();
        for (auto it = instanceCounts.cbegin(); it != instanceCounts.cend();
             ++it) {
            const QString name =
                    m_classNames.value(it.key().first, tr("Unknown"));
            auto* item =
                    new QListWidgetItem(tr("%1 \302\267 #%2 \302\267 %3")
                                                .arg(name)
                                                .arg(it.key().second)
                                                .arg(groupedCount(it.value())),
                                        m_instanceList);
            item->setData(Qt::UserRole, int(it.key().second));
            item->setData(Qt::UserRole + 1, int(it.key().first));
            item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
            const quint32 code =
                    (quint32(it.key().second) << 16) | it.key().first;
            item->setCheckState(m_focusedInstances.contains(code)
                                        ? Qt::Checked
                                        : Qt::Unchecked);
            const bool locked = m_document.instanceLocked(
                    (quint32(it.key().second) << 16) | it.key().first);
            item->setData(PointCloudListWidget::LockedRole, locked);
            item->setData(PointCloudListWidget::RemovableRole, !locked);
            item->setBackground(derivedColor((quint32(it.key().second) << 16) |
                                             it.key().first));
            if (code == currentInstanceId)
                m_instanceList->setCurrentItem(item,
                                               QItemSelectionModel::NoUpdate);
            if (selectedInstances.contains(code)) item->setSelected(true);
        }
    }
    if (!detection) {
        m_instanceHeading->setText(
                tr("Instances (%1)").arg(m_instanceList->count()));
    }
    bool allLocked = !frame.cuboids.isEmpty();
    for (const auto& box : frame.cuboids) allLocked &= box.locked;
    // Upstream _refresh: the segmentation class lock covers every class.
    bool classesLocked = !ids.isEmpty();
    for (quint16 id : ids)
        classesLocked &= m_document.lockedClasses().contains(id);
    for (QAction* action : {m_lockObjects, m_lockClasses}) {
        const bool classes = action == m_lockClasses;
        const bool all = classes && !detection ? classesLocked : allLocked;
        const QString title = classes ? (all ? tr("Unlock all classes")
                                             : tr("Lock all classes"))
                                      : (all ? tr("Unlock all objects")
                                             : tr("Lock all objects"));
        action->setText(title);
        action->setToolTip(title);
        action->setIcon(themedIcon(this, all ? "lock" : "unlock"));
        action->setEnabled(classes && !detection ? !ids.isEmpty()
                                                 : !frame.cuboids.isEmpty());
    }
    QHash<quint16, QColor> colors;
    for (auto it = m_classColors.cbegin(); it != m_classColors.cend(); ++it)
        colors.insert(it.key(), it.value());
    m_view->setSemanticColors(colors);
    const auto& segmentationColors =
            detection ? m_otherClassColors : m_classColors;
    colors.clear();
    for (auto it = segmentationColors.cbegin(); it != segmentationColors.cend();
         ++it)
        colors.insert(it.key(), it.value());
    m_view->setPointSemanticColors(colors);
    if (!frame.hasIntensity && m_colorMode->currentIndex() == 1) {
        const QSignalBlocker blocker(m_colorMode);
        const int fallback = detection ? 2 : 0;
        m_colorMode->setCurrentIndex(fallback);
        m_view->setColorMode(PointCloudColorMode(fallback));
    }
    syncRenderActions();
    m_view->classNames = m_classNames;
    if (m_document.revision() != m_displayRevision) {
        m_view->updateColors(m_document.revision() == m_displayRevision + 1
                                     ? &m_document.lastChangedIndices()
                                     : nullptr);
        m_displayRevision = m_document.revision();
    }
    refreshCuboids();
    if (detection) {
        m_labelHeading->setText(tr("Labels (%1)").arg(m_classList->count()));
        m_objectsHeading->setText(
                tr("Objects (%1)").arg(m_cuboidList->count()));
    }
    updateVisibility();
    syncListActions();
    const bool canUndo = loaded && m_document.canUndo();
    const bool canRedo = loaded && m_document.canRedo();
    m_saveAsAction->setEnabled(loaded);
    m_uploadAction->setEnabled(loaded && detection);
    m_exportAction->setEnabled(loaded && detection);
    m_undoAction->setEnabled(canUndo);
    m_redoAction->setEnabled(canRedo);
    const int row = m_files.indexOf(frame.path);
    if (row >= 0)
        updateFileItem(m_fileList, row, frame.path, frame.labelPath, true,
                       m_document.dirty());
    scheduleAutosave();
    updateSummary();
    updateInstanceActions();
    updateSelectionActions();
}

void PointCloudWindow::updateSummary() {
    const auto& frame = m_document.frame();
    const bool detection = m_tabs->currentIndex() == 0;
    if (frame.path.isEmpty()) {
        m_summary->clear();
        return;
    }
    int unlabeled = 0;
    for (quint32 label : frame.labels) unlabeled += !(label & 0xffffu);
    const QString state = m_document.dirty() ? tr("Modified")
                          : (QFileInfo::exists(frame.labelPath) ||
                             QFileInfo::exists(frame.cuboidPath))
                                  ? tr("Saved")
                                  : tr("No result file");
    QString summary = tr("%1 points \302\267 %2 visible \302\267 %3 unlabeled "
                         "\302\267 %4")
                              .arg(frame.points.size())
                              .arg(m_view->visibleIndices().size())
                              .arg(unlabeled)
                              .arg(state);
    if (detection)
        summary += tr(" \302\267 %1 cuboids").arg(frame.cuboids.size());
    m_summary->setText(summary);
    if (m_view->visibleIndices().isEmpty())
        statusBar()->showMessage(
                tr("No points match the display filters. Check the class and "
                   "instance eye icons."),
                12000);
}

// Upstream _update_selection_actions: finish closes a valid polygon, cancel
// clears the polygon or brush stroke; both need an active selection.
void PointCloudWindow::updateSelectionActions() {
    const bool active = m_view->selectionActive();
    m_finishAction->setEnabled(active &&
                               m_view->tool() == PointCloudView::Polygon);
    m_cancelAction->setEnabled(active || m_view->creating());
}

// Upstream _update_instance_actions: the operation, locate and merge
// enablement driven by the selected class and instance.
void PointCloudWindow::updateInstanceActions() {
    if (!m_locateAction || !m_mergeAction) return;
    const bool detection = m_tabs->currentIndex() == 0;
    const quint16 semantic = currentSemantic();
    const auto key = currentInstanceKey();
    const bool selected = !detection && key.second != 0;
    QSet<quint32> selectedLabels;
    for (auto* item : m_instanceList->selectedItems())
        selectedLabels.insert(
                (quint32(quint16(item->data(Qt::UserRole).toInt())) << 16) |
                quint16(item->data(Qt::UserRole + 1).toInt()));
    m_view->setSelectedLabels(selectedLabels);
    for (int i = 0; i < m_operationActions.size(); ++i) {
        auto* action = m_operationActions[i];
        const auto id = PointCloudDocument::Operation(i);
        bool enabled = !detection;
        if (id == PointCloudDocument::AssignSemantic)
            enabled = enabled && !m_document.lockedClasses().contains(semantic);
        else if (id == PointCloudDocument::CreateInstance)
            enabled = enabled && semantic != 0 &&
                      !m_document.lockedClasses().contains(semantic);
        else
            enabled = selected &&
                      !m_document.instanceLocked((quint32(key.second) << 16) |
                                                 key.first);
        action->setEnabled(enabled);
        if (!enabled && action->isChecked() && i != 0)
            m_operationActions.first()->setChecked(true);
    }
    m_locateAction->setEnabled(selected);
    m_mergeAction->setEnabled(false);
    if (selected) {
        const auto chosen = m_instanceList->selectedItems();
        bool locked = false;
        for (auto* item : chosen)
            locked |= m_document.instanceLocked(
                    (quint32(quint16(item->data(Qt::UserRole).toInt())) << 16) |
                    quint16(item->data(Qt::UserRole + 1).toInt()));
        m_mergeAction->setEnabled(chosen.size() > 1 && !locked);
    }
}

void PointCloudWindow::updateVisibility() {
    QSet<quint16> hiddenSemantics;
    QSet<quint32> hiddenInstances;
    if (m_tabs->currentIndex() == 0) {
        // Upstream _visibility_changed: an object follows its own row, and a
        // label is visible when it has no object or one is visible.
        QHash<quint16, int> members;
        QHash<quint16, bool> anyVisible;
        m_view->hiddenCuboids.clear();
        {
            const QSignalBlocker blocker(m_cuboidList);
            for (int row = 0; row < m_cuboidList->count(); ++row) {
                auto* item = m_cuboidList->item(row);
                const int id = item->data(Qt::UserRole).toInt();
                const quint16 classId =
                        quint16(item->data(Qt::UserRole + 1).toInt());
                const bool visible = item->checkState() == Qt::Checked;
                if (!visible) m_view->hiddenCuboids.insert(id);
                ++members[classId];
                anyVisible[classId] |= visible;
            }
        }
        {
            const QSignalBlocker classBlocker(m_classList);
            for (int row = 0; row < m_classList->count(); ++row) {
                auto* item = m_classList->item(row);
                const quint16 id = quint16(item->data(Qt::UserRole).toInt());
                const bool visible =
                        !members.contains(id) || anyVisible.value(id);
                item->setCheckState(visible ? Qt::Checked : Qt::Unchecked);
                item->setData(Qt::UserRole + 1, visible);
            }
        }
    } else {
        for (int row = 0; row < m_classList->count(); ++row) {
            auto* item = m_classList->item(row);
            if (item->checkState() == Qt::Unchecked)
                hiddenSemantics.insert(
                        quint16(item->data(Qt::UserRole).toInt()));
        }
        m_focusedInstances.clear();
        for (int row = 0; row < m_instanceList->count(); ++row) {
            auto* item = m_instanceList->item(row);
            if (item->checkState() == Qt::Checked)
                m_focusedInstances.insert(
                        (quint32(item->data(Qt::UserRole).toInt()) << 16) |
                        quint16(item->data(Qt::UserRole + 1).toInt()));
        }
        for (quint32 label : m_document.frame().labels)
            if (!m_instanceVisibility->isChecked()
                        ? bool(label >> 16)
                        : (!m_focusedInstances.isEmpty() &&
                           !m_focusedInstances.contains(label)))
                hiddenInstances.insert(label);
    }
    m_hiddenSemantics = hiddenSemantics;
    m_hiddenInstances = hiddenInstances;
    m_view->setVisibility(m_hiddenSemantics, m_hiddenInstances);
    for (auto* view : m_orthographic) view->update();
    updateCamera();
    updateSummary();
}

void PointCloudWindow::restoreAll() {
    m_view->cancelPolygon();
    if (m_detectionClassesActive) {
        m_view->hiddenCuboids.clear();
        refreshCuboids();
    } else {
        m_instanceVisibility->setChecked(true);
        for (auto* list : {m_classList, m_instanceList}) {
            const QSignalBlocker blocker(list);
            for (int row = 0; row < list->count(); ++row)
                list->item(row)->setCheckState(
                        list == m_classList ? Qt::Checked : Qt::Unchecked);
        }
    }
    updateVisibility();
    syncListActions();
}

void PointCloudWindow::editClass(bool editing) {
    if (m_loading || m_taskLocked) return;
    const auto* current = m_classList->currentItem();
    if (editing && !current) return;
    QSet<int> used;
    for (int row = 0; row < m_classList->count(); ++row)
        used.insert(m_classList->item(row)->data(Qt::UserRole).toInt());
    int suggested = 1;
    while (suggested < 65535 && used.contains(suggested)) ++suggested;
    PointCloudTaskClass original;
    if (editing) {
        original.id = current->data(Qt::UserRole).toInt();
        original.name = m_classNames.value(quint16(original.id),
                                           QStringLiteral("Unknown"));
        original.color =
                m_classColors.value(quint16(original.id), QColor("#60A5FA"));
    }
    PointCloudClassDialog dialog(editing ? &original : nullptr, used, suggested,
                                 m_detectionClassesActive, this);
    if (!editing) {
        QString name = QStringLiteral("Unknown");
        int suffix = 0;
        while (m_classNames.values().contains(name))
            name = QStringLiteral("Unknown(%1)").arg(++suffix);
        dialog.findChild<QLineEdit*>(QStringLiteral("classDefinitionName"))
                ->setText(name);
    }
    if (dialog.exec() != QDialog::Accepted) return;
    m_view->cancelPolygon();
    const auto definition = dialog.definition();
    m_classNames.insert(quint16(definition.id), definition.name);
    m_classColors.insert(quint16(definition.id), definition.color);
    refresh();
    for (int row = 0; row < m_classList->count(); ++row)
        if (m_classList->item(row)->data(Qt::UserRole).toInt() == definition.id)
            m_classList->setCurrentRow(row);
}

void PointCloudWindow::removeClass() {
    if (m_loading || m_taskLocked || !m_classList->currentItem()) return;
    const quint16 semantic = currentSemantic();
    if (m_document.lockedClasses().contains(semantic)) return;
    for (quint32 label : m_document.lockedInstances())
        if (quint16(label) == semantic) return;
    if (!semantic) {
        QMessageBox::warning(this, windowTitle(),
                             tr("ID 0 is reserved for unlabeled points and "
                                "cannot be removed."));
        return;
    }
    QVector<int> indices;
    const auto& labels = m_document.frame().labels;
    for (int index = 0; index < labels.size(); ++index)
        if (quint16(labels[index]) == semantic) indices.append(index);
    if (QMessageBox::question(
                this, windowTitle(),
                tr("Delete this class and clear semantic and instance labels "
                   "from %1 points in the current frame? Other frames are "
                   "unchanged. Point label changes can be undone.")
                        .arg(indices.size()),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    m_view->cancelPolygon();
    m_document.assign(indices, 0, 0);
    auto& names = m_detectionClassesActive ? m_otherClassNames : m_classNames;
    auto& colors =
            m_detectionClassesActive ? m_otherClassColors : m_classColors;
    names.remove(semantic);
    colors.remove(semantic);
    refresh();
    m_classList->setCurrentRow(-1);
}

bool PointCloudWindow::loadClassDefinitions(const QString& path,
                                            QString* error) {
    if (m_loading)
        return windowFailure(error,
                             tr("Wait for point-cloud loading to finish"));
    if (error) error->clear();
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return windowFailure(error, file.errorString());
    }
    QJsonParseError parseError;
    const QJsonDocument document =
            QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        return windowFailure(error, tr("Invalid class configuration JSON"));
    }
    const QJsonObject root = document.object();
    if (root.value(QStringLiteral("version")).toDouble(-1) != 1)
        return windowFailure(error,
                             tr("Class configuration requires version 1"));
    QMap<quint16, QString> segmentationNames{{0, QStringLiteral("Unlabeled")}},
            detectionNames;
    QMap<quint16, QColor> segmentationColors{
            {0, QColor(QStringLiteral("#808080"))}},
            detectionColors;
    if (root.contains(QStringLiteral("classes"))) {
        if (!loadPointCloudClassSection(root.value(QStringLiteral("classes")),
                                        false, &segmentationNames,
                                        &segmentationColors, error))
            return false;
        // Legacy plugin files used a single class table for both tasks.
        detectionNames = segmentationNames;
        detectionColors = segmentationColors;
        detectionNames.remove(0);
        detectionColors.remove(0);
    } else {
        if (!root.contains(QStringLiteral("detection")) &&
            !root.contains(QStringLiteral("segmentation")))
            return windowFailure(error,
                                 tr("Class configuration requires detection or "
                                    "segmentation classes"));
        if (root.contains(QStringLiteral("detection")) &&
            !loadPointCloudClassSection(
                    root.value(QStringLiteral("detection"))
                            .toObject()
                            .value(QStringLiteral("classes")),
                    true, &detectionNames, &detectionColors, error))
            return false;
        if (root.contains(QStringLiteral("segmentation")) &&
            !loadPointCloudClassSection(
                    root.value(QStringLiteral("segmentation"))
                            .toObject()
                            .value(QStringLiteral("classes")),
                    false, &segmentationNames, &segmentationColors, error))
            return false;
    }
    m_classNames =
            m_detectionClassesActive ? detectionNames : segmentationNames;
    m_classColors =
            m_detectionClassesActive ? detectionColors : segmentationColors;
    m_otherClassNames =
            m_detectionClassesActive ? segmentationNames : detectionNames;
    m_otherClassColors =
            m_detectionClassesActive ? segmentationColors : detectionColors;
    m_classConfigPath = QFileInfo(path).absoluteFilePath();
    m_savedClasses = classDefinitions();
    refresh();
    return true;
}

QJsonObject PointCloudWindow::classDefinitions() const {
    const QJsonObject detection =
            m_detectionClassesActive
                    ? pointCloudClassSection(m_classNames, m_classColors)
                    : pointCloudClassSection(m_otherClassNames,
                                             m_otherClassColors);
    const QJsonObject segmentation =
            m_detectionClassesActive
                    ? pointCloudClassSection(m_otherClassNames,
                                             m_otherClassColors)
                    : pointCloudClassSection(m_classNames, m_classColors);
    return {{QStringLiteral("version"), 1},
            {QStringLiteral("detection"), detection},
            {QStringLiteral("segmentation"), segmentation}};
}

bool PointCloudWindow::writeClassDefinitions(const QString& path,
                                             QString* error) const {
    if (error) error->clear();
    const QFileInfo destination(path);
    const QString resolved = destination.canonicalFilePath().isEmpty()
                                     ? destination.absoluteFilePath()
                                     : destination.canonicalFilePath();
    // A class file must not replace another frame's cuboid sidecar, including
    // one reached through a symlink with an unrelated display name.
    if (resolved.endsWith(QStringLiteral(".cuboids.json"),
                          Qt::CaseInsensitive) ||
        QFileInfo(resolved).suffix().compare(QStringLiteral("json"),
                                             Qt::CaseInsensitive) != 0)
        return windowFailure(
                error, tr("Class definitions must use a separate JSON file."));
    if (path.isEmpty() ||
        QFileInfo(path).suffix().compare(QStringLiteral("json"),
                                         Qt::CaseInsensitive) != 0 ||
        QFileInfo(path).absoluteFilePath() ==
                QFileInfo(m_document.frame().path).absoluteFilePath() ||
        QFileInfo(path).absoluteFilePath() ==
                QFileInfo(m_document.frame().labelPath).absoluteFilePath() ||
        QFileInfo(path).absoluteFilePath() ==
                QFileInfo(m_document.frame().cuboidPath).absoluteFilePath() ||
        (!m_document.frame().labelPath.isEmpty() &&
         QFileInfo(path).absoluteFilePath() ==
                 QFileInfo(pointCloudCuboidPath(m_document.frame().labelPath))
                         .absoluteFilePath())) {
        if (error)
            *error = tr("Class definitions must use a separate JSON file.");
        return false;
    }
    if (!QDir().mkpath(destination.absolutePath()))
        return windowFailure(
                error,
                tr("Could not create the class configuration directory"));
    QSaveFile output(path);
    const QByteArray data =
            QJsonDocument(classDefinitions()).toJson(QJsonDocument::Indented);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(data) != data.size() || !output.commit()) {
        if (error) *error = output.errorString();
        return false;
    }
    return true;
}

bool PointCloudWindow::saveClassDefinitions(const QString& path,
                                            QString* error) {
    if (!writeClassDefinitions(path, error)) return false;
    m_classConfigPath = QFileInfo(path).absoluteFilePath();
    m_savedClasses = classDefinitions();
    refresh();
    return true;
}

void PointCloudWindow::switchTaskClasses(bool detection) {
    if (detection == m_detectionClassesActive) return;
    m_classNames.swap(m_otherClassNames);
    m_classColors.swap(m_otherClassColors);
    m_hiddenSemantics.swap(m_otherHiddenSemantics);
    m_detectionClassesActive = detection;
}

void PointCloudWindow::closeEvent(QCloseEvent* event) {
    if (m_loading) {
        if (m_loadProgress) {
            m_loadProgress->cancel();
            emit m_loadProgress->canceled();
        }
        event->ignore();
        return;
    }
    // Closing the workspace hides its session. Application shutdown uses the
    // explicit confirmSaved / closeAfterApproval chain.
    event->accept();
}

const PointCloudCuboid* PointCloudWindow::selectedCuboid() const {
    for (const auto& box : m_document.frame().cuboids)
        if (box.id == m_selectedCuboid) return &box;
    return nullptr;
}

void PointCloudWindow::commitCuboid(const PointCloudCuboid& box) {
    QString error;
    if (m_document.setCuboid(box, &error))
        m_selectedCuboid = box.id;
    else if (!error.isEmpty())
        QMessageBox::warning(this, windowTitle(), error);
    refresh();
}
void PointCloudWindow::previewCuboid(const PointCloudCuboid* box,
                                     PointCloudCuboidView* source) {
    // Only a small value object changes; all views continue to borrow the
    // immutable point frame. The document/undo stack changes on commit only.
    m_view->setEditPreview(box);
    if (m_cameraPanel) m_cameraPanel->setEditPreview(box);
    for (auto* view : m_orthographic) view->setEditPreview(box, view != source);
}

void PointCloudWindow::setupCuboids(QSplitter* workspace) {
    workspace->setStretchFactor(0, 1);
    workspace->setStretchFactor(1, 0);
    auto* views = new QSplitter(Qt::Horizontal, workspace);
    views->setObjectName(QStringLiteral("PointCloudOrthographicViews"));
    views->setChildrenCollapsible(false);
    m_cuboidViews = views;
    for (const auto& spec : {std::pair<int, int>{0, 1}, {0, 2}, {1, 2}}) {
        const QString name = spec.second == 1  ? tr("Top")
                             : spec.first == 0 ? tr("Side")
                                               : tr("Front");
        auto* view =
                new PointCloudCuboidView(spec.first, spec.second, name, views);
        view->setObjectName(QStringLiteral("CuboidView_%1_%2")
                                    .arg(spec.first)
                                    .arg(spec.second));
        view->setMinimumSize(160, 140);
        view->onExpandRequested = [this, view]() {
            toggleExpandedCuboidView(view);
        };
        view->onEdited = [this](const PointCloudCuboid& box) {
            commitCuboid(box);
        };
        view->onEditPreview = [this, view](const PointCloudCuboid* box) {
            previewCuboid(box, view);
        };
        view->onCancelled = [this]() { cancelCreation(); };
        view->onCreated = [this](const CuboidVector& center,
                                 const CuboidVector& size) {
            PointCloudCuboid box;
            box.id = m_document.nextCuboidId();
            box.classId = currentSemantic();
            box.center = center;
            box.size = size;
            if (box.classId == 0) {
                statusBar()->showMessage(
                        tr("Select a nonzero class before drawing a cuboid."),
                        12000);
                return;
            }
            m_drawAction->setChecked(false);
            commitCuboid(box);
        };
        m_orthographic.append(view);
        views->addWidget(view);
    }
    m_view->onCuboidCreated = m_orthographic.first()->onCreated;
    m_view->onCuboidEdited = [this](const PointCloudCuboid& box) {
        commitCuboid(box);
    };
    m_view->onCreationCancelled = [this]() { cancelCreation(); };
    workspace->addWidget(views);
    workspace->setSizes(QList<int>{600, 0});
    views->hide();

    // Every view and the object list shares the cuboid shortcuts.
    m_drawAction = new QAction(tr("Draw cuboid (N)"), this);
    m_drawAction->setObjectName(QStringLiteral("CuboidDraw"));
    m_drawAction->setIcon(themedIcon(this, "draw-cuboid"));
    m_drawAction->setCheckable(true);
    m_drawAction->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    m_drawAction->setShortcut(QKeySequence(Qt::Key_N));
    connect(m_drawAction, &QAction::triggered, this,
            &PointCloudWindow::startCreation);
    m_drawButton =
            pointCloudToolButton(m_drawAction, m_toolLayout->parentWidget());
    m_toolLayout->insertWidget(3, m_drawButton);
    QVector<QWidget*> shortcuts{m_view};
    for (auto* view : m_orthographic) {
        shortcuts.append(view);
        view->addAction(m_drawAction);
        view->addAction(m_undoAction);
        view->addAction(m_redoAction);
        for (QAction* action : m_cameraMoveActions) view->addAction(action);
    }
    m_cropDepthAction = new QAction(tr("Crop depth to selected cuboid"), this);
    m_cropDepthAction->setObjectName(QStringLiteral("PointCloudCropDepth"));
    m_cropDepthAction->setCheckable(true);
    m_cropDepthAction->setChecked(true);
    m_cuboidList->addAction(m_cropDepthAction);
    connect(m_cropDepthAction, &QAction::toggled, this,
            &PointCloudWindow::setCuboidDepthCropEnabled);
    auto* separator = new QAction(this);
    separator->setSeparator(true);
    m_cuboidList->addAction(separator);
    const auto cuboidAction = [this, &shortcuts](
                                      const QString& title, const char* name,
                                      const char* key,
                                      std::function<void()> callback) {
        auto* action = new QAction(title, this);
        action->setObjectName(QString::fromLatin1(name));
        action->setShortcutContext(Qt::WidgetWithChildrenShortcut);
        if (*key) action->setShortcut(QKeySequence(QString::fromLatin1(key)));
        connect(action, &QAction::triggered, this,
                [callback]() { callback(); });
        m_cuboidActions.append(action);
        for (QWidget* widget : shortcuts) widget->addAction(action);
        m_cuboidList->addAction(action);
    };
    cuboidAction(tr("Edit object"), "CuboidProperties", "",
                 [this]() { editCuboidProperties(); });
    cuboidAction(tr("Focus"), "CuboidFocus", "G", [this]() {
        if (const auto* box = selectedCuboid()) m_view->focusCuboid(*box);
        for (auto* view : m_orthographic) view->focusCuboid(true);
    });
    cuboidAction(tr("Fit to points"), "CuboidFit", "", [this]() {
        const auto* box = selectedCuboid();
        if (!box || box->locked) return;
        PointCloudCuboid fitted;
        QString error;
        if (box->fitted(m_document.frame().points, &fitted, &error))
            commitCuboid(fitted);
        else
            statusBar()->showMessage(error, 4000);
    });
    cuboidAction(tr("Create box from current instance"), "CuboidFromInstance",
                 "", [this]() { createCuboidFromInstance(); });
    cuboidAction(tr("Duplicate"), "CuboidDuplicate", "Ctrl+D", [this]() {
        const auto* current = selectedCuboid();
        if (!current) return;
        auto box = *current;
        box.id = m_document.nextCuboidId();
        box.locked = false;
        const auto offset = cuboidTransform(cuboidRotationMatrix(box.rotation),
                                            {{0.5, 0, 0}});
        for (int i = 0; i < 3; ++i) box.center[i] += offset[i];
        commitCuboid(box);
    });
    cuboidAction(tr("Delete"), "CuboidDelete", "Delete",
                 [this]() { deleteCuboid(m_selectedCuboid); });
    cuboidAction(tr("Copy"), "CuboidCopy", "Ctrl+C", [this]() {
        if (const auto* box = selectedCuboid()) {
            m_cuboidClipboard = *box;
            m_hasCuboidClipboard = true;
            refreshCuboids();
        }
    });
    cuboidAction(tr("Paste"), "CuboidPaste", "Ctrl+V", [this]() {
        if (!m_hasCuboidClipboard || m_document.frame().path.isEmpty()) return;
        auto box = m_cuboidClipboard;
        box.id = m_document.nextCuboidId();
        box.locked = false;
        commitCuboid(box);
    });
    connect(m_cuboidList, &QListWidget::currentItemChanged, this,
            [this](QListWidgetItem* item, QListWidgetItem*) {
                selectCuboid(item ? item->data(Qt::UserRole).toInt() : 0);
            });
    // Upstream: a double click focuses the object; the context menu edits it.
    connect(m_cuboidList, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem*) {
                if (const auto* box = selectedCuboid())
                    m_view->focusCuboid(*box);
                for (auto* view : m_orthographic) view->focusCuboid(true);
            });
    m_view->onCuboidSelected = [this](int id) { selectCuboid(id); };
}

void PointCloudWindow::selectCuboid(int id) {
    const bool changed = m_selectedCuboid != id;
    m_selectedCuboid = id;
    refreshCuboids(changed);
}

void PointCloudWindow::refreshCuboids(bool animate) {
    if (!m_cuboidList || !m_cropDepthAction) return;
    previewCuboid(nullptr);
    const QSignalBlocker blocker(m_cuboidList);
    m_cuboidList->clear();
    if (!selectedCuboid()) m_selectedCuboid = 0;
    const auto& names =
            m_detectionClassesActive ? m_classNames : m_otherClassNames;
    for (const auto& box : m_document.frame().cuboids) {
        const QString name = names.value(quint16(box.classId),
                                         tr("Class %1").arg(box.classId));
        auto* item = new QListWidgetItem(
                QStringLiteral("#%1 \u00b7 %2").arg(box.id).arg(name),
                m_cuboidList);
        item->setData(Qt::UserRole, box.id);
        item->setData(Qt::UserRole + 1, int(box.classId));
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(m_view->hiddenCuboids.contains(box.id)
                                    ? Qt::Unchecked
                                    : Qt::Checked);
        item->setData(PointCloudListWidget::LockedRole, box.locked);
        item->setData(PointCloudListWidget::RemovableRole, !box.locked);
        if (box.id == m_selectedCuboid) m_cuboidList->setCurrentItem(item);
    }
    for (auto* view : m_orthographic) {
        view->setDocument(&m_document, m_selectedCuboid, animate);
        view->setVisiblePointIndices(&m_view->visibleIndices());
        view->setPointColorProvider(
                [this](int index) { return m_view->pointColorAt(index); });
        view->setPointSize(m_pointSize);
        view->setDepthCropEnabled(m_cropDepthAction->isChecked());
    }
    const bool enabled =
            m_tabs->currentIndex() == 0 && !m_document.frame().path.isEmpty();
    const bool selected = selectedCuboid() != nullptr;
    for (auto* action : m_cuboidActions) {
        bool ready = selected;
        if (action->objectName() == "CuboidPaste")
            ready = m_hasCuboidClipboard;
        else if (action->objectName() == "CuboidFromInstance")
            ready = currentInstanceKey().first != 0;
        action->setEnabled(enabled && ready);
    }
    m_view->selectedCuboid = m_selectedCuboid;
    m_view->update();
    updateCamera();
}

void PointCloudWindow::createCuboidFromInstance() {
    const auto key = currentInstanceKey();
    if (!key.first || m_document.frame().path.isEmpty()) return;
    const auto& frame = m_document.frame();
    CuboidVector low, high;
    low.fill(std::numeric_limits<double>::infinity());
    high.fill(-std::numeric_limits<double>::infinity());
    for (int i = 0; i < frame.labels.size(); ++i) {
        const quint32 label = frame.labels[i];
        if (quint16(label & 0xffffu) != key.first ||
            quint16(label >> 16) != key.second)
            continue;
        const QVector4D point = frame.points[i];
        for (int axis = 0; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], double(point[axis]));
            high[axis] = std::max(high[axis], double(point[axis]));
        }
    }
    // Nothing left to enclose, as after an undo removed the instance.
    if (!(low[0] <= high[0])) return;
    PointCloudCuboid box;
    box.id = m_document.nextCuboidId();
    box.classId = key.first;
    for (int axis = 0; axis < 3; ++axis) {
        box.center[axis] = (low[axis] + high[axis]) / 2;
        box.size[axis] = std::max(kCuboidMinimumSize, high[axis] - low[axis]);
    }
    commitCuboid(box);
    m_view->focusCuboid(box);
    for (auto* view : m_orthographic) view->focusCuboid(true);
}

void PointCloudWindow::setCuboidDepthCropEnabled(bool enabled) {
    for (auto* view : m_orthographic) view->setDepthCropEnabled(enabled);
}

void PointCloudWindow::setPointCloudPointSize(int size) {
    m_pointSize = qBound(1, size, 10);
    QSettings(QStringLiteral("anylabeling"), QStringLiteral("pointcloud"))
            .setValue(QStringLiteral("point_size"), m_pointSize);
    m_view->setPointSize(m_pointSize);
    for (auto* view : m_orthographic) view->setPointSize(m_pointSize);
}

void PointCloudWindow::toggleExpandedCuboidView(PointCloudCuboidView* view) {
    auto* splitter = qobject_cast<QSplitter*>(m_cuboidViews);
    if (!splitter || !view) return;
    cancelCreation();
    // Upstream toggle_expanded_view keeps the main viewport visible: only the
    // other orthographic members are hidden, and their sizes come back.
    if (m_expandedCuboidView) {
        auto* previous = m_expandedCuboidView;
        m_expandedCuboidView = nullptr;
        previous->setExpanded(false);
        for (auto* member : m_orthographic) member->show();
        if (!m_savedCuboidViewSizes.isEmpty())
            splitter->setSizes(m_savedCuboidViewSizes);
        m_savedCuboidViewSizes.clear();
        if (previous == view) {
            view->setFocus();
            return;
        }
    }
    m_savedCuboidViewSizes = splitter->sizes();
    m_expandedCuboidView = view;
    for (auto* member : m_orthographic) member->setVisible(member == view);
    view->setExpanded(true);
    view->setFocus();
}

void PointCloudWindow::editCuboidProperties() {
    const auto* box = selectedCuboid();
    if (!box) return;
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("CuboidPropertiesDialog"));
    dialog.setWindowTitle(tr("Edit object"));
    auto* form = new QFormLayout(&dialog);
    auto* classes = new QComboBox(&dialog);
    for (auto it = m_classNames.cbegin(); it != m_classNames.cend(); ++it)
        if (it.key()) classes->addItem(it.value(), it.key());
    if (classes->findData(box->classId) < 0)
        classes->addItem(tr("Class %1").arg(box->classId), box->classId);
    classes->setCurrentIndex(classes->findData(box->classId));
    classes->setEnabled(!box->locked);
    form->addRow(tr("Object class"), classes);
    connect(classes, QOverload<int>::of(&QComboBox::activated), &dialog,
            [this, classes](int) {
                if (const auto* current = selectedCuboid()) {
                    auto edited = *current;
                    edited.classId = classes->currentData().toInt();
                    commitCuboid(edited);
                }
            });
    QVector<QDoubleSpinBox*> fields;
    const QStringList names{QStringLiteral("center"), QStringLiteral("size"),
                            QStringLiteral("rotation")};
    const QStringList titles{tr("Center"), tr("Size"), tr("Rotation (deg)")};
    for (int row = 0; row < 3; ++row) {
        auto* container = new QWidget(&dialog);
        auto* line = new QHBoxLayout(container);
        line->setContentsMargins(0, 0, 0, 0);
        for (int axis = 0; axis < 3; ++axis) {
            auto* field = new QDoubleSpinBox(container);
            field->setObjectName(
                    QStringLiteral("Cuboid_%1_%2").arg(names[row]).arg(axis));
            field->setDecimals(3);
            field->setRange(row == 1 ? 0.01 : -1e9, 1e9);
            field->setSingleStep(row == 2 ? 1 : 0.1);
            field->setKeyboardTracking(false);
            field->setValue(row == 0   ? box->center[axis]
                            : row == 1 ? box->size[axis]
                                       : box->rotation[axis] * 180 /
                                                 3.141592653589793);
            field->setEnabled(!box->locked);
            fields.append(field);
            line->addWidget(field);
            connect(field, &QDoubleSpinBox::editingFinished, &dialog,
                    [this, field, row, axis]() {
                        if (const auto* current = selectedCuboid()) {
                            if (current->locked) return;
                            auto edited = *current;
                            auto& values = row == 0   ? edited.center
                                           : row == 1 ? edited.size
                                                      : edited.rotation;
                            const double value =
                                    field->value() *
                                    (row == 2 ? 3.141592653589793 / 180 : 1);
                            if (std::abs(values[axis] - value) >
                                0.00051 * (row == 2 ? 3.141592653589793 / 180
                                                    : 1)) {
                                values[axis] = value;
                                commitCuboid(edited);
                            }
                        }
                    });
        }
        form->addRow(titles[row], container);
    }
    auto* occluded = new QCheckBox(tr("Occluded"), &dialog);
    occluded->setChecked(box->occluded);
    occluded->setEnabled(!box->locked);
    auto* locked = new QCheckBox(tr("Locked"), &dialog);
    locked->setChecked(box->locked);
    form->addRow(occluded);
    form->addRow(locked);
    connect(occluded, &QCheckBox::toggled, &dialog, [this](bool value) {
        if (const auto* current = selectedCuboid()) {
            auto edited = *current;
            edited.occluded = value;
            commitCuboid(edited);
        }
    });
    connect(locked, &QCheckBox::toggled, &dialog,
            [this, fields, classes, occluded](bool value) {
                if (const auto* current = selectedCuboid()) {
                    auto edited = *current;
                    edited.locked = value;
                    commitCuboid(edited);
                }
                for (auto* f : fields) f->setEnabled(!value);
                classes->setEnabled(!value);
                occluded->setEnabled(!value);
            });
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok, &dialog);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    form->addRow(buttons);
    dialog.exec();
}

bool PointCloudWindow::saveAnnotations(const QString& labelPath,
                                       bool onlyChanged,
                                       bool overwriteConfirmed) {
    const QString boxesPath = pointCloudCuboidPath(labelPath);
    const auto& frame = m_document.frame();
    const bool saveBoxes = m_document.cuboidsDirty() || frame.cuboidExists ||
                           !frame.cuboids.isEmpty();
    // Each successful write updates only its own baseline. A later failure
    // keeps the remaining dirty state, so retry/close cannot lose annotations.
    const bool saveLabels = m_document.labelsDirty() ||
                            (!onlyChanged && (frame.labelExists || !saveBoxes));
    // Upstream _save_labels: an existing file that is not the frame's own
    // current label asks before it is replaced.
    if (saveLabels && !overwriteConfirmed && QFileInfo::exists(labelPath) &&
        (labelPath != frame.labelPath || !frame.labelExists) &&
        QMessageBox::question(
                this, tr("Point Cloud"),
                tr("Replace the existing label file at %1?").arg(labelPath),
                QMessageBox::Ok | QMessageBox::Cancel,
                QMessageBox::Cancel) != QMessageBox::Ok)
        return false;
    if (saveBoxes && QFileInfo::exists(boxesPath) &&
        (boxesPath != frame.cuboidPath || !frame.cuboidExists) &&
        QMessageBox::question(
                this, tr("Point Cloud"),
                tr("Replace the existing cuboid file at %1?").arg(boxesPath),
                QMessageBox::Ok | QMessageBox::Cancel,
                QMessageBox::Cancel) != QMessageBox::Ok)
        return false;
    QString error;
    if (saveLabels) {
        if (!savePointCloudLabels(frame, &error, labelPath)) {
            QMessageBox::warning(this, windowTitle(),
                                 tr("Could not save labels to %1: %2")
                                         .arg(labelPath, error));
            return false;
        }
        m_document.setLabelPath(labelPath);
        m_document.markSaved();
    }
    if (saveBoxes) {
        if (!savePointCloudCuboids(boxesPath, frame.path, frame.cuboids,
                                   &error)) {
            // Upstream _save_cuboids reports the destination with the error.
            QMessageBox::warning(this, windowTitle(),
                                 tr("Could not save cuboids to %1: %2")
                                         .arg(boxesPath, error));
            return false;
        }
        m_document.markCuboidsSaved(boxesPath);
    }
    // A detection-only Save As changes the next save destination even when
    // there is no semantic .label file to write.
    if (!saveLabels)
        m_document.setLabelPath(labelPath, QFileInfo::exists(labelPath));
    // Upstream binds the frame to the path it was saved to.
    m_labelOverrides.insert(frame.path, labelPath);
    refresh();
    if (saveLabels)
        statusBar()->showMessage(tr("Saved %1 labels to %2.")
                                         .arg(frame.labels.size())
                                         .arg(labelPath),
                                 12000);
    if (saveBoxes)
        statusBar()->showMessage(tr("Saved %1 cuboids to %2.")
                                         .arg(frame.cuboids.size())
                                         .arg(boxesPath),
                                 12000);
    return true;
}

bool PointCloudWindow::datasetFrames(
        QVector<PointCloudFrame>* frames,
        QString* error,
        const std::function<bool(int, int)>& callback) const {
    if (error) error->clear();
    if (m_files.isEmpty())
        return windowFailure(error, tr("Open a point-cloud sequence first"));
    frames->clear();
    for (int index = 0; index < m_files.size(); ++index) {
        if (callback && !callback(index, m_files.size() * 2))
            return windowFailure(
                    error, tr("Point-cloud dataset operation cancelled."));
        PointCloudFrame frame;
        // Upstream export/import read every frame through _frame_label_path,
        // with the output-directory fallback of _request_frame.
        const QString labelPath = frameLabelPath(m_files.at(index));
        if (m_files.at(index) == m_document.frame().path)
            frame = m_document.frame();
        else if (!loadPointCloudFrame(
                         m_files.at(index), &frame, error, labelPath, {},
                         outputLabelAbsent(m_files.at(index), labelPath,
                                           m_outputDirectory)))
            return false;
        frames->append(frame);
    }
    return true;
}

QByteArray PointCloudWindow::datasetSnapshot() const {
    QJsonArray boxes;
    for (const auto& box : m_document.frame().cuboids)
        boxes.append(box.toJson());
    const auto detection =
            m_detectionClassesActive
                    ? pointCloudClassSection(m_classNames, m_classColors)
                    : pointCloudClassSection(m_otherClassNames,
                                             m_otherClassColors);
    const auto segmentation =
            m_detectionClassesActive
                    ? pointCloudClassSection(m_otherClassNames,
                                             m_otherClassColors)
                    : pointCloudClassSection(m_classNames, m_classColors);
    const QJsonObject state{
            {QStringLiteral("path"), m_document.frame().path},
            {QStringLiteral("label_path"), m_document.frame().labelPath},
            {QStringLiteral("files"), QJsonArray::fromStringList(m_files)},
            {QStringLiteral("output"), m_outputDirectory},
            {QStringLiteral("cuboids"), boxes},
            {QStringLiteral("detection"), detection},
            {QStringLiteral("segmentation"), segmentation}};
    return QCryptographicHash::hash(
            QJsonDocument(state).toJson(QJsonDocument::Compact),
            QCryptographicHash::Sha256);
}

bool PointCloudWindow::exportDataset(
        const QString& path,
        const QString& format,
        bool includePointCloud,
        const std::function<bool(int, int)>& callback,
        QString* error) const {
    PointCloudDatasetExportOptions options;
    options.outputPath = path;
    options.format = format;
    options.includePointCloud = includePointCloud;
    if (!datasetFrames(&options.frames, error, callback)) return false;
    const auto& names =
            m_detectionClassesActive ? m_classNames : m_otherClassNames;
    const auto& colors =
            m_detectionClassesActive ? m_classColors : m_otherClassColors;
    for (auto it = names.cbegin(); it != names.cend(); ++it)
        options.classNames.insert(it.key(), it.value());
    for (auto it = colors.cbegin(); it != colors.cend(); ++it)
        options.classColors.insert(it.key(), it.value());
    return exportPointCloudDataset(
            options,
            [&](int current, int total) {
                return !callback || callback(options.frames.size() + current,
                                             options.frames.size() + total);
            },
            error);
}

bool PointCloudWindow::prepareDatasetImport(
        const QString& path,
        const QString& format,
        const QString& configPath,
        PointCloudDatasetImportPlan* plan,
        const std::function<bool(int, int)>& callback,
        QString* error) const {
    if (!plan || configPath.isEmpty())
        return windowFailure(error,
                             tr("Select a class configuration for the import"));
    const QByteArray snapshot = datasetSnapshot();
    QVector<PointCloudFrame> frames;
    if (!datasetFrames(&frames, error, callback)) return false;
    QVector<PointCloudDatasetImportTarget> targets;
    for (const auto& frame : frames)
        targets.append({frame.path, frame.labelPath,
                        pointCloudCuboidPath(frame.labelPath), frame.cuboids,
                        true});
    const auto detection =
            m_detectionClassesActive
                    ? datasetClasses(m_classNames, m_classColors)
                    : datasetClasses(m_otherClassNames, m_otherClassColors);
    const auto segmentation =
            m_detectionClassesActive
                    ? datasetClasses(m_otherClassNames, m_otherClassColors)
                    : datasetClasses(m_classNames, m_classColors);
    if (!preparePointCloudDatasetImport(
                path, format, targets, detection, configPath, plan,
                [&](int current, int total) {
                    return !callback || callback(frames.size() + current,
                                                 frames.size() + total);
                },
                error, &segmentation))
        return false;
    if (snapshot != datasetSnapshot())
        return windowFailure(
                error,
                tr("The point-cloud workspace changed during import preview"));
    plan->consumerState = snapshot;
    return true;
}

bool PointCloudWindow::applyDatasetImport(
        const PointCloudDatasetImportPlan& plan,
        const std::function<bool(int, int)>& callback,
        QString* error) {
    if (m_loading)
        return windowFailure(error,
                             tr("Wait for point-cloud loading to finish"));
    if (plan.consumerState.isEmpty() || plan.consumerState != datasetSnapshot())
        return windowFailure(
                error,
                tr("The point-cloud workspace changed after import preview"));
    PointCloudDocument validation;
    for (const auto& target : plan.targets)
        if (!m_files.contains(target.path) ||
            !validation.replaceCuboids(target.cuboids, error))
            return windowFailure(
                    error,
                    tr("Import plan does not match this point-cloud sequence"));
    bool workspaceChanged = false;
    const auto guardedProgress = [&](int current, int total) {
        if (plan.consumerState != datasetSnapshot()) workspaceChanged = true;
        if (workspaceChanged) return false;
        const bool proceed = !callback || callback(current, total);
        if (plan.consumerState != datasetSnapshot()) workspaceChanged = true;
        return proceed && !workspaceChanged;
    };
    if (!applyPointCloudDatasetImport(plan, guardedProgress, error)) {
        if (workspaceChanged)
            return windowFailure(
                    error,
                    tr("The point-cloud workspace changed during import"));
        return false;
    }
    for (const auto& target : plan.targets) {
        if (target.path != m_document.frame().path) continue;
        m_document.replaceCuboids(target.cuboids);
        m_document.markCuboidsSaved(target.cuboidPath);
        m_document.setLabelPath(target.labelPath,
                                QFileInfo::exists(target.labelPath));
    }
    auto& names = m_detectionClassesActive ? m_classNames : m_otherClassNames;
    auto& colors =
            m_detectionClassesActive ? m_classColors : m_otherClassColors;
    names.clear();
    colors.clear();
    for (const auto& entry : plan.classes) {
        names.insert(quint16(entry.id), entry.name);
        colors.insert(quint16(entry.id), entry.color);
    }
    for (const auto& change : plan.changes) {
        const auto object = QJsonDocument::fromJson(change.after).object();
        if (object.contains(QStringLiteral("detection")) &&
            object.contains(QStringLiteral("segmentation")))
            m_classConfigPath = change.path;
    }
    m_savedClasses = classDefinitions();
    refresh();
    updateCamera();
    return true;
}

void PointCloudWindow::datasetDialog(bool importing) {
    if (m_files.isEmpty()) {
        QMessageBox::warning(this, windowTitle(),
                             tr("Open a point-cloud sequence first"));
        return;
    }
    m_autosave.stop();
    cancelCreation();
    struct Resume {
        PointCloudWindow* window;
        ~Resume() { window->scheduleAutosave(); }
    } resume{this};
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("PointCloudDatasetDialog"));
    dialog.setWindowTitle(importing ? tr("Import 3D cuboids")
                                    : tr("Export 3D cuboids"));
    dialog.setMinimumWidth(560);
    auto* form = new QFormLayout(&dialog);
    auto* format = new QComboBox(&dialog);
    format->setObjectName(QStringLiteral("PointCloudDatasetFormat"));
    format->addItem(QStringLiteral("Datumaro 3D"), QStringLiteral("datumaro"));
    format->addItem(QStringLiteral("KITTI Raw"), QStringLiteral("kitti_raw"));
    format->addItem(QStringLiteral("Sly Point Cloud"),
                    QStringLiteral("sly_pointcloud"));
    form->addRow(tr("Format"), format);
    auto* path = new QLineEdit(&dialog);
    path->setObjectName(QStringLiteral("PointCloudDatasetPath"));
    auto* browse = new QPushButton(tr("Browse"), &dialog);
    auto* pathRow = new QWidget(&dialog);
    auto* pathLayout = new QHBoxLayout(pathRow);
    pathLayout->setContentsMargins(0, 0, 0, 0);
    pathLayout->addWidget(path, 1);
    pathLayout->addWidget(browse);
    form->addRow(tr("ZIP archive"), pathRow);
    connect(browse, &QPushButton::clicked, &dialog, [&, importing] {
        const QString selected =
                importing
                        ? QFileDialog::getOpenFileName(
                                  &dialog, tr("Import point-cloud dataset"),
                                  path->text(), tr("ZIP archive (*.zip)"),
                                  nullptr,
                                  QFileDialog::DontUseNativeDialog |
                                          QFileDialog::
                                                  DontUseCustomDirectoryIcons)
                        : QFileDialog::getSaveFileName(
                                  &dialog, tr("Export point-cloud dataset"),
                                  path->text(), tr("ZIP archive (*.zip)"),
                                  nullptr,
                                  QFileDialog::DontUseNativeDialog |
                                          QFileDialog::
                                                  DontUseCustomDirectoryIcons);
        if (!selected.isEmpty()) path->setText(selected);
    });
    auto* payload = new QCheckBox(tr("Include point-cloud files"), &dialog);
    payload->setObjectName(QStringLiteral("PointCloudDatasetPayload"));
    payload->setChecked(true);
    if (!importing) form->addRow(payload);
    auto* config = new QLineEdit(
            m_classConfigPath.isEmpty()
                    ? QFileInfo(m_document.frame().path)
                              .dir()
                              .filePath(QStringLiteral("classes.json"))
                    : m_classConfigPath,
            &dialog);
    config->setObjectName(QStringLiteral("PointCloudDatasetClasses"));
    if (importing) form->addRow(tr("Class configuration"), config);
    auto* scope = new QLabel(
            importing ? tr("Replace cuboids in matched frames. Point "
                           "segmentation and unmatched frames are preserved.")
                      : tr("Export 3D cuboids from all frames. Point "
                           "segmentation is not included."),
            &dialog);
    scope->setWordWrap(true);
    form->addRow(scope);
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    form->addRow(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, [&]() {
        if (!importing) {
            // Upstream accept(): a path without a suffix becomes a ZIP file,
            // and a path that is not a ZIP file in an existing directory
            // keeps the dialog open.
            QString archive = expandUserPath(path->text().trimmed());
            if (archive.isEmpty()) return;
            if (QFileInfo(archive).suffix().isEmpty())
                archive += QStringLiteral(".zip");
            const QFileInfo info(archive);
            if (info.suffix().compare(QStringLiteral("zip"),
                                      Qt::CaseInsensitive) != 0 ||
                !info.dir().exists() || info.isDir()) {
                QMessageBox::warning(&dialog, dialog.windowTitle(),
                                     tr("Choose a ZIP file in an existing "
                                        "directory."));
                return;
            }
            if (info.exists() &&
                QMessageBox::question(
                        &dialog, dialog.windowTitle(),
                        tr("Replace the existing archive at %1?").arg(archive),
                        QMessageBox::Yes | QMessageBox::No,
                        QMessageBox::No) != QMessageBox::Yes)
                return;
            path->setText(archive);
        }
        dialog.accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    QString error;
    bool ok = false;
    // Upstream keeps the dialog open after a failed export, so the path can
    // be corrected and the export repeated.
    for (;;) {
        if (dialog.exec() != QDialog::Accepted ||
            path->text().trimmed().isEmpty())
            return;
        const QString archivePath = path->text().trimmed();
        error.clear();
        ok = false;
        PointCloudDatasetImportPlan plan;
        {
            QProgressDialog progress(
                    importing ? tr("Reading point-cloud annotations")
                              : tr("Exporting point-cloud dataset"),
                    tr("Cancel"), 0, 100, this);
            progress.setAutoReset(false);
            progress.setAutoClose(false);
            progress.setWindowModality(Qt::WindowModal);
            progress.setMinimumDuration(0);
            const auto update = [&](int current, int total) {
                progress.setRange(0, total);
                progress.setValue(current);
                QApplication::processEvents();
                return !progress.wasCanceled();
            };
            ok = importing
                         ? prepareDatasetImport(
                                   archivePath,
                                   format->currentData().toString(),
                                   config->text().trimmed(), &plan, update,
                                   &error)
                         : exportDataset(archivePath,
                                         format->currentData().toString(),
                                         payload->isChecked(), update, &error);
        }
        if (ok && importing) {
            int objects = 0;
            for (const auto& target : plan.targets)
                objects += target.cuboids.size();
            if (QMessageBox::question(this, windowTitle(),
                                      tr("Import %1 cuboids into %2 matched "
                                         "frames, replacing %3 "
                                         "objects and adding %4 classes?")
                                              .arg(objects)
                                              .arg(plan.targets.size())
                                              .arg(plan.previousObjects)
                                              .arg(plan.newClasses),
                                      QMessageBox::Yes | QMessageBox::No,
                                      QMessageBox::No) != QMessageBox::Yes)
                return;
            QProgressDialog progress(tr("Applying point-cloud annotations"),
                                     tr("Cancel"), 0, plan.changes.size(),
                                     this);
            progress.setAutoReset(false);
            progress.setAutoClose(false);
            progress.setWindowModality(Qt::WindowModal);
            progress.setMinimumDuration(0);
            ok = applyDatasetImport(
                    plan,
                    [&](int current, int total) {
                        progress.setRange(0, total);
                        progress.setValue(current);
                        QApplication::processEvents();
                        return !progress.wasCanceled();
                    },
                    &error);
        }
        if (importing || ok ||
            error.contains(QStringLiteral("cancelled"), Qt::CaseInsensitive))
            break;
        QMessageBox::warning(this, windowTitle(), error);
    }
    if (!ok &&
        !error.contains(QStringLiteral("cancelled"), Qt::CaseInsensitive))
        QMessageBox::warning(this, windowTitle(), error);
    if (ok)
        statusBar()->showMessage(
                importing ? tr("Point-cloud annotations imported")
                          : tr("Point-cloud dataset exported"),
                5000);
}
