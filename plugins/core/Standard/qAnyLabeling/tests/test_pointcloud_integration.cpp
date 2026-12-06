// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Workspace-level integration contract of the point cloud area against
// upstream X-AnyLabeling-GGML tests/test_pointcloud/test_integration.py
// (revision 52017c62, v4.3.4). The real plugin is loaded through QPluginLoader
// and driven only through its public UI surface (object names, inline-free
// QObject lookups, QMetaObject::invokeMethod and synthesized events); no
// plugin moc symbol is linked. The cases pin the ordered, vetoable close
// chain of AnnotationWindow::closeEvent (image save -> point cloud leave
// decision -> training/video tool vetoes -> point cloud closeAfterApproval),
// the lazy/reused/minimize-restore open path, and the QPointer clear-on-destroy
// semantics. The point cloud save decision itself is owned by the dialog
// cluster (test_pointcloud_ui.cpp); here it is exercised only as a gate.

#include <ecvStdPluginInterface.h>
#include <gtest/gtest.h>

#include <QApplication>
#include <QCheckBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QPluginLoader>
#include <QPointer>
#include <QPushButton>
#include <QRadioButton>
#include <QScrollArea>
#include <QSettings>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <QToolButton>
#include <QtEndian>
#include <cstdio>
#include <cstring>
#include <functional>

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

void waitMillis(int ms) {
    QElapsedTimer time;
    time.start();
    while (time.elapsed() < ms)
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
}

bool writeFile(const QString& path, const QByteArray& bytes) {
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly)) return false;
    const bool ok = file.write(bytes) == bytes.size();
    file.close();
    return ok;
}

// A four-point BIN frame (x, y, z, intensity floats, little-endian), matching
// the cloudBytes() fixture of test_pointcloud_ui.cpp.
QByteArray cloudBytes() {
    QByteArray bytes;
    for (int index = 0; index < 4; ++index)
        for (float value : {float(index) * 8, 0.0f, 0.0f, 0.5f}) {
            quint32 bits;
            std::memcpy(&bits, &value, 4);
            char raw[4];
            qToLittleEndian<quint32>(bits, reinterpret_cast<uchar*>(raw));
            bytes.append(raw, 4);
        }
    return bytes;
}

void sendMouse(QWidget* target,
               QEvent::Type type,
               const QPointF& point,
               Qt::MouseButton button,
               Qt::MouseButtons buttons) {
    QMouseEvent event(type, point, button, buttons, Qt::NoModifier);
    QApplication::sendEvent(target, &event);
}

bool triggerText(QWidget* window, const QString& text) {
    for (auto* action : window->findChildren<QAction*>())
        if (action->isEnabled() && action->text() == text) {
            action->trigger();
            return true;
        }
    return false;
}

bool triggerObjectName(QWidget* window, const QString& name) {
    auto* action = window->findChild<QAction*>(name);
    if (!action || !action->isEnabled()) return false;
    action->trigger();
    return true;
}

QMainWindow* findWorkspace() {
    for (auto* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == QStringLiteral("qAnyLabelingWorkspace"))
            return qobject_cast<QMainWindow*>(widget);
    return nullptr;
}

// The workflow menu owns the Point Cloud launcher right after Video Classifier
// (upstream menus.workflow order; pinned by test_plugin.cpp at index 5).
QAction* pointCloudAction(QMainWindow* window) {
    auto* menu =
            window->findChild<QMenu*>(QStringLiteral("AnnotationWorkflowMenu"));
    if (!menu) return nullptr;
    for (auto* action : menu->actions())
        if (action->text() == QStringLiteral("Point Cloud")) return action;
    return nullptr;
}

QWidget* pointCloudWindow(QMainWindow* window) {
    return window->findChild<QWidget*>(QStringLiteral("pointcloudWorkspace"));
}

QWidget* videoDialog(QMainWindow* window) {
    for (auto* widget : window->findChildren<QWidget*>())
        if (widget->inherits("VideoAnnotationDialog")) return widget;
    return nullptr;
}

QWidget* trainDialog(QMainWindow* window) {
    for (auto* widget : window->findChildren<QWidget*>())
        if (widget->inherits("UltralyticsTrainDialog")) return widget;
    return nullptr;
}

// Records the title sequence of the decision boxes raised during a workspace
// close and answers each by title; Ok-only reports (autosave/save failures)
// are dismissed and recorded separately. A single polling timer reaches every
// nested modal loop the close chain spins (QuestionAnswerer pattern).
class CloseChainDriver {
public:
    explicit CloseChainDriver(QWidget* parent) {
        m_poll.setInterval(10);
        m_poll.setTimerType(Qt::PreciseTimer);
        QObject::connect(&m_poll, &QTimer::timeout, parent, [this] {
            auto* box = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget());
            if (!box) return;
            if (box->standardButtons() == QMessageBox::Ok) {
                warnings.append(box->text());
                box->button(QMessageBox::Ok)->click();
                return;
            }
            sequence.append(box->windowTitle());
            const auto answer =
                    answers.value(box->windowTitle(), QMessageBox::Cancel);
            if (auto* button = box->button(answer))
                button->click();
            else
                box->accept();
        });
    }
    void start() { m_poll.start(); }
    void stop() { m_poll.stop(); }
    QHash<QString, QMessageBox::StandardButton> answers;
    QStringList sequence;
    QStringList warnings;

private:
    QTimer m_poll;
};

// Answers every decision box with Discard (or No for a Yes/No report) so a
// reset can force-close dirty windows without blocking; Ok reports accept.
class ForceDiscard {
public:
    explicit ForceDiscard(QWidget* parent) {
        m_poll.setInterval(10);
        QObject::connect(&m_poll, &QTimer::timeout, parent, [this] {
            auto* box = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget());
            if (!box) return;
            for (auto button :
                 {QMessageBox::Discard, QMessageBox::No, QMessageBox::Ok})
                if (auto* target = box->button(button)) {
                    target->click();
                    return;
                }
            box->accept();
        });
        m_poll.start();
    }
    ~ForceDiscard() { m_poll.stop(); }

private:
    QTimer m_poll;
};

// RAII read-only folder injection (PermissionRestore pattern): a frame whose
// output folder cannot be written keeps its edits and forces the leave prompt.
class PermissionGuard {
public:
    PermissionGuard(const QString& dir, bool readOnly)
        : m_dir(dir), m_readOnly(readOnly) {
        if (!readOnly) return;
        m_original = QFile::permissions(dir);
        m_enforced = QFile::setPermissions(
                dir, m_original & ~(QFile::WriteOwner | QFile::WriteUser |
                                    QFile::WriteGroup | QFile::WriteOther));
        // root bypasses folder permissions; the caller skips when unenforced.
        if (m_enforced) {
            QFile probe(QDir(dir).filePath(QStringLiteral(".cv-write-probe")));
            m_enforced = !probe.open(QIODevice::WriteOnly);
            if (probe.isOpen()) probe.close();
            QFile::remove(probe.fileName());
        }
    }
    ~PermissionGuard() {
        if (m_readOnly && m_enforced) QFile::setPermissions(m_dir, m_original);
    }
    bool enforced() const { return !m_readOnly || m_enforced; }

private:
    QString m_dir;
    bool m_readOnly;
    bool m_enforced = false;
    QFile::Permissions m_original;
};

// ---- Create task wizard driving (object-name only; QWidget* parent) --------

QList<QLineEdit*> taskRowEdits(QDialog* dialog) {
    // Each class row pairs one spin box with one name edit; a spin box also
    // owns an internal unnamed line edit that must not be mistaken for a row.
    // Layout membership decides the count (a removed row leaves the layout at
    // once even though the widget still awaits deleteLater).
    QList<QLineEdit*> edits;
    for (auto* spin : dialog->findChildren<QSpinBox*>()) {
        QWidget* row = spin->parentWidget();
        if (!row || !row->parentWidget() || !row->parentWidget()->layout() ||
            row->parentWidget()->layout()->indexOf(row) < 0)
            continue;
        for (auto* edit : row->findChildren<QLineEdit*>())
            if (edit->parentWidget() == row) edits.append(edit);
    }
    return edits;
}

void configureTaskDialog(QDialog* dialog, const QString& directory) {
    auto* pages = dialog->findChild<QStackedWidget*>();
    auto* next = dialog->findChild<QPushButton*>(
            QStringLiteral("pointcloudConfirmButton"));
    ASSERT_TRUE(pages && next);
    dialog->findChild<QRadioButton*>(QStringLiteral("PointCloudTaskDetection"))
            ->setChecked(true);
    const QList<QLineEdit*> edits = taskRowEdits(dialog);
    ASSERT_TRUE(edits.size() == 1);
    edits.first()->setText(QStringLiteral("Vehicle"));
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 1);
    dialog->findChild<QLineEdit*>(QStringLiteral("PointCloudTaskDirectory"))
            ->setText(directory);
    next->click();
    ASSERT_TRUE(pages->currentIndex() == 2);
}

// The wizard is modal; a queued timer reacts once it appears, fills it and
// accepts the last step so the window loads the new frame.
void driveTaskDialog(QWidget* window, const QString& directory) {
    QTimer::singleShot(0, window, [window, directory] {
        auto* dialog = window->findChild<QDialog*>(
                QStringLiteral("PointCloudTaskDialog"));
        if (!dialog) return;
        configureTaskDialog(dialog, directory);
        dialog->findChild<QPushButton*>(
                      QStringLiteral("pointcloudConfirmButton"))
                ->click();
        QApplication::processEvents();
    });
}

}  // namespace

// The plugin workspace is a persistent singleton (closing hides it); the
// fixture force-closes the point cloud/tool windows and reopens a clean image
// before each case so state never leaks across the ordered close-chain tests.
class PointCloudIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
        QCoreApplication::setOrganizationName(
                QStringLiteral("ACloudViewerTests"));
        QCoreApplication::setApplicationName(
                QStringLiteral("qAnyLabelingPointCloudIntegration"));
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                           temp.path());
        ASSERT_TRUE(temp.isValid());
        cleanImage = temp.filePath(QStringLiteral("clean.png"));
        QImage image(64, 64, QImage::Format_RGB32);
        image.fill(Qt::white);
        ASSERT_TRUE(image.save(cleanImage));

        static QPluginLoader loader(QString::fromLocal8Bit(probeArgv[1]));
        auto* plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
        ASSERT_TRUE(plugin) << loader.errorString().toStdString();
        plugin->getActions().first()->trigger();
        QCoreApplication::processEvents();
        window = findWorkspace();
        ASSERT_TRUE(window);
        resetWorkspace();
    }

    void TearDown() override {
        if (!window) return;
        ForceDiscard discard(window);
        if (auto* pc = pointCloudWindow(window)) pc->close();
        if (auto* video = videoDialog(window)) video->close();
        if (auto* train = trainDialog(window)) train->close();
        QCoreApplication::processEvents();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        QCoreApplication::processEvents();
    }

    void resetWorkspace() {
        ForceDiscard discard(window);
        if (auto* pc = pointCloudWindow(window)) pc->close();
        if (auto* video = videoDialog(window)) video->close();
        if (auto* train = trainDialog(window)) train->close();
        QCoreApplication::processEvents();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        // Reopen a clean image so no dirty image task survives the last case.
        QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                  Q_ARG(QString, cleanImage));
        QCoreApplication::processEvents();
    }

    QWidget* openPointCloud() {
        auto* action = pointCloudAction(window);
        EXPECT_TRUE(action && action->isEnabled());
        if (action) action->trigger();
        QCoreApplication::processEvents();
        return pointCloudWindow(window);
    }

    // Loads a detection task through the real wizard and creates one cuboid by
    // dragging the orthographic top view, leaving the document dirty.
    bool makePointCloudDirty(const QString& dataset) {
        auto* pc = pointCloudWindow(window);
        if (!pc) return false;
        if (!QDir().mkpath(dataset)) return false;
        if (!writeFile(QDir(dataset).filePath(QStringLiteral("0000.bin")),
                       cloudBytes()))
            return false;
        driveTaskDialog(pc, dataset);
        if (!triggerText(pc, QStringLiteral("Create task"))) return false;
        auto* ortho = pc->findChild<QWidget*>(QStringLiteral("CuboidView_0_1"));
        if (!waitFor([&] { return ortho && ortho->isVisible(); })) return false;
        auto* classes =
                pc->findChild<QListWidget*>(QStringLiteral("pointcloudList"));
        if (!classes) return false;
        for (int row = 0; row < classes->count(); ++row)
            if (classes->item(row)->text().contains(QStringLiteral("Vehicle")))
                classes->setCurrentRow(row);
        if (!triggerObjectName(pc, QStringLiteral("CuboidDraw"))) return false;
        QCoreApplication::processEvents();
        const QPointF center(ortho->width() / 2.0, ortho->height() / 2.0);
        sendMouse(ortho, QEvent::MouseButtonPress, center - QPointF(35, 35),
                  Qt::LeftButton, Qt::LeftButton);
        sendMouse(ortho, QEvent::MouseMove, center + QPointF(35, 35),
                  Qt::NoButton, Qt::LeftButton);
        sendMouse(ortho, QEvent::MouseButtonRelease, center + QPointF(35, 35),
                  Qt::LeftButton, Qt::NoButton);
        auto* cuboids = pc->findChild<QListWidget*>(
                QStringLiteral("PointCloudCuboids"));
        return waitFor([&] { return cuboids && cuboids->count() == 1; });
    }

    // Loads an image carrying one rectangle sidecar shape and drags a corner
    // with the edit tool, leaving the image task dirty (title carries " *").
    bool makeImageDirty(const QString& imagePath) {
        const QString sidecar = QFileInfo(imagePath).absolutePath() +
                                QStringLiteral("/") +
                                QFileInfo(imagePath).completeBaseName() +
                                QStringLiteral(".json");
        QImage image(400, 400, QImage::Format_RGB32);
        image.fill(Qt::black);
        if (!image.save(imagePath)) return false;
        const QJsonObject shape{
                {QStringLiteral("label"), QStringLiteral("car")},
                {QStringLiteral("shape_type"), QStringLiteral("rectangle")},
                {QStringLiteral("points"),
                 QJsonArray{QJsonArray{80, 100}, QJsonArray{200, 240}}}};
        if (!writeFile(sidecar,
                       QJsonDocument(QJsonObject{{QStringLiteral("shapes"),
                                                  QJsonArray{shape}}})
                               .toJson()))
            return false;
        QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                  Q_ARG(QString, imagePath));
        QCoreApplication::processEvents();
        // auto_save defaults on (probe_config pins it checked); an edit would
        // otherwise saveDocument() immediately and clear the dirty flag, so the
        // leave decision could never observe an unsaved image. Turn it off.
        for (auto* action : window->findChildren<QAction*>())
            if (action->text() == QStringLiteral("Save Automatically") &&
                action->isChecked())
                action->trigger();
        // Match test_plugin.cpp's proven move sequence: edit tool first, then
        // Original Size so the canvas is at 1:1 and the corner drag lands.
        QAction* editTool = nullptr;
        for (auto* action : window->findChildren<QAction*>())
            if (action->data().toString() == QStringLiteral("edit"))
                editTool = action;
        if (!editTool) return false;
        editTool->trigger();
        QCoreApplication::processEvents();
        if (!triggerText(window, QStringLiteral("Original Size"))) return false;
        QCoreApplication::processEvents();
        auto* scroll = window->findChild<QScrollArea*>(
                QStringLiteral("AnnotationCanvasScrollArea"));
        if (!scroll || !scroll->widget()) return false;
        QWidget* canvas = scroll->widget();
        const QPointF origin((canvas->width() - 400) / 2.0,
                             (canvas->height() - 400) / 2.0);
        const auto mouse = [&](QEvent::Type type, const QPointF& point) {
            sendMouse(canvas, type, origin + point, Qt::LeftButton,
                      type == QEvent::MouseButtonRelease ? Qt::NoButton
                                                         : Qt::LeftButton);
        };
        mouse(QEvent::MouseButtonPress, QPointF(80, 100));
        mouse(QEvent::MouseMove, QPointF(60, 80));
        mouse(QEvent::MouseButtonRelease, QPointF(60, 80));
        QCoreApplication::processEvents();
        return window->windowTitle().contains(QStringLiteral(" *"));
    }

    QTemporaryDir temp;
    QString cleanImage;
    QMainWindow* window = nullptr;
};

// Upstream test_main_starts_with_entry_enabled_and_pointcloud_unloaded: the
// launcher is enabled and the workspace is created lazily on first trigger.
// (The workflow menu order is pinned separately by test_plugin.cpp.)
TEST_F(PointCloudIntegrationTest, EntryEnabledAndPointCloudLazy) {
    auto* action = pointCloudAction(window);
    ASSERT_TRUE(action);
    EXPECT_TRUE(action->isEnabled());
    EXPECT_FALSE(pointCloudWindow(window))
            << "point cloud workspace must not exist before the first open";
    auto* pc = openPointCloud();
    ASSERT_TRUE(pc);
    EXPECT_TRUE(pc->isVisible());
}

// Upstream test_open_without_image_reuses_and_restores_window: a second open
// reuses the same window and restores it from minimized instead of rebuilding.
TEST_F(PointCloudIntegrationTest, ReusesAndRestoresMinimizedWindow) {
    auto* first = openPointCloud();
    ASSERT_TRUE(first);
    auto* second = openPointCloud();
    EXPECT_EQ(first, second) << "the workspace must be reused, not rebuilt";
    first->showMinimized();
    QCoreApplication::processEvents();
    ASSERT_TRUE(first->isMinimized());
    auto* restored = openPointCloud();
    EXPECT_EQ(first, restored);
    EXPECT_FALSE(restored->isMinimized())
            << "a minimized workspace must be restored via showNormal";
    EXPECT_TRUE(restored->isVisible());
}

// Upstream test_destroyed_workspace_clears_session_reference: the QPointer
// auto-clears on destroy, so reopening after a close builds a fresh window.
TEST_F(PointCloudIntegrationTest, DestroyedWindowReopensFresh) {
    QPointer<QWidget> first = openPointCloud();
    ASSERT_TRUE(first);
    first->close();  // clean frame: confirmSaved passes, WA_DeleteOnClose frees
    QCoreApplication::processEvents();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QCoreApplication::processEvents();
    EXPECT_TRUE(first.isNull()) << "the original workspace must be destroyed";
    EXPECT_FALSE(pointCloudWindow(window))
            << "the destroyed workspace reference must be cleared";
    auto* second = openPointCloud();
    ASSERT_TRUE(second);
    EXPECT_TRUE(second->isVisible());
}

// Upstream test_image_cancellation_preserves_pointcloud_and_settings_session:
// cancelling the image save vetoes the whole chain before the point cloud gate.
TEST_F(PointCloudIntegrationTest, ImageCancelKeepsPointCloudAlive) {
    auto* pc = openPointCloud();
    ASSERT_TRUE(pc);
    const QString image = temp.filePath(QStringLiteral("cancel.png"));
    ASSERT_TRUE(makeImageDirty(image));
    CloseChainDriver driver(window);
    driver.answers[QStringLiteral("Unsaved annotations")] = QMessageBox::Cancel;
    driver.start();
    window->close();
    driver.stop();
    EXPECT_TRUE(driver.sequence ==
                QStringList{QStringLiteral("Unsaved annotations")})
            << driver.sequence.join('|').toStdString();
    EXPECT_TRUE(window->isVisible()) << "image cancel must veto the close";
    ASSERT_TRUE(pointCloudWindow(window));
    EXPECT_TRUE(pointCloudWindow(window)->isVisible())
            << "the point cloud gate must not run after an image cancel";
}

// Upstream test_pointcloud_cancellation_preserves_image_task: a cancelled
// point cloud leave decision vetoes the close and keeps the image task intact.
TEST_F(PointCloudIntegrationTest, PointCloudCancelKeepsImageTask) {
    auto* pc = openPointCloud();
    ASSERT_TRUE(pc);
    const QString dataset = temp.filePath(QStringLiteral("pc-cancel"));
    ASSERT_TRUE(makePointCloudDirty(dataset));
    PermissionGuard guard(dataset, true);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    CloseChainDriver driver(window);
    driver.answers[QStringLiteral("Unsaved point cloud work")] =
            QMessageBox::Cancel;
    driver.start();
    window->close();
    driver.stop();
    EXPECT_TRUE(driver.sequence.contains(
            QStringLiteral("Unsaved point cloud work")))
            << driver.sequence.join('|').toStdString();
    EXPECT_TRUE(window->isVisible())
            << "point cloud cancel must veto the close";
    ASSERT_TRUE(pointCloudWindow(window));
    EXPECT_TRUE(pointCloudWindow(window)->isVisible())
            << "closeAfterApproval must not run after a point cloud cancel";
}

// Upstream test_workspace_closes_only_after_both_tasks_approve: the image gate
// runs before the point cloud gate, and only after both approve is the point
// cloud window closed for good.
TEST_F(PointCloudIntegrationTest, ClosesAfterBothApproveInOrder) {
    auto* pc = openPointCloud();
    ASSERT_TRUE(pc);
    const QString dataset = temp.filePath(QStringLiteral("pc-approve"));
    ASSERT_TRUE(makePointCloudDirty(dataset));
    PermissionGuard guard(dataset, true);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    const QString image = temp.filePath(QStringLiteral("approve.png"));
    ASSERT_TRUE(makeImageDirty(image));
    const QString sidecar =
            QFileInfo(image).absolutePath() + QStringLiteral("/approve.json");
    CloseChainDriver driver(window);
    driver.answers[QStringLiteral("Unsaved annotations")] = QMessageBox::Save;
    driver.answers[QStringLiteral("Unsaved point cloud work")] =
            QMessageBox::Discard;
    driver.start();
    window->close();
    driver.stop();
    QCoreApplication::processEvents();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QCoreApplication::processEvents();
    EXPECT_TRUE(driver.sequence ==
                (QStringList{QStringLiteral("Unsaved annotations"),
                             QStringLiteral("Unsaved point cloud work")}))
            << driver.sequence.join('|').toStdString();
    EXPECT_FALSE(window->isVisible()) << "both approvals must allow the close";
    EXPECT_FALSE(pointCloudWindow(window))
            << "closeAfterApproval must destroy the point cloud window";
    EXPECT_TRUE(QFileInfo::exists(sidecar)) << "the image save must succeed";
}

// Upstream test_another_tool_veto_keeps_pointcloud_alive (video branch): a
// video classifier that refuses to close vetoes the chain and keeps the point
// cloud alive. The training veto occupies the same chain slot and is owned by
// the training dialog contract (test_training_dialog.cpp).
TEST_F(PointCloudIntegrationTest, VideoVetoKeepsPointCloudAlive) {
    auto* pc = openPointCloud();
    ASSERT_TRUE(pc);
    ASSERT_TRUE(triggerText(window, QStringLiteral("Video Classifier")));
    QCoreApplication::processEvents();
    auto* video = videoDialog(window);
    ASSERT_TRUE(video && video->isVisible());
    auto* add = video->findChild<QPushButton*>(QStringLiteral("VideoAddLabel"));
    ASSERT_TRUE(add);
    // addLabel() spins a modal LabelNameDialog.exec(); reach it through the
    // active modal widget (test_video_ui.cpp pattern), fill the name and
    // accept.
    QTimer::singleShot(0, video, [] {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!dialog ||
            dialog->objectName() != QStringLiteral("XvaLabelNameDialog"))
            return;
        if (auto* edit = dialog->findChild<QLineEdit*>())
            edit->setText(QStringLiteral("vehicle"));
        if (auto* ok = dialog->findChild<QPushButton*>(
                    QStringLiteral("XvaDialogPrimaryButton")))
            ok->click();
    });
    add->click();
    QCoreApplication::processEvents();
    auto* labels =
            video->findChild<QListWidget*>(QStringLiteral("VideoLabels"));
    ASSERT_TRUE(labels);
    ASSERT_TRUE(waitFor([&] { return labels->count() == 1; }))
            << "the added label must mark the video task dirty";
    CloseChainDriver driver(window);
    driver.answers[QStringLiteral("Unsaved video annotations")] =
            QMessageBox::Cancel;
    driver.start();
    window->close();
    driver.stop();
    EXPECT_TRUE(driver.sequence.contains(
            QStringLiteral("Unsaved video annotations")))
            << driver.sequence.join('|').toStdString();
    EXPECT_TRUE(window->isVisible()) << "the video veto must block the close";
    ASSERT_TRUE(pointCloudWindow(window));
    EXPECT_TRUE(pointCloudWindow(window)->isVisible())
            << "closeAfterApproval must not run after a video veto";
    ASSERT_TRUE(videoDialog(window));
    EXPECT_TRUE(videoDialog(window)->isVisible());
}

// Upstream test_failed_or_cancelled_image_save_blocks_exit: a Save that cannot
// write keeps the image dirty and blocks the exit.
TEST_F(PointCloudIntegrationTest, FailedImageSaveBlocksExit) {
    const QString folder = temp.filePath(QStringLiteral("readonly-image"));
    ASSERT_TRUE(QDir().mkpath(folder));
    const QString image = QDir(folder).filePath(QStringLiteral("blocked.png"));
    ASSERT_TRUE(makeImageDirty(image));
    PermissionGuard guard(folder, true);
    if (!guard.enforced())
        GTEST_SKIP() << "Folder permissions are not enforced";
    CloseChainDriver driver(window);
    driver.answers[QStringLiteral("Unsaved annotations")] = QMessageBox::Save;
    driver.start();
    window->close();
    driver.stop();
    EXPECT_TRUE(window->isVisible()) << "a failed save must block the exit";
    EXPECT_TRUE(window->windowTitle().contains(QStringLiteral(" *")))
            << "the image must stay dirty after a failed save";
    EXPECT_FALSE(driver.warnings.isEmpty())
            << "the failed save must report a warning";
}

// Upstream test_successful_image_save_allows_exit: a Save that writes clears
// the dirty flag and allows the exit.
TEST_F(PointCloudIntegrationTest, SuccessfulImageSaveAllowsExit) {
    const QString image = temp.filePath(QStringLiteral("saved.png"));
    ASSERT_TRUE(makeImageDirty(image));
    const QString sidecar =
            QFileInfo(image).absolutePath() + QStringLiteral("/saved.json");
    CloseChainDriver driver(window);
    driver.answers[QStringLiteral("Unsaved annotations")] = QMessageBox::Save;
    driver.start();
    window->close();
    driver.stop();
    QCoreApplication::processEvents();
    EXPECT_FALSE(window->isVisible())
            << "a successful save must allow the exit";
    EXPECT_TRUE(QFileInfo::exists(sidecar));
    EXPECT_FALSE(window->windowTitle().contains(QStringLiteral(" *")))
            << "the dirty flag must clear after a successful save";
}

int main(int argc, char** argv) {
    probeArgc = argc;
    probeArgv = argv;
    ::testing::InitGoogleTest(&argc, argv);
    static int appArgc = argc;
    static char** appArgv = argv;
    QApplication app(appArgc, appArgv);
    return RUN_ALL_TESTS();
}
