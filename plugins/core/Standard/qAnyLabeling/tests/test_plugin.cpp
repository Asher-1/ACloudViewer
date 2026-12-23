// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <QtCompat.h>
#include <Shortcuts/ecvKeySequences.h>
#include <aicore/ocr_capi.h>
#include <aicore/vision_language_capi.h>
#include <ecvModelDownloader.h>
#include <ecvStdPluginInterface.h>

#include <QAction>
#include <QApplication>
#include <QBuffer>
#include <QCheckBox>
#include <QClipboard>
#include <QColorDialog>
#include <QComboBox>
#include <QCompleter>
#include <QContextMenuEvent>
#include <QCryptographicHash>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QDragEnterEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QGridLayout>
#include <QIcon>
#include <QImage>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QKeySequence>
#include <QKeySequenceEdit>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QPixmap>
#include <QPlainTextEdit>
#include <QPluginLoader>
#include <QPointer>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSet>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QTabWidget>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTextEdit>
#include <QThread>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QTranslator>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>
#include <QWindow>
#include <QtEndian>
#include <cstdio>
#include <cstdlib>

#include "AnnotationCanvas.h"
#include "LocalChatEngine.h"
#include "ecvTestDataRepository.h"

namespace {
bool mmgdImportRoundTrip(QMainWindow* window) {
    QTemporaryDir directory;
    if (!directory.isValid()) return false;
    QDir root(directory.path());
    for (const auto* folder : {"images", "labels"})
        if (!root.mkdir(folder)) return false;
    const QString imagePath = root.filePath("images/anchor.png");
    const QString sidecarPath = root.filePath("images/anchor.json");
    const QString classesPath = root.filePath("classes.txt");
    const QString labelsPath = root.filePath("labels/anchor.json");
    QImage image(64, 48, QImage::Format_RGB32);
    image.fill(Qt::blue);
    const auto write = [](const QString& path, const QByteArray& bytes) {
        QFile file(path);
        return file.open(QIODevice::WriteOnly) &&
               file.write(bytes) == bytes.size();
    };
    const auto read = [](const QString& path) {
        QFile file(path);
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    };
    const QByteArray original = "{\"shapes\":[],\"custom\":\"keep\"}";
    const QByteArray predictions = R"({"labels":[0,1,2,0,0,99],
        "scores":[0.155,0.5,0.99,0.099,0.875,0.9],
        "bboxes":[[-1,2,30,40],[4,5,9,10],[0,0,5,5],
                  [1,1,2,2],[1,1,8,8],[1,1,2,2]]})";
    if (!image.save(imagePath) ||
        !write(classesPath, "person\nbus\nignored\n") ||
        !write(sidecarPath, original) || !write(labelsPath, predictions) ||
        !QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, imagePath)))
        return false;
    auto* action = window->findChild<QAction*>("AnnotationImportMmgd");
    if (!action || !action->isEnabled()) return false;
    // Cancel, decline replacement, invalid input and successful replacement
    // all use the shipped action and real Qt dialogs.
    for (int mode = 0; mode < 4; ++mode) {
        if (mode == 2 && !write(labelsPath, "{}")) return false;
        if (mode == 3 && !write(labelsPath, predictions)) return false;
        int stage = 0, ticks = 0;
        bool valid = true;
        QPointer<QWidget> handled;
        QTimer drive;
        drive.setInterval(10);
        QObject::connect(&drive, &QTimer::timeout, window, [&]() {
            auto* modal = QApplication::activeModalWidget();
            if (++ticks > 1500) {
                valid = false;
                if (auto* dialog = qobject_cast<QDialog*>(modal))
                    dialog->reject();
                return;
            }
            if (!modal || modal == handled) return;
            handled = modal;
            auto* dialog = qobject_cast<QDialog*>(modal);
            if (!dialog) {
                valid = false;
                return;
            }
            if (!valid) {
                dialog->reject();
                return;
            }
            if (auto* file = qobject_cast<QFileDialog*>(modal)) {
                if (stage == 0) {
                    ++stage;
                    if (mode == 0)
                        file->reject();
                    else
                        qtCompatFileDialogSelectAndAccept(file, classesPath);
                } else if (stage == 2) {
                    ++stage;
                    qtCompatFileDialogSelectAndAccept(file,
                                                      root.filePath("labels"));
                } else {
                    valid = false;
                    file->reject();
                }
            } else if (stage == 1 &&
                       dialog->objectName() == "AnnotationMmgdOptions") {
                const auto checks =
                        dialog->findChildren<QCheckBox*>("MmgdCategory");
                const auto thresholds =
                        dialog->findChildren<QDoubleSpinBox*>("MmgdThreshold");
                if (checks.size() != 3 || thresholds.size() != 3) {
                    valid = false;
                    dialog->reject();
                    return;
                }
                for (int i = 0; i < 3; ++i)
                    valid &= checks[i]->isChecked() &&
                             thresholds[i]->value() == 0.2;
                checks[2]->setChecked(false);
                thresholds[0]->setValue(0.1);
                thresholds[1]->setValue(0.5);
                ++stage;
                auto* buttons = dialog->findChild<QDialogButtonBox*>();
                if (!buttons || !valid) {
                    valid = false;
                    dialog->reject();
                } else
                    buttons->button(QDialogButtonBox::Ok)->click();
            } else if (auto* message = qobject_cast<QMessageBox*>(modal)) {
                valid &= stage == 3;
                ++stage;
                const auto answer = mode == 1   ? QMessageBox::No
                                    : mode == 2 ? QMessageBox::Ok
                                                : QMessageBox::Yes;
                auto* button = message->button(answer);
                if (!button) {
                    valid = false;
                    message->reject();
                } else
                    button->click();
            } else {
                valid = false;
                dialog->reject();
            }
        });
        drive.start();
        action->trigger();
        drive.stop();
        if (!valid || stage != (mode == 0 ? 1 : 4) ||
            (mode != 3 && read(sidecarPath) != original)) {
            std::fprintf(stderr,
                         "MMGD import failed: mode=%d stage=%d valid=%d\n",
                         mode, stage, valid);
            return false;
        }
    }
    const auto document = QJsonDocument::fromJson(read(sidecarPath)).object();
    const auto shapes = document.value("shapes").toArray();
    if (document.value("imageWidth").toInt() != 64 ||
        document.value("imageHeight").toInt() != 48 || shapes.size() != 3 ||
        shapes[0].toObject().value("score").toDouble() != 0.15 ||
        shapes[1].toObject().value("label").toString() != "bus" ||
        shapes[2].toObject().value("score").toDouble() != 0.88 ||
        read(labelsPath) != predictions)
        return false;
    const QString artifacts =
            QString::fromLocal8Bit(qgetenv("QAL_UI_ARTIFACT_DIR"));
    if (!artifacts.isEmpty()) {
        QDir output(artifacts + "/mmgd-import");
        if (!output.mkpath(".")) return false;
        for (const auto& item :
             {qMakePair(classesPath, QString("classes.txt")),
              qMakePair(labelsPath, QString("predictions.json")),
              qMakePair(imagePath, QString("anchor.png")),
              qMakePair(sidecarPath, QString("native.json"))})
            if (!QFile::copy(item.first, output.filePath(item.second)))
                return false;
    }
    std::puts(
            "MMGD file import: filtering, thresholds, cancel, rejection, "
            "malformed input and replacement PASS");
    return true;
}

bool pendingAutoLabelingRoundTrip(QMainWindow* window) {
    const auto action = [window](const char* id) -> QAction* {
        for (auto* item : window->findChildren<QAction*>())
            if (item->property("qAnyShortcutId").toString() ==
                QLatin1String(id))
                return item;
        return nullptr;
    };
    auto* finish = action("auto_labeling_finish_object");
    auto* clear = action("auto_labeling_clear");
    auto* undo = action("undo");
    auto* redo = action("redo");
    auto* save = action("save");
    auto* reuse = action("toggle_auto_use_last_label");
    if (!finish || !clear || !undo || !redo || !save || !reuse) return false;
    reuse->setChecked(false);
    QTemporaryDir directory;
    const QString imagePath = directory.filePath("pending.png");
    const QString sidecarPath = directory.filePath("pending.json");
    QImage image(64, 48, QImage::Format_RGB32);
    image.fill(Qt::blue);
    if (!directory.isValid() || !image.save(imagePath)) return false;
    QJsonArray shapes;
    for (const auto* label :
         {"retained", "AUTOLABEL_OBJECT", "AUTOLABEL_OBJECT", "AUTOLABEL_ADD",
          "AUTOLABEL_REMOVE"})
        shapes.append(QJsonObject{
                {"label", label},
                {"shape_type", "rectangle"},
                {"points", QJsonArray{QJsonArray{2, 3}, QJsonArray{20, 30}}},
                {"fixture_unknown", 42}});
    {
        QFile file(sidecarPath);
        if (!file.open(QIODevice::WriteOnly) ||
            file.write(QJsonDocument(QJsonObject{{"imagePath", "pending.png"},
                                                 {"shapes", shapes}})
                               .toJson()) <= 0)
            return false;
    }
    if (!QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, imagePath)))
        return false;
    const auto read = [&]() {
        save->trigger();
        QFile file(sidecarPath);
        if (!file.open(QIODevice::ReadOnly)) return QJsonArray();
        return QJsonDocument::fromJson(file.readAll())
                .object()
                .value("shapes")
                .toArray();
    };
    const QJsonArray original = read();
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!objects || objects->count() != 5 || original.size() != 1) return false;
    bool canceled = false;
    QTimer::singleShot(0, window, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        canceled = dialog && dialog->objectName() == "LabelDialog";
        if (dialog) dialog->reject();
    });
    finish->trigger();
    if (!canceled || read() != original || objects->count() != 5) return false;
    bool accepted = false;
    QTimer::singleShot(0, window, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!dialog || dialog->objectName() != "LabelDialog") return;
        QLineEdit* label = nullptr;
        QLineEdit* group = nullptr;
        for (auto* edit : dialog->findChildren<QLineEdit*>()) {
            if (edit->placeholderText() == "Enter object label") label = edit;
            if (edit->placeholderText() == "Group ID") group = edit;
        }
        auto* description = dialog->findChild<QTextEdit*>();
        if (!label || !group || !description) {
            dialog->reject();
            return;
        }
        label->setText("retained");
        group->setText("9");
        description->setPlainText("committed together");
        for (auto* button : dialog->findChildren<QRadioButton*>())
            if (button->text() == "Missed") button->setChecked(true);
        accepted = true;
        dialog->accept();
    });
    finish->trigger();
    const QJsonArray committed = read();
    if (!accepted || committed.size() != 3 || committed[0] != original[0])
        return false;
    for (int i = 1; i < committed.size(); ++i) {
        const auto shape = committed[i].toObject();
        if (shape["label"] != "retained" || shape["group_id"] != 9 ||
            shape["description"] != "committed together" ||
            shape["review_status"] != "missed" ||
            shape["fixture_unknown"] != 42)
            return false;
    }
    undo->trigger();
    if (read() != original || objects->count() != 5) return false;
    redo->trigger();
    if (read() != committed) return false;
    undo->trigger();
    clear->trigger();
    if (read() != original || objects->count() != 1) return false;
    undo->trigger();
    if (read() != original || objects->count() != 5) return false;
    QSettings().setValue("qAnyLabeling/autoUseLastGid", true);
    reuse->setChecked(true);
    finish->trigger();
    const QJsonArray reused = read();
    if (reused.size() != 3) return false;
    for (int i = 1; i < reused.size(); ++i) {
        const auto shape = reused[i].toObject();
        if (shape["label"] != "retained" || shape["group_id"] != 9 ||
            shape["review_status"] != "pending" ||
            !shape["description"].toString().isEmpty())
            return false;
    }
    reuse->setChecked(false);
    finish->trigger();
    if (read() != reused) return false;
    const QString cachedImage = directory.filePath("cached.png");
    const QString cachedSidecar = directory.filePath("cached.json");
    QJsonArray cachedShapes = shapes;
    for (int i = 0; i < cachedShapes.size(); ++i) {
        auto shape = cachedShapes[i].toObject();
        if (shape["label"] != "AUTOLABEL_OBJECT") continue;
        shape.insert("cache_label", "cached");
        shape.insert("cache_description", "cached description");
        cachedShapes[i] = shape;
    }
    {
        QFile file(cachedSidecar);
        if (!image.save(cachedImage) || !file.open(QIODevice::WriteOnly) ||
            file.write(QJsonDocument(QJsonObject{{"imagePath", "cached.png"},
                                                 {"shapes", cachedShapes}})
                               .toJson()) <= 0)
            return false;
    }
    if (!QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, cachedImage)))
        return false;
    finish->trigger();
    save->trigger();
    QFile cachedFile(cachedSidecar);
    if (!cachedFile.open(QIODevice::ReadOnly)) return false;
    const auto cached = QJsonDocument::fromJson(cachedFile.readAll())
                                .object()["shapes"]
                                .toArray();
    if (cached.size() != 3) return false;
    for (int i = 1; i < cached.size(); ++i) {
        const auto shape = cached[i].toObject();
        if (shape["label"] != "cached" || !shape["group_id"].isNull() ||
            shape["description"] != "cached description")
            return false;
    }
    QSettings().setValue("qAnyLabeling/autoUseLastGid", false);
    std::puts(
            "Pending auto-label finish/cancel/clear, context, undo/redo and "
            "reuse/cache: PASS");
    return true;
}

bool attributeDefaultsRoundTrip(QMainWindow* window) {
    const auto action = [window](const char* id) -> QAction* {
        for (auto* item : window->findChildren<QAction*>())
            if (item->property("qAnyShortcutId").toString() ==
                QLatin1String(id))
                return item;
        return nullptr;
    };
    auto* upload = window->findChild<QAction*>("AnnotationUploadAttributes");
    auto* finish = action("auto_labeling_finish_object");
    auto* edit = action("edit_label");
    auto* save = action("save");
    auto* undo = action("undo");
    auto* redo = action("redo");
    auto* rectangle = action("create_rectangle");
    QAction* originalSize = nullptr;
    for (auto* item : window->findChildren<QAction*>())
        if (item->text() == "Original Size") originalSize = item;
    if (!upload || !finish || !edit || !save || !undo || !redo || !rectangle ||
        !originalSize)
        return false;
    QTemporaryDir directory;
    const QString imagePath = directory.filePath("attributes.png");
    const QString sidecarPath = directory.filePath("attributes.json");
    const QString templatePath = directory.filePath("template.json");
    const auto write = [](const QString& path, const QByteArray& bytes) {
        QFile file(path);
        return file.open(QIODevice::WriteOnly) &&
               file.write(bytes) == bytes.size();
    };
    // Deliberately oppose QJsonObject's sorted order. "x" has zero similarity
    // with both labels: frozen upstream chooses the first template member.
    if (!directory.isValid() ||
        !write(templatePath,
               R"({"zebra":{"state":["new","old"],"note":"default","track":[]},"alpha":{"state":["alpha-default"]},"__widget_types__":{"zebra":{"note":"lineedit","track":"group_id"}}})"))
        return false;
    QImage image(400, 400, QImage::Format_RGB32);
    image.fill(Qt::blue);
    const QJsonObject oldAttributes{{"legacy", "keep"}, {"state", "custom"}};
    QJsonArray input;
    for (const auto* label : {"alpha", "AUTOLABEL_OBJECT", "AUTOLABEL_OBJECT"})
        input.append(QJsonObject{
                {"label", label},
                {"shape_type", "rectangle"},
                {"points", QJsonArray{QJsonArray{20, 20}, QJsonArray{60, 60}}},
                {"attributes", oldAttributes},
                {"unknown_attribute_fixture", 42}});
    if (!image.save(imagePath) ||
        !write(sidecarPath,
               QJsonDocument(QJsonObject{{"shapes", input}}).toJson()) ||
        !QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, imagePath)))
        return false;
    bool uploaded = false;
    QTimer::singleShot(0, window, [&]() {
        auto* dialog =
                qobject_cast<QFileDialog*>(QApplication::activeModalWidget());
        uploaded = dialog;
        if (dialog) qtCompatFileDialogSelectAndAccept(dialog, templatePath);
    });
    upload->trigger();
    if (!uploaded) return false;
    const auto read = [&]() {
        save->trigger();
        QFile file(sidecarPath);
        return file.open(QIODevice::ReadOnly)
                       ? QJsonDocument::fromJson(file.readAll())
                                 .object()["shapes"]
                                 .toArray()
                       : QJsonArray();
    };
    bool accepted = false;
    const auto chooseLabel = [&](const QString& text) {
        accepted = false;
        QTimer::singleShot(0, window, [&, text]() {
            auto* dialog =
                    qobject_cast<QDialog*>(QApplication::activeModalWidget());
            if (!dialog || dialog->objectName() != "LabelDialog") return;
            for (auto* line : dialog->findChildren<QLineEdit*>()) {
                if (line->placeholderText() == "Enter object label") {
                    line->setText(text);
                    accepted = true;
                }
                if (line->placeholderText() == "Group ID") line->setText("7");
            }
            dialog->accept();
        });
    };
    int warnings = 0;
    QTimer warningCloser;
    QObject::connect(&warningCloser, &QTimer::timeout, window, [&]() {
        if (auto* warning = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget())) {
            ++warnings;
            warning->accept();
        }
    });
    warningCloser.start(10);
    chooseLabel("x");
    finish->trigger();
    const QJsonObject zebraDefaults{
            {"state", "new"}, {"note", "default"}, {"track", QJsonArray{}}};
    const QJsonArray finished = read();
    if (!accepted || warnings != 1 || finished.size() != 3 ||
        finished[0].toObject()["attributes"] != oldAttributes ||
        finished[1].toObject()["label"] != "zebra" ||
        finished[1].toObject()["attributes"] != zebraDefaults ||
        finished[2].toObject()["attributes"] != oldAttributes) {
        std::fprintf(
                stderr,
                "Attribute defaults: source-ordered pending finish mismatch\n");
        return false;
    }
    undo->trigger();
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!objects || objects->count() != 3) return false;
    objects->setCurrentRow(0);
    chooseLabel("alpha");
    edit->trigger();
    if (!accepted || read().first().toObject()["attributes"] != oldAttributes)
        return false;
    chooseLabel("zebra");
    edit->trigger();
    const auto changed = read().first().toObject();
    if (!accepted || changed["label"] != "zebra" ||
        changed["attributes"] != zebraDefaults ||
        changed["unknown_attribute_fixture"] != 42)
        return false;
    undo->trigger();
    if (read().first().toObject()["attributes"] != oldAttributes) return false;
    redo->trigger();
    if (read().first().toObject() != changed) return false;
    rectangle->trigger();
    originalSize->trigger();
    QCoreApplication::processEvents();
    QWidget* canvas = nullptr;
    for (auto* widget : window->findChildren<QWidget*>())
        if (widget->inherits("AnnotationCanvas")) canvas = widget;
    if (!canvas) return false;
    const QPointF origin((canvas->width() - 400) / 2.0,
                         (canvas->height() - 400) / 2.0);
    const auto mouse = [&](QEvent::Type type, const QPointF& point) {
        QMouseEvent event(type, origin + point, Qt::LeftButton,
                          type == QEvent::MouseButtonRelease ? Qt::NoButton
                                                             : Qt::LeftButton,
                          Qt::NoModifier);
        QApplication::sendEvent(canvas, &event);
    };
    mouse(QEvent::MouseButtonPress, QPointF(150, 150));
    mouse(QEvent::MouseMove, QPointF(250, 250));
    chooseLabel("alpha");
    mouse(QEvent::MouseButtonRelease, QPointF(250, 250));
    const auto created = read();
    if (!accepted || created.size() != 2 ||
        created.last().toObject()["label"] != "alpha" ||
        created.last().toObject()["attributes"] !=
                QJsonObject{{"state", "alpha-default"}}) {
        std::fprintf(stderr,
                     "Attribute defaults: rectangle creation mismatch\n");
        return false;
    }
    std::puts(
            "Shape attribute defaults: creation, label edits, pending finish, "
            "source order and history PASS");
    return true;
}

bool batchLabelRoundTrip(QMainWindow* window) {
    QAction* edit = nullptr;
    QAction* save = nullptr;
    for (auto* action : window->findChildren<QAction*>()) {
        const auto id = action->property("qAnyShortcutId").toString();
        if (id == "edit_label") edit = action;
        if (id == "save") save = action;
    }
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!edit || !save || !objects) return false;
    QTemporaryDir directory;
    const QString imagePath = directory.filePath("batch-label.png");
    const QString sidecarPath = directory.filePath("batch-label.json");
    QImage image(128, 96, QImage::Format_RGB32);
    image.fill(Qt::blue);
    const QJsonObject customAttributes{{"state", "custom"}, {"unknown", 42}};
    QJsonArray seed;
    for (int i = 0; i < 2; ++i)
        seed.append(
                QJsonObject{{"label", i == 0 ? "zebra" : "alpha"},
                            {"shape_type", "rectangle"},
                            {"points", QJsonArray{QJsonArray{5 + i * 30, 10},
                                                  QJsonArray{25 + i * 30, 40}}},
                            {"attributes", customAttributes},
                            {"fixture_extra", i},
                            {"flags", QJsonObject{{"old", true}}}});
    QFile file(sidecarPath);
    if (!directory.isValid() || !image.save(imagePath) ||
        !file.open(QIODevice::WriteOnly) ||
        file.write(QJsonDocument(QJsonObject{{"shapes", seed}}).toJson()) <= 0)
        return false;
    file.close();
    if (!QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, imagePath)))
        return false;
    const auto read = [&]() {
        save->trigger();
        QFile saved(sidecarPath);
        return saved.open(QIODevice::ReadOnly)
                       ? QJsonDocument::fromJson(saved.readAll())
                                 .object()["shapes"]
                                 .toArray()
                       : QJsonArray();
    };
    const auto original = read();
    const auto selectBoth = [&]() {
        objects->setCurrentRow(0);
        objects->item(0)->setSelected(true);
        objects->item(1)->setSelected(true);
    };
    int warnings = 0, dialogs = 0;
    int mode = 0;
    QPointer<QWidget> handled;
    QTimer responder;
    QObject::connect(&responder, &QTimer::timeout, window, [&]() {
        auto* modal = QApplication::activeModalWidget();
        if (!modal || handled == modal) return;
        handled = modal;
        if (auto* question = qobject_cast<QMessageBox*>(modal)) {
            ++warnings;
            if (auto* button = question->button(mode == 0 ? QMessageBox::No
                                                          : QMessageBox::Yes))
                button->click();
        } else if (auto* dialog = qobject_cast<QDialog*>(modal)) {
            if (dialog->objectName() != "LabelDialog") return;
            ++dialogs;
            if (mode == 1) {
                dialog->reject();
                return;
            }
            for (auto* line : dialog->findChildren<QLineEdit*>()) {
                if (line->placeholderText() == "Enter object label")
                    line->setText("zebra");
                if (line->placeholderText() == "Group ID") line->setText("9");
            }
            auto* description = dialog->findChild<QTextEdit*>();
            if (description) description->setPlainText("batch context");
            for (auto* button : dialog->findChildren<QRadioButton*>())
                if (button->text() == "Missed") button->setChecked(true);
            dialog->accept();
        }
    });
    responder.start(10);
    selectBoth();
    edit->trigger();
    if (warnings != 1 || dialogs || read() != original) {
        std::fprintf(stderr, "Batch decline mismatch: warnings=%d dialogs=%d\n",
                     warnings, dialogs);
        return false;
    }
    mode = 1;
    selectBoth();
    edit->trigger();
    if (warnings != 2 || dialogs != 1 || read() != original) {
        std::fprintf(stderr,
                     "Batch popup cancel mismatch: warnings=%d dialogs=%d\n",
                     warnings, dialogs);
        return false;
    }
    mode = 2;
    selectBoth();
    edit->trigger();
    const auto changed = read();
    if (warnings != 2 || dialogs != 2 || changed.size() != 2) {
        std::fprintf(
                stderr,
                "Batch accept mismatch: warnings=%d dialogs=%d shapes=%d\n",
                warnings, dialogs, int(changed.size()));
        return false;
    }
    for (int i = 0; i < changed.size(); ++i) {
        const auto shape = changed[i].toObject();
        if (shape["label"] != "zebra" || shape["group_id"] != 9 ||
            shape["description"] != "batch context" ||
            shape["review_status"] != "missed" || shape["fixture_extra"] != i ||
            shape["points"] != original[i].toObject()["points"])
            return false;
    }
    if (changed[0].toObject()["attributes"] != customAttributes ||
        changed[1].toObject()["attributes"] !=
                QJsonObject{{"state", "new"},
                            {"note", "default"},
                            {"track", QJsonArray{}}})
        return false;
    selectBoth();
    edit->trigger();
    if (warnings != 2 || dialogs != 3 || read() != changed) return false;
    std::puts(
            "Batch label edit: warning, cancel, context, attributes and "
            "unknown fields PASS");
    return true;
}

bool reviewStatusRoundTrip(QMainWindow* window) {
    const auto action = [window](const char* id) -> QAction* {
        for (auto* item : window->findChildren<QAction*>())
            if (item->property("qAnyShortcutId").toString() ==
                QLatin1String(id))
                return item;
        return nullptr;
    };
    QTemporaryDir directory;
    if (!directory.isValid()) return false;
    const auto imagePath = directory.filePath("a.png");
    const auto sidecarPath = directory.filePath("a.json");
    QImage image(64, 48, QImage::Format_RGB32);
    image.fill(Qt::blue);
    for (const auto& name : {"a.png", "b.png", "c.png", "d.png"})
        if (!image.save(directory.filePath(name))) return false;
    const auto write = [](const QString& path, const QJsonValue& status) {
        QFile file(path);
        const auto bytes = QJsonDocument(QJsonObject{{"checked", status},
                                                     {"shapes", QJsonArray()},
                                                     {"custom", "preserve"}})
                                   .toJson();
        return file.open(QIODevice::WriteOnly) &&
               file.write(bytes) == bytes.size();
    };
    const auto read = [](const QString& path) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) return QJsonObject();
        return QJsonDocument::fromJson(file.readAll()).object();
    };
    if (!write(sidecarPath, "failed") ||
        !write(directory.filePath("b.json"), true) ||
        !write(directory.filePath("c.json"), "failed"))
        return false;
    if (!QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, imagePath)))
        return false;
    auto* save = action("save");
    if (!save || !save->isEnabled()) return false;
    save->trigger();
    if (read(sidecarPath).value("checked") != QJsonValue("failed")) {
        std::fprintf(stderr,
                     "Review regression: save changed failed into a boolean\n");
        return false;
    }
    auto* passed = action("toggle_annotation_checked");
    auto* failed = action("fail_annotation_checked");
    auto* cleared = action("clear_annotation_checked");
    auto* next = action("open_next_unchecked");
    auto* files = window->findChild<QListWidget*>("AnnotationFiles");
    if (!passed || !failed || !cleared || !next || !files) return false;
    const QList<QPair<QAction*, QJsonValue>> transitions = {
            {passed, true}, {failed, "failed"}, {cleared, false}};
    for (const auto& transition : transitions) {
        transition.first->trigger();
        const auto json = read(sidecarPath);
        // Upstream _window_title carries the review state as a [marker].
        const QString marker =
                transition.second == QJsonValue(true)
                        ? QStringLiteral("[Check Passed]")
                : transition.second == QJsonValue(QStringLiteral("failed"))
                        ? QStringLiteral("[Check Failed]")
                        : QStringLiteral("[Unchecked]");
        if (json.value("checked") != transition.second ||
            json.value("custom") != QJsonValue("preserve") ||
            window->windowTitle().endsWith(" *") ||
            !window->windowTitle().contains(marker)) {
            std::fprintf(stderr,
                         "Review regression: status action did not save "
                         "atomically\n");
            return false;
        }
        QMetaObject::invokeMethod(window, "openImage",
                                  Q_ARG(QString, imagePath));
        if (!transition.first->isChecked() ||
            passed->isChecked() + failed->isChecked() + cleared->isChecked() !=
                    1)
            return false;
        auto* item = files->currentItem();
        if (!item || item->checkState() != Qt::Checked) return false;
    }
    passed->trigger();
    next->trigger();
    if (!files->currentItem() || files->currentItem()->text() != "d.png") {
        std::fprintf(stderr,
                     "Review regression: unchecked navigation included a "
                     "reviewed file\n");
        return false;
    }
    if (files->item(0)->checkState() != Qt::Checked ||
        files->item(3)->checkState() != Qt::Unchecked)
        return false;
    std::puts(
            "Review failed/pass/clear save-reopen and unchecked navigation: "
            "PASS");
    return true;
}
// Dataset dialogs and recipe imports run through the loaded plugin's real
// actions/meta-object API; synthetic GGUF bytes exercise import validation
// only.
bool downloadProgressRoundTrip(QMainWindow* window) {
    auto* downloader = window->findChild<ecvModelDownloader*>(
            QString(), Qt::FindDirectChildrenOnly);
    auto* row = window->findChild<QWidget*>("AnnotationDownloadRow");
    auto* bar = window->findChild<QProgressBar*>("AnnotationDownloadProgress");
    auto* label = window->findChild<QLabel*>("AnnotationDownloadLabel");
    auto* cancel = window->findChild<QPushButton*>("AnnotationDownloadCancel");
    auto* model = window->findChild<QComboBox*>("AnnotationModelFamily");
    if (!downloader || !row || !bar || !label || !cancel || !model ||
        !row->isHidden())
        return false;
    // Exercise the production signal wiring without external network access.
    QTemporaryDir directory;
    ecvModelDownloader::Request request;
    request.url = QStringLiteral("http://127.0.0.1:1/wave3.gguf");
    request.destPath = directory.filePath("wave3.gguf");
    downloader->download(request);
    if (!downloader->isBusy()) return false;
    downloader->progress(32768, 65536);
    // ecvAICoreUi::setDownloadProgress carries the byte counter and percentage
    // in the progress bar text ("... / ... (50%)"); the label only names the
    // download state (same contract as the qMultiViewRecon dialog test).
    if (row->isHidden() || bar->minimum() != 0 || bar->maximum() != 100 ||
        bar->value() != 50 || !bar->isTextVisible() ||
        !bar->format().contains("50%") || label->text().isEmpty() ||
        label->text().contains("50%") || model->isEnabled() ||
        !cancel->isEnabled())
        return false;
    downloader->progress(1024, -1);
    if (bar->maximum() != 0 || label->text().isEmpty()) return false;
    cancel->click();
    if (downloader->isBusy() || !row->isHidden() || !model->isEnabled())
        return false;
    downloader->progress(65536, 65536);
    downloader->finished(true, request.destPath);
    if (!row->isHidden()) return false;
    downloader->progress(0, 0);
    downloader->finished(false, request.destPath);
    if (!row->isHidden()) return false;
    std::puts("Wave 3 download progress lifecycle: PASS");
    return true;
}

bool wave2RoundTrip(QMainWindow* window, QString* importedName) {
    const auto check = [](bool ok, const char* what) {
        if (!ok) std::fprintf(stderr, "Wave 2 regression: %s\n", what);
        return ok;
    };
    const auto action = [window](const char* id) -> QAction* {
        for (auto* item : window->findChildren<QAction*>())
            if (item->property("qAnyShortcutId").toString() ==
                QLatin1String(id))
                return item;
        return nullptr;
    };
    QTemporaryDir directory;
    if (!directory.isValid()) return false;
    const auto write = [&](const QString& name, const QByteArray& bytes) {
        QFile file(directory.filePath(name));
        return file.open(QIODevice::WriteOnly) &&
               file.write(bytes) == bytes.size();
    };
    const auto read = [&](const QString& name) {
        QFile file(directory.filePath(name));
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    };
    QImage image(64, 48, QImage::Format_RGB32);
    image.fill(Qt::blue);
    for (const auto* name : {"a.png", "b.png", "c.png"})
        if (!image.save(directory.filePath(name))) return false;
    const QString liveLabel = QStringLiteral("live,\"quoted\"\nlabel");
    const auto shape = [](const QString& label, const QString& type) {
        return QJsonObject{
                {"label", label},
                {"shape_type", type},
                {"points", QJsonArray{QJsonArray{2, 3}, QJsonArray{20, 30}}}};
    };
    if (!write("a.json",
               QJsonDocument(
                       QJsonObject{{"imagePath", "a.png"},
                                   {"shapes", QJsonArray{}},
                                   {"flags", QJsonObject{{"cat", true},
                                                         {"dog", false}}}})
                       .toJson()) ||
        !write("b.json",
               QJsonDocument(QJsonObject{{"imagePath", "b.png"},
                                         {"shapes",
                                          QJsonArray{shape("disk", "polygon"),
                                                     shape("ignored",
                                                           "unsupported")}},
                                         {"flags", QJsonObject{{"cat", false},
                                                               {"dog", true}}}})
                       .toJson()) ||
        !QMetaObject::invokeMethod(window, "openImage",
                                   Q_ARG(QString, directory.filePath("a.png"))))
        return false;
    for (auto* item : window->findChildren<QAction*>())
        if (item->text() == QStringLiteral("Save Automatically"))
            item->setChecked(false);
    auto* clipboard = action("use_system_clipboard");
    auto* paste = action("paste_polygon");
    auto* overview = action("show_overview");
    auto* save = action("save");
    auto* navigator = window->findChild<QDockWidget*>("Navigator");
    if (!check(clipboard && paste && overview && save && navigator,
               "dataset actions"))
        return false;
    clipboard->setChecked(true);
    auto* payload = new QMimeData;
    payload->setData(
            "application/x-xanylabeling-shapes+json",
            QJsonDocument(QJsonArray{shape(liveLabel, "rectangle")}).toJson());
    QApplication::clipboard()->setMimeData(payload);
    QCoreApplication::processEvents();
    paste->trigger();
    if (!check(QJsonDocument::fromJson(read("a.json"))
                       .object()["shapes"]
                       .toArray()
                       .isEmpty(),
               "unsaved canvas edit modified disk"))
        return false;
    navigator->hide();
    window->activateWindow();
    window->setFocus();
    QCoreApplication::processEvents();
    bool overviewOk = false;
    QTimer::singleShot(0, window, [&] {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!dialog) return;
        auto* from = dialog->findChild<QSpinBox*>("AnnotationOverviewFrom");
        auto* to = dialog->findChild<QSpinBox*>("AnnotationOverviewTo");
        auto* table =
                dialog->findChild<QTableWidget*>("AnnotationOverviewTable");
        auto* summary = dialog->findChild<QLabel*>("AnnotationOverviewSummary");
        overviewOk = dialog->objectName() == "AnnotationOverviewDialog" &&
                     navigator->isHidden() && from && to && table && summary &&
                     from->value() == 1 && to->value() == 3 &&
                     summary->property("total").toInt() == 3 &&
                     summary->property("labeled").toInt() == 2 &&
                     summary->property("unlabeled").toInt() == 1 &&
                     table->rowCount() == 3;
        if (overviewOk) {
            from->setValue(2);
            overviewOk &= summary->property("total").toInt() == 2 &&
                          summary->property("labeled").toInt() == 1 &&
                          table->rowCount() == 2;
            to->setValue(2);
            overviewOk &= summary->property("total").toInt() == 1 &&
                          table->item(0, 0)->text() == "disk";
            from->setValue(1);
            to->setValue(3);
            QString error;
            bool exported = false;
            overviewOk &=
                    QMetaObject::invokeMethod(
                            window, "exportOverviewCsv",
                            Q_RETURN_ARG(bool, exported),
                            Q_ARG(QString, directory.filePath("overview.csv")),
                            Q_ARG(QString*, &error)) &&
                    exported && error.isEmpty();
            const QByteArray expected =
                    "Label,polygon,rectangle,rotation,quadrilateral,point,line,"
                    "circle,linestrip,cuboid,Total\r\n"
                    "disk,1,0,0,0,0,0,0,0,0,1\r\n"
                    "\"live,\"\"quoted\"\"\nlabel\",0,1,0,0,0,0,0,0,0,1\r\n"
                    "Total,1,1,0,0,0,0,0,0,0,2\r\n";
            overviewOk &= read("overview.csv") == expected;
            exported = true;
            overviewOk &=
                    QMetaObject::invokeMethod(
                            window, "exportOverviewCsv",
                            Q_RETURN_ARG(bool, exported),
                            Q_ARG(QString,
                                  directory.filePath("missing/export.csv")),
                            Q_ARG(QString*, &error)) &&
                    !exported && !error.isEmpty();
        }
        dialog->reject();
    });
    if (!check(overview->shortcut() == QKeySequence(Qt::CTRL | Qt::Key_G),
               "Overview Ctrl+G binding"))
        return false;
    QKeyEvent key(QEvent::KeyPress, Qt::Key_G, Qt::ControlModifier);
    QApplication::sendEvent(window, &key);
    QCoreApplication::processEvents();
    if (!check(overviewOk,
               "Overview shortcut, ranges, live shapes, exact CSV and error "
               "path"))
        return false;
    save->trigger();
    auto* classifier =
            window->findChild<QAction*>("AnnotationImageClassifierAction");
    if (!classifier) return false;
    bool statisticsOk = false;
    QTimer::singleShot(0, window, [&] {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!dialog) return;
        auto* stats = dialog->findChild<QPushButton*>("ClassifierStatistics");
        if (!stats) {
            dialog->reject();
            return;
        }
        QTimer::singleShot(0, dialog, [&] {
            auto* statistics =
                    qobject_cast<QDialog*>(QApplication::activeModalWidget());
            if (!statistics) return;
            auto* total =
                    statistics->findChild<QLabel*>("ClassifierStatisticsTotal");
            auto* labeled = statistics->findChild<QLabel*>(
                    "ClassifierStatisticsLabeled");
            auto* unlabeled = statistics->findChild<QLabel*>(
                    "ClassifierStatisticsUnlabeled");
            auto* completion = statistics->findChild<QLabel*>(
                    "ClassifierStatisticsCompletion");
            auto* distribution = statistics->findChild<QTableWidget*>(
                    "ClassifierStatisticsDistribution");
            statisticsOk =
                    statistics->objectName() == "ClassifierStatisticsDialog" &&
                    total && labeled && unlabeled && completion &&
                    distribution && total->text() == "3" &&
                    labeled->text() == "2" && unlabeled->text() == "1" &&
                    completion->text() == "66.7%" &&
                    distribution->rowCount() == 2;
            if (statisticsOk)
                for (int row = 0; row < 2; ++row) {
                    auto* bar = qobject_cast<QProgressBar*>(
                            distribution->cellWidget(row, 1));
                    statisticsOk &=
                            distribution->item(row, 0)->text() ==
                                    (row == 0 ? "cat" : "dog") &&
                            distribution->item(row, 2)->text() == "1" &&
                            distribution->item(row, 3)->text() == "50.0%" &&
                            bar && bar->value() == 1 && bar->maximum() == 1;
                }
            statistics->reject();
        });
        stats->click();
        dialog->reject();
    });
    classifier->trigger();
    if (!check(statisticsOk, "classifier KPI counts and distribution bars"))
        return false;
    QByteArray gguf(64 * 1024, '\0');
    gguf.replace(0, 4, "GGUF");
    if (!write("custom.gguf", gguf)) return false;
    const auto import = [&](const QByteArray& recipe, bool expected,
                            const char* errorText) {
        if (!write("model.yaml", recipe)) return false;
        bool imported = !expected;
        QString error;
        return QMetaObject::invokeMethod(
                       window, "importCustomModelRecipe",
                       Q_RETURN_ARG(bool, imported),
                       Q_ARG(QString, directory.filePath("model.yaml")),
                       Q_ARG(QString*, &error)) &&
               imported == expected &&
               (expected ? error.isEmpty()
                         : error.contains(QLatin1String(errorText)));
    };
    const int before =
            QSettings().value("qAnyLabeling/customModels").toList().size();
    if (!check(import("type: yolov8\ndisplay_name: Wave 2 "
                      "detector\nmodel_path: custom.gguf\nconf_threshold: "
                      "0.37\niou_threshold: 0.62\nclasses: [cat, dog]\n",
                      true, ""),
               "GGUF-backed relative YAML import"))
        return false;
    auto* models = window->findChild<QComboBox*>("AnnotationModelFamily");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    if (!check(models && confidence && iou &&
                       models->currentText() == "Wave 2 detector" &&
                       qAbs(confidence->value() - .37) < .001 &&
                       qAbs(iou->value() - .62) < .001,
               "recipe display name and thresholds"))
        return false;
    *importedName = models->currentText();
    const auto references =
            QSettings().value("qAnyLabeling/customModels").toList();
    const auto reference = references.last().toMap();
    if (!check(references.size() == before + 1 &&
                       reference.value("path").toString() ==
                               directory.filePath("custom.gguf") &&
                       reference.value("displayName").toString() ==
                               *importedName &&
                       reference.value("classes").toStringList() ==
                               QStringList({"cat", "dog"}),
               "recipe persistence"))
        return false;
    if (!check(import("type: yolov8\nmodel_path: custom.onnx\n", false,
                      "not a GGUF"),
               "explicit ONNX rejection") ||
        !check(import("type: unsupported_family\nmodel_path: custom.gguf\n",
                      false, "no binding"),
               "unsupported family rejection") ||
        !check(import("type: depth_anything_v2\nmodel_path: custom.gguf\n",
                      false, "no compatible native catalog"),
               "missing native template rejection") ||
        !check(import("type: yolov8\nmodel_path: missing.gguf\n", false,
                      "readable, verified GGUF"),
               "missing weights rejection") ||
        !check(import("type: yolov8\nmodel_path: custom.gguf\nconf_threshold: "
                      "9\n",
                      false, "between 0 and 1"),
               "invalid threshold rejection") ||
        !check(QSettings().value("qAnyLabeling/customModels").toList().size() ==
                       before + 1,
               "rejections mutated saved recipes"))
        return false;
    const auto* quant = window->findChild<QComboBox*>("AnnotationQuantization");
    if (!quant || !write(quant->currentData().toString(), gguf)) return false;
    const QByteArray mismatched = "type: segment_anything_2\nmodel_path: " +
                                  quant->currentData().toString().toUtf8() +
                                  "\n";
    if (!check(import(mismatched, false, "no compatible native catalog"),
               "catalog family mismatch rejection"))
        return false;
    std::puts(
            "Wave 2 Overview, CSV, classifier statistics and YAML recipe "
            "tests: PASS");
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    const bool visualMatrix =
            (argc == 5 || argc == 6) &&
            QByteArray(argv[2]) == QByteArrayLiteral("--visual-matrix");
    QTemporaryDir settingsDir;
    if (!settingsDir.isValid()) return 1;
    qputenv("XDG_CONFIG_HOME", settingsDir.path().toUtf8());
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settingsDir.path());
    QSettings::setPath(QSettings::IniFormat, QSettings::SystemScope,
                       settingsDir.path());
    QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    QApplication app(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("ACloudViewerTests"));
    QCoreApplication::setApplicationName(QStringLiteral("qAnyLabelingPlugin"));
    QSettings startupShortcuts;
    startupShortcuts.setValue(QStringLiteral("qAnyLabeling/shortcuts/open"),
                              QStringLiteral("Ctrl+Alt+3"));
    startupShortcuts.setValue(QStringLiteral("qAnyLabeling/shortcuts/save"),
                              QStringLiteral("Ctrl+Alt+8"));
    startupShortcuts.setValue(QStringLiteral("qAnyLabeling/shortcuts/save_as"),
                              QStringLiteral("Ctrl+Alt+8"));
    // The chatbot JSON config lives under workDirectory; keep it inside the
    // isolated settings root so a real user profile cannot leak defaults in.
    startupShortcuts.setValue(QStringLiteral("qAnyLabeling/workDirectory"),
                              settingsDir.path());
    if (visualMatrix) {
        const QString theme = QString::fromLocal8Bit(argv[3]);
        if (theme != QStringLiteral("light") && theme != QStringLiteral("dark"))
            return 2;
        startupShortcuts.setValue(QStringLiteral("qAnyLabeling/theme"), theme);
    }
    startupShortcuts.sync();
    if (startupShortcuts.status() != QSettings::NoError) return 1;
    const bool reviewOnly = argc == 3 && QByteArray(argv[2]) == "--review-only";
    if (argc != 2 && !reviewOnly && !visualMatrix) return 2;
    // QPluginLoader's metadata pass rejects a non-normalized relative path
    // with "The shared library was not found"; resolve to an absolute path
    // so the harness works from any working directory.
    // Exercise the shipped binary, from an unrelated Unicode path and cwd.
    // This target does not link qAnyLabeling.qrc: resource success therefore
    // proves that the actual plugin contains its deployment data.
    QTemporaryDir relocated;
    if (!relocated.isValid()) return 1;
    const QString relocatedDir =
            relocated.path() + QString::fromUtf8("/安装插件");
    if (!QDir().mkpath(relocatedDir)) return 1;
    const QString pluginPath =
            relocatedDir + '/' +
            QFileInfo(QString::fromLocal8Bit(argv[1])).fileName();
    if (!QFile::copy(
                QFileInfo(QString::fromLocal8Bit(argv[1])).absoluteFilePath(),
                pluginPath) ||
        !QDir::setCurrent(relocatedDir))
        return 1;
    QPluginLoader loader(pluginPath);
    QObject* pluginObject = loader.instance();
    if (!pluginObject) {
        std::fprintf(stderr, "Plugin load failed: %s\n",
                     loader.errorString().toLocal8Bit().constData());
        return 1;
    }
    for (const auto& entry :
         {qMakePair(QStringLiteral("ram_tag_list.txt"),
                    QByteArray("5d96d2f7225527480ad773aaac76b6e5c08a18adf6eae9c"
                               "a7d2ab923d5e7bd8b")),
          qMakePair(QStringLiteral("ram_tag_list_chinese.txt"),
                    QByteArray("c912657a0f30be7b2f5df6ccffa17e1d84561d0bea50852"
                               "8e38b6d0d711bcfbe"))}) {
        QFile resource(
                QStringLiteral(":/CC/plugin/qAnyLabeling/resources/ram/") +
                entry.first);
        if (!resource.open(QIODevice::ReadOnly) ||
            QCryptographicHash::hash(resource.readAll(),
                                     QCryptographicHash::Sha256)
                            .toHex() != entry.second) {
            std::fprintf(stderr, "Relocated plugin RAM resource failed\n");
            return 1;
        }
    }
    auto* plugin = qobject_cast<ccStdPluginInterface*>(pluginObject);
    const QList<QAction*> pluginActions =
            plugin ? plugin->getActions() : QList<QAction*>();
    if (!plugin || pluginActions.size() != 1 ||
        pluginActions.first()->text() !=
                QStringLiteral("X-AnyLabeling Annotation") ||
        pluginActions.first()->icon().isNull()) {
        std::fprintf(stderr,
                     "Plugin action contract failed: plugin=%p actions=%d\n",
                     static_cast<void*>(plugin), pluginActions.size());
        return 1;
    }
    pluginActions.first()->trigger();
    QCoreApplication::processEvents();
    QMainWindow* window = nullptr;
    for (QWidget* widget : QApplication::topLevelWidgets()) {
        if (widget->objectName() == QStringLiteral("qAnyLabelingWorkspace"))
            window = qobject_cast<QMainWindow*>(widget);
    }
    const int dockCount =
            window ? window->findChildren<QDockWidget*>().size() : -1;
    const int comboCount =
            window ? window->findChildren<QComboBox*>().size() : -1;
    const bool polygonIconMissing =
            QIcon(QStringLiteral(":/CC/plugin/qAnyLabeling/images/polygon.png"))
                    .isNull();
    if (!window || !window->isVisible() || dockCount < 5 || comboCount < 4 ||
        polygonIconMissing) {
        std::fprintf(stderr,
                     "Workspace init failed: window=%p visible=%d docks=%d "
                     "combos=%d polygonIconMissing=%d topLevels=%d\n",
                     static_cast<void*>(window), window && window->isVisible(),
                     dockCount, comboCount, polygonIconMissing,
                     QApplication::topLevelWidgets().size());
        return 1;
    }
    // This invalid saved batch uses two keys from the same old plugin profile.
    // The central registry must keep both defaults and refuse the whole batch.
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->property("qAnyShortcutId").toString().isEmpty()) continue;
        const QString source = action->property("qAnyShortcutId").toString();
        const QString id = action->property("shortcutCommandId").toString();
        if (source == QStringLiteral("save") ||
            source == QStringLiteral("save_as")) {
            const auto configured =
                    ecvKeySequences::instance().bindings().value(id);
            if (configured != action->property("qAnyShortcutDefaults")
                                      .value<QList<QKeySequence>>()) {
                std::fprintf(stderr,
                             "Conflicting shortcut batch partially applied\n");
                return 1;
            }
        }
    }
    if (startupShortcuts.value(QStringLiteral("qAnyLabeling/shortcuts/open")) !=
        QStringLiteral("Ctrl+Alt+3")) {
        std::fprintf(stderr, "Atomic migration modified stored shortcuts\n");
        return 1;
    }
    startupShortcuts.remove(QStringLiteral("qAnyLabeling/shortcuts"));
    startupShortcuts.sync();
    if (reviewOnly) return reviewStatusRoundTrip(window) ? 0 : 1;
    const QStringList expectedMenus = {
            QStringLiteral("File"),     QStringLiteral("Edit"),
            QStringLiteral("View"),     QStringLiteral("Theme"),
            QStringLiteral("Language"), QStringLiteral("Upload"),
            QStringLiteral("Export"),   QStringLiteral("Tool"),
            QStringLiteral("Workflow"), QStringLiteral("Train"),
            QStringLiteral("Help")};
    QStringList actualMenus;
    QMenu* toolMenu = nullptr;
    for (QAction* action : window->menuBar()->actions()) {
        actualMenus.append(action->text());
        if (action->text() == QStringLiteral("Tool")) toolMenu = action->menu();
    }
    const QStringList expectedTools = {
            QStringLiteral("Overview"),
            QString(),
            QStringLiteral("Save Cropped Image"),
            QStringLiteral("Save Visualization Image"),
            QStringLiteral("Save Visualization Video"),
            QString(),
            QStringLiteral("Digit Shortcut Manager"),
            QStringLiteral("Label Manager"),
            QStringLiteral("Group ID Manager"),
            QStringLiteral("Shape Manager"),
            QString(),
            QStringLiteral("Shape Converter"),
            QString(),
            QStringLiteral("Clear SAM prompts"),
            QStringLiteral("Brush settings")};
    QStringList actualTools;
    if (toolMenu) {
        for (QAction* action : toolMenu->actions())
            actualTools.append(action->isSeparator() ? QString()
                                                     : action->text());
    }
    auto* instruction = window->findChild<QLabel*>(
            QStringLiteral("AnnotationInstructions"));
    if (actualMenus != expectedMenus || actualTools != expectedTools ||
        !instruction ||
        !instruction->text().contains(QStringLiteral("Mode:")) ||
        !instruction->text().contains(QStringLiteral("Shortcuts:")) ||
        !toolMenu || !toolMenu->actions().at(2)->isEnabled() ||
        !toolMenu->actions().at(3)->isEnabled() ||
        toolMenu->actions().at(4)->isEnabled() ||
        toolMenu->actions().at(9)->isEnabled() ||
        !toolMenu->actions().at(11)->isEnabled()) {
        std::fprintf(stderr,
                     "Menu contract failed: menus=%s tools=%s instruction=%s\n",
                     actualMenus.join('|').toLocal8Bit().constData(),
                     actualTools.join('|').toLocal8Bit().constData(),
                     instruction ? instruction->text().toLocal8Bit().constData()
                                 : "missing");
        return 1;
    }
    // Upstream menus.workflow owns the six workspace entries in source
    // order; the Tool menu no longer carries the point-cloud entry.
    QMenu* workflowMenu =
            window->findChild<QMenu*>(QStringLiteral("AnnotationWorkflowMenu"));
    const QStringList expectedWorkflow = {QStringLiteral("ChatBot"),
                                          QStringLiteral("VQA"),
                                          QStringLiteral("Image Classifier"),
                                          QStringLiteral("Document Parser"),
                                          QStringLiteral("Video Classifier"),
                                          QStringLiteral("Point Cloud")};
    QStringList actualWorkflow;
    if (workflowMenu) {
        for (QAction* action : workflowMenu->actions())
            actualWorkflow.append(action->text());
    }
    if (!workflowMenu || actualWorkflow != expectedWorkflow ||
        workflowMenu->actions().at(5)->shortcut() !=
                QKeySequence(Qt::CTRL | Qt::Key_6) ||
        workflowMenu->actions().at(5)->property("qAnyShortcutId").toString() !=
                QStringLiteral("open_pointcloud")) {
        std::fprintf(stderr, "Workflow menu contract failed: workflow=%s\n",
                     actualWorkflow.join('|').toLocal8Bit().constData());
        return 1;
    }
    if (visualMatrix) {
        const QDir output(QString::fromLocal8Bit(argv[4]));
        if (!QDir().mkpath(output.absolutePath())) return 1;
        QJsonArray frames;
        QJsonObject imageInput;
        const auto capture = [&](QWidget* target, const QString& name) {
            if (!target || !target->isVisible()) return false;
            target->raise();
            target->activateWindow();
            QEventLoop repaint;
            QTimer::singleShot(150, &repaint, &QEventLoop::quit);
            repaint.exec();
            QWindow* handle = target->windowHandle();
            if (!handle || !handle->screen()) return false;
            // Capture the composited window: QWidget::grab omits some Qt5
            // QOpenGLWidget overlays in the point-cloud workspace.
            const QPixmap pixels =
                    handle->screen()->grabWindow(target->winId());
            const QString path = output.filePath(name + ".png");
            if (pixels.isNull() || !pixels.save(path)) return false;
            QJsonArray widgets;
            for (QWidget* child : target->findChildren<QWidget*>()) {
                if (!child->isVisibleTo(target) ||
                    child->objectName().isEmpty() || child->isWindow())
                    continue;
                const QPoint origin = child->mapTo(target, QPoint());
                widgets.append(QJsonObject{
                        {"name", child->objectName()},
                        {"class",
                         QString::fromLatin1(child->metaObject()->className())},
                        {"x", origin.x()},
                        {"y", origin.y()},
                        {"width", child->width()},
                        {"height", child->height()}});
            }
            frames.append(QJsonObject{
                    {"name", name},
                    {"window", target->objectName()},
                    {"path", path},
                    {"width", pixels.width()},
                    {"height", pixels.height()},
                    {"device_pixel_ratio", pixels.devicePixelRatioF()},
                    {"widgets", widgets}});
            return true;
        };
        window->resize(1440, 980);
        if (argc == 6) {
            const QFileInfo source(QString::fromLocal8Bit(argv[5]));
            const QDir images(output.filePath("images"));
            const QString image = images.filePath(source.fileName());
            // Opening an image scans its siblings. Match upstream's isolated
            // one-image directory instead of the shared multi-image cache.
            if (!source.isFile() || !QDir().mkpath(images.absolutePath()) ||
                !QFile::copy(source.absoluteFilePath(), image) ||
                !QMetaObject::invokeMethod(window, "openImage",
                                           Q_ARG(QString, image)))
                return 1;
            auto* files = window->findChild<QListWidget*>("AnnotationFiles");
            QFile consumed(image);
            if (!files || files->count() != 1 ||
                !consumed.open(QIODevice::ReadOnly))
                return 1;
            imageInput = QJsonObject{
                    {"source", source.absoluteFilePath()},
                    {"consumed", image},
                    {"sha256",
                     QString::fromLatin1(QCryptographicHash::hash(
                                                 consumed.readAll(),
                                                 QCryptographicHash::Sha256)
                                                 .toHex())},
                    {"image_count", files->count()}};
        }
        if (!capture(window, "annotation-main")) return 1;
        auto* gridOpacity =
                window->findChild<QSlider*>("AnnotationGridOpacity");
        auto* gridLabels =
                window->findChild<QCheckBox*>("AnnotationGridLabels");
        auto* gridSettings =
                window->findChild<QToolButton*>("AnnotationGridSettings");
        auto* gridReset =
                window->findChild<QToolButton*>("AnnotationGridReset");
        auto* gridPopup = window->findChild<QFrame*>("grid_settings_popup");
        if (!gridOpacity || !gridLabels || !gridSettings || !gridReset ||
            !gridPopup)
            return 1;
        gridOpacity->setValue(100);
        gridLabels->setChecked(true);
        if (!capture(window, "annotation-grid")) return 1;
        gridSettings->click();
        // The upstream grid popup deliberately stays light in both themes.
        auto* gridSize = window->findChild<QSpinBox*>("AnnotationGridSize");
        auto* gridColor = window->findChild<QComboBox*>("AnnotationGridColor");
        auto* gridLayout = qobject_cast<QGridLayout*>(gridPopup->layout());
        if (!gridSize || !gridColor || !gridLayout ||
            gridLayout->contentsMargins() != QMargins(21, 12, 12, 12) ||
            gridLayout->horizontalSpacing() != 12 ||
            gridLayout->verticalSpacing() != 8 ||
            gridSize->palette().color(QPalette::Text) != QColor("#1d1d1f") ||
            gridColor->palette().color(QPalette::Text) != QColor("#000000") ||
            gridLabels->palette().color(QPalette::WindowText) !=
                    QColor("#1d1d1f")) {
            std::fprintf(stderr, "Grid popup palette or layout differs\n");
            return 1;
        }
        if (!capture(gridPopup, "annotation-grid-settings")) return 1;
        gridPopup->hide();
        gridReset->click();
        auto* modelPanel = window->findChild<QWidget*>("AIModel");
        QAction* autoLabel = nullptr;
        for (auto* action : window->findChildren<QAction*>())
            if (action->property("qAnyShortcutId").toString() == "auto_label")
                autoLabel = action;
        auto* sidebar =
                window->findChild<QToolButton*>("AnnotationSidebarToggle");
        if (!modelPanel || !autoLabel || !sidebar || !autoLabel->isEnabled())
            return 1;
        // Match the source capture: open Auto Labeling with no model loaded.
        autoLabel->trigger();
        if (!modelPanel->isVisible()) return 1;
        if (!capture(window, "annotation-model-controls")) return 1;
        sidebar->click();
        if (!capture(window, "annotation-sidebar-hidden")) return 1;
        sidebar->click();
        window->resize(window->minimumSizeHint());
        if (!capture(window, "annotation-minimum")) return 1;
        window->resize(1440, 980);
        const QStringList workspaceNames = {
                QStringLiteral("AnnotationChatbot"),
                QStringLiteral("AnnotationVQA"),
                QStringLiteral("AnnotationImageClassifier"),
                QStringLiteral("AnnotationPaddleOCR"),
                QStringLiteral("VideoClassifierDialog"),
                QStringLiteral("pointcloudWorkspace")};
        for (int index = 0; index < workflowMenu->actions().size(); ++index) {
            bool captured = false;
            QTimer captureTimer;
            captureTimer.setSingleShot(true);
            QObject::connect(&captureTimer, &QTimer::timeout, window, [&]() {
                QPointer<QWidget> target =
                        window->findChild<QWidget*>(workspaceNames.at(index));
                captured = target && target->isWindow() &&
                           capture(target, QString("workspace-%1").arg(index));
                if (captured && index == 2) {
                    auto* button = target->findChild<QPushButton*>(
                            QStringLiteral("ClassifierExport"));
                    const bool dark = QByteArray(argv[3]) == "dark";
                    if (!button) {
                        captured = false;
                    } else {
                        button->setAttribute(Qt::WA_UnderMouse, false);
                        button->setEnabled(false);
                        QApplication::processEvents();
                        const QImage image = button->grab().toImage();
                        captured =
                                image.pixelColor(12, image.height() / 2) ==
                                        QColor(dark ? "#2c2c2e" : "#f5f5f7") &&
                                button->palette().color(QPalette::Disabled,
                                                        QPalette::ButtonText) ==
                                        QColor(dark ? "#aeaeb2" : "#86868b");
                        button->setEnabled(true);
                        if (!captured)
                            std::fprintf(
                                    stderr,
                                    "Classifier disabled palette differs\n");
                    }
                }
                if (target) target->close();
            });
            captureTimer.start(100);
            workflowMenu->actions().at(index)->trigger();
            QEventLoop settle;
            QTimer::singleShot(300, &settle, &QEventLoop::quit);
            settle.exec();
            if (!captured) return 1;
            QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        }
        QFile manifest(output.filePath("screenshots.json"));
        if (!manifest.open(QIODevice::WriteOnly)) return 1;
        const QByteArray json =
                QJsonDocument(
                        QJsonObject{
                                {"qt_version", QString::fromLatin1(qVersion())},
                                {"theme", QString::fromLocal8Bit(argv[3])},
                                {"image_input", imageInput},
                                {"full_visual_parity_accepted", false},
                                {"frames", frames}})
                        .toJson();
        if (manifest.write(json) != json.size()) return 1;
        // These captures support visual review; they do not replace the full
        // workflow regression below or comparison with the frozen upstream.
        window->close();
        return 0;
    }
    // Train gap #6: the Ultralytics entry opens the three-tab training
    // dialog, a second trigger reuses the live instance, and closing with
    // no background task destroys it (WA_DeleteOnClose).
    QMenu* trainMenu = nullptr;
    for (QAction* action : window->menuBar()->actions())
        if (action->text() == QStringLiteral("Train"))
            trainMenu = action->menu();
    if (!trainMenu || trainMenu->actions().size() != 1 ||
        trainMenu->actions().first()->text() != QStringLiteral("Ultralytics") ||
        !trainMenu->actions().first()->isEnabled()) {
        std::fprintf(stderr, "Train menu contract failed\n");
        return 1;
    }
    const auto findTrainDialog = [window]() -> QDialog* {
        for (QDialog* dialog : window->findChildren<QDialog*>())
            if (qstrcmp(dialog->metaObject()->className(),
                        "UltralyticsTrainDialog") == 0)
                return dialog;
        return nullptr;
    };
    trainMenu->actions().first()->trigger();
    QCoreApplication::processEvents();
    QDialog* trainDialog = findTrainDialog();
    QTabWidget* trainTabs =
            trainDialog ? trainDialog->findChild<QTabWidget*>() : nullptr;
    if (!trainDialog || !trainDialog->isVisible() || !trainTabs ||
        trainTabs->count() != 3) {
        std::fprintf(stderr, "Train dialog open failed: dialog=%p tabs=%d\n",
                     static_cast<void*>(trainDialog),
                     trainTabs ? trainTabs->count() : -1);
        return 1;
    }
    trainMenu->actions().first()->trigger();
    QCoreApplication::processEvents();
    if (findTrainDialog() != trainDialog) {
        std::fprintf(stderr, "Train dialog was not reused\n");
        return 1;
    }
    trainDialog->close();
    QCoreApplication::processEvents();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QCoreApplication::processEvents();
    if (QDialog* survivor = findTrainDialog()) {
        std::fprintf(stderr, "Train dialog survived close: visible=%d\n",
                     survivor->isVisible());
        return 1;
    }
    QMenu* fileMenu = nullptr;
    for (QAction* action : window->menuBar()->actions()) {
        if (action->text() == QStringLiteral("File")) {
            fileMenu = action->menu();
            break;
        }
    }
    const QStringList expectedFilePrefix = {
            QStringLiteral("Open File"),
            QStringLiteral("Next Image"),
            QStringLiteral("Prev Image"),
            QStringLiteral("Next Unchecked Image"),
            QStringLiteral("Prev Unchecked Image"),
            QStringLiteral("Open Dir"),
            QStringLiteral("Use Test Data"),
            QStringLiteral("Open Video"),
            QStringLiteral("Compare View"),
            QStringLiteral("Open Recent"),
            QStringLiteral("Save"),
            QStringLiteral("Save As"),
            QStringLiteral("Save Automatically"),
            QStringLiteral("Change Output Dir"),
            QStringLiteral("Save With Image Data"),
            QStringLiteral("Close")};
    bool fileOrderMatches = fileMenu != nullptr;
    if (fileOrderMatches) {
        const QList<QAction*> actions = fileMenu->actions();
        if (actions.size() < expectedFilePrefix.size())
            fileOrderMatches = false;
        for (int i = 0; fileOrderMatches && i < expectedFilePrefix.size(); ++i)
            fileOrderMatches =
                    !actions.at(i)->isSeparator() &&
                    actions.at(i)->text() == expectedFilePrefix.at(i);
    }
    QAction* changeOutput = window->findChild<QAction*>(
            QStringLiteral("AnnotationChangeOutputDirectory"));
    QAction* saveAutomatically = nullptr;
    QAction* saveWithImageData = nullptr;
    if (fileMenu) {
        for (QAction* action : fileMenu->actions()) {
            if (action->text() == QStringLiteral("Save Automatically"))
                saveAutomatically = action;
            if (action->text() == QStringLiteral("Save With Image Data"))
                saveWithImageData = action;
        }
    }
    if (!fileOrderMatches || !changeOutput || !changeOutput->isEnabled() ||
        !saveAutomatically || !saveAutomatically->isCheckable() ||
        !saveWithImageData || !saveWithImageData->isCheckable()) {
        std::fprintf(stderr, "File menu contract failed\n");
        return 1;
    }
    // Frozen canvas_adjustment.py: four slider rows and a grid popup.
    auto* gridOpacity = window->findChild<QSlider*>(
            QStringLiteral("AnnotationGridOpacity"));
    auto* gridValue = window->findChild<QLabel*>(
            QStringLiteral("AnnotationGridOpacityValue"));
    auto* gridSize =
            window->findChild<QSpinBox*>(QStringLiteral("AnnotationGridSize"));
    auto* gridColor = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationGridColor"));
    auto* gridLabels = window->findChild<QCheckBox*>(
            QStringLiteral("AnnotationGridLabels"));
    auto* gridPopup =
            window->findChild<QFrame*>(QStringLiteral("grid_settings_popup"));
    auto* gridSettings = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationGridSettings"));
    auto* gridReset = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationGridReset"));
    if (!window->findChild<QRadioButton*>(
                QStringLiteral("AnnotationCheckPass")) ||
        !window->findChild<QRadioButton*>(
                QStringLiteral("AnnotationCheckFail")) ||
        !window->findChild<QRadioButton*>(
                QStringLiteral("AnnotationCheckPending")) ||
        !gridOpacity || gridOpacity->minimum() != 0 ||
        gridOpacity->maximum() != 100 || gridOpacity->value() != 0 ||
        !gridValue || gridValue->text() != QStringLiteral("0%") || !gridSize ||
        gridSize->minimum() != 5 || gridSize->maximum() != 1000 ||
        gridSize->value() != 100 || !gridColor || gridColor->count() != 5 ||
        !gridLabels || gridLabels->isChecked() || !gridPopup ||
        gridPopup->isVisible() || !gridSettings || !gridReset) {
        std::fprintf(stderr, "Frozen canvas adjustment controls differ\n");
        return 1;
    }
    for (int i = 0; i < 5; ++i) {
        const QStringList colors = {
                QStringLiteral("white"), QStringLiteral("black"),
                QStringLiteral("red"), QStringLiteral("green"),
                QStringLiteral("blue")};
        if (gridColor->itemData(i).toString() != colors.at(i)) return 1;
    }
    // Real popup open/close is checked below once the canvas has an image.
    bool jumpCommandsPresent = false;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Forward 10 Images") ||
            action->text() == QStringLiteral("Back 10 Images"))
            jumpCommandsPresent = true;
    }
    if (!jumpCommandsPresent) {
        std::fprintf(stderr, "Image jump-step commands missing\n");
        return 1;
    }
    QMenu* viewMenu = nullptr;
    for (QAction* action : window->menuBar()->actions()) {
        if (action->text() == QStringLiteral("View")) {
            viewMenu = action->menu();
            break;
        }
    }
    const QStringList expectedViewPrefix = {
            QStringLiteral("Navigator"),
            QStringLiteral("Image Tags"),
            QStringLiteral("Fill Drawing Polygon"),
            QStringLiteral("Loop Through Labels"),
            QStringLiteral("Loop Select Labels"),
            QString(),
            QStringLiteral("Zoom In"),
            QStringLiteral("Zoom Out"),
            QStringLiteral("Original Size"),
            QString(),
            QStringLiteral("Keep Previous Scale"),
            QStringLiteral("Keep Previous Brightness"),
            QStringLiteral("Keep Previous Contrast"),
            QString(),
            QStringLiteral("Fit Window"),
            QStringLiteral("Fit Width"),
            QString(),
            QStringLiteral("Show Masks"),
            QStringLiteral("Show Texts"),
            QStringLiteral("Show Labels"),
            QStringLiteral("Show Scores"),
            QStringLiteral("Show Degress"),
            QStringLiteral("Show Attributes"),
            QStringLiteral("Show KIE Linking"),
            QStringLiteral("Show Groups"),
            QStringLiteral("Hide selected polygons"),
            QStringLiteral("Show hidden polygons"),
            QStringLiteral("Group selected shapes"),
            QStringLiteral("Ungroup selected shapes")};
    bool viewOrderMatches = viewMenu != nullptr;
    if (viewOrderMatches) {
        const QList<QAction*> actions = viewMenu->actions();
        if (actions.size() < expectedViewPrefix.size())
            viewOrderMatches = false;
        for (int i = 0; viewOrderMatches && i < expectedViewPrefix.size();
             ++i) {
            const QString expected = expectedViewPrefix.at(i);
            viewOrderMatches =
                    expected.isEmpty()
                            ? actions.at(i)->isSeparator()
                            : !actions.at(i)->isSeparator() &&
                                      actions.at(i)->text() == expected;
        }
    }
    QAction* fillDrawingAction = nullptr;
    QAction* keepPreviousScale = nullptr;
    if (viewMenu) {
        for (QAction* action : viewMenu->actions()) {
            if (action->text() == QStringLiteral("Fill Drawing Polygon"))
                fillDrawingAction = action;
            if (action->text() == QStringLiteral("Keep Previous Scale"))
                keepPreviousScale = action;
        }
    }
    if (!viewOrderMatches || !fillDrawingAction ||
        !fillDrawingAction->isCheckable() || !keepPreviousScale ||
        !keepPreviousScale->isCheckable()) {
        std::fprintf(stderr, "View menu source order contract failed\n");
        return 1;
    }
    QMenu* editMenuContract = nullptr;
    for (QAction* action : window->menuBar()->actions()) {
        if (action->text() == QStringLiteral("Edit")) {
            editMenuContract = action->menu();
            break;
        }
    }
    // The Edit menu follows the source order: create modes, edit modes,
    // object commands, undo, coordinates/merge, then the mode toggles.
    const QStringList expectedEditPrefix = {
            QStringLiteral("Polygon"),
            QStringLiteral("Create Brush Polygons"),
            QStringLiteral("Magic wand"),
            QStringLiteral("Rectangle"),
            QStringLiteral("Cuboid"),
            QStringLiteral("Rotation"),
            QStringLiteral("Quadrilateral"),
            QStringLiteral("Circle"),
            QStringLiteral("Line"),
            QStringLiteral("Point"),
            QStringLiteral("Line strip"),
            QString(),
            QStringLiteral("Edit"),
            QStringLiteral("Brush edit"),
            QStringLiteral("Edit label"),
            QStringLiteral("Duplicate objects"),
            QStringLiteral("Delete object"),
            QStringLiteral("Copy objects"),
            QStringLiteral("Paste objects"),
            QString(),
            QStringLiteral("Undo"),
            QStringLiteral("Undo last point"),
            QString(),
            QStringLiteral("Copy Coordinates"),
            QStringLiteral("Remove selected point"),
            QStringLiteral("Union selected objects"),
            QString(),
            QStringLiteral("Toggle keep previous image adjustments"),
            QStringLiteral("Auto use last label"),
            QStringLiteral("Toggle auto use last group ID"),
            QStringLiteral("Use System Clipboard"),
            QStringLiteral("Show Shapes")};
    bool editOrderMatches = editMenuContract != nullptr;
    if (editOrderMatches) {
        const QList<QAction*> actions = editMenuContract->actions();
        if (actions.size() < expectedEditPrefix.size())
            editOrderMatches = false;
        for (int i = 0; editOrderMatches && i < expectedEditPrefix.size();
             ++i) {
            const QString expected = expectedEditPrefix.at(i);
            editOrderMatches =
                    expected.isEmpty()
                            ? actions.at(i)->isSeparator()
                            : !actions.at(i)->isSeparator() &&
                                      actions.at(i)->text() == expected;
        }
    }
    if (!editOrderMatches) {
        std::fprintf(stderr, "Edit menu source order contract failed\n");
        return 1;
    }
    fillDrawingAction->setChecked(false);
    fillDrawingAction->setChecked(true);
    QAction* workspaceOpenVideo = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Open Video")) {
            workspaceOpenVideo = action;
            break;
        }
    }
    if (!workspaceOpenVideo) {
        std::fprintf(stderr, "Workspace video action not found\n");
        return 1;
    }
    workspaceOpenVideo->trigger();
    QCoreApplication::processEvents();
    QPointer<QDialog> videoDialog;
    for (QWidget* widget : QApplication::topLevelWidgets()) {
        if (widget->windowTitle() == QStringLiteral("SAM3 video tracking"))
            videoDialog = qobject_cast<QDialog*>(widget);
    }
    if (!videoDialog || !videoDialog->isVisible()) {
        std::fprintf(stderr,
                     "Video dialog failed: dialog=%p visible=%d topLevels=%d\n",
                     static_cast<void*>(videoDialog.data()),
                     videoDialog && videoDialog->isVisible(),
                     QApplication::topLevelWidgets().size());
        return 1;
    }
    videoDialog->close();
    bool hasRFDetr = false, hasSAM = false;
    for (QComboBox* combo : window->findChildren<QComboBox*>()) {
        hasRFDetr |= combo->findText(QStringLiteral("rfdetr-seg-small")) >= 0;
        hasSAM |= combo->findText(QStringLiteral("sam2.1_hiera_tiny")) >= 0;
    }
    if (!hasRFDetr || !hasSAM) {
        std::fprintf(stderr,
                     "RF-DETR or SAM catalog is unavailable in the model "
                     "selector\n");
        return 1;
    }
    QAction* autoLabelPanelOpen = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Auto Labeling")) {
            autoLabelPanelOpen = action;
            break;
        }
    }
    if (!autoLabelPanelOpen) {
        std::fprintf(stderr, "Auto labeling panel action not found\n");
        return 1;
    }
    QAction* autoRunProbe = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Auto Run")) {
            autoRunProbe = action;
            break;
        }
    }
    if (!autoRunProbe || autoRunProbe->isEnabled()) {
        std::fprintf(
                stderr,
                "Auto Run must start disabled until the model panel opens\n");
        return 1;
    }
    autoLabelPanelOpen->trigger();
    QCoreApplication::processEvents();
    if (!autoRunProbe->isEnabled()) {
        std::fprintf(stderr,
                     "Auto Run did not follow the model panel visibility\n");
        return 1;
    }
    auto* modelPanel = window->findChild<QWidget*>(QStringLiteral("AIModel"));
    auto* canvasScrollForModel = window->findChild<QScrollArea*>(
            QStringLiteral("AnnotationCanvasScrollArea"));
    const QPoint modelBottom =
            modelPanel
                    ? modelPanel->mapTo(window, QPoint(0, modelPanel->height()))
                    : QPoint();
    const QPoint canvasTop =
            canvasScrollForModel
                    ? canvasScrollForModel->mapTo(window, QPoint(0, 0))
                    : QPoint();
    const QPoint instructionBottom =
            instruction ? instruction->mapTo(window,
                                             QPoint(0, instruction->height()))
                        : QPoint();
    if (!modelPanel || qobject_cast<QDockWidget*>(modelPanel) ||
        !modelPanel->isVisible() || !canvasScrollForModel ||
        instructionBottom.y() > modelPanel->mapTo(window, QPoint(0, 0)).y() ||
        modelBottom.y() > canvasTop.y()) {
        std::fprintf(stderr,
                     "Auto labeling panel is not embedded between the "
                     "instruction row and the canvas\n");
        return 1;
    }
    auto* models = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationModelFamily"));
    auto* samText =
            window->findChild<QLineEdit*>(QStringLiteral("SamTextPrompt"));
    auto* textEncoder = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationTextEncoder"));
    auto* quantization = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationQuantization"));
    auto* backend =
            window->findChild<QComboBox*>(QStringLiteral("AnnotationBackend"));
    auto* brushRadius = window->findChild<QSpinBox*>(
            QStringLiteral("AnnotationBrushRadius"));
    auto* brushMode = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationBrushMode"));
    auto* brushTarget = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationBrushTarget"));
    if (!models || !samText || samText->isVisible() || !textEncoder ||
        !quantization || !backend || backend->count() == 0 || !brushRadius ||
        !brushMode || !brushTarget || brushRadius->minimum() != 1 ||
        brushRadius->maximum() != 200 || brushMode->findData(0) < 0 ||
        brushMode->findData(1) < 0 || brushMode->findData(2) < 0 ||
        !brushTarget->isEditable() ||
        models->findText(QStringLiteral("sam3")) < 0 ||
        models->findText(QStringLiteral("gkd_fullset")) < 0 ||
        models->findText(QStringLiteral("buffalo_sc")) < 0 ||
        models->findText(QStringLiteral("reid-yolo26n")) >= 0 ||
        models->findText(QStringLiteral("depth-anything-nested-metric")) >= 0 ||
        models->findText(QStringLiteral("depth-anything-nested-anyview")) < 0 ||
        models->findText(QStringLiteral("deeplsd_wireframe")) < 0 ||
        models->findText(QStringLiteral("deeplsd_md")) < 0 ||
        models->findText(QStringLiteral("aliked-n16rot")) < 0 ||
        models->findText(QStringLiteral("PP-OCRv4 (ch)")) < 0 ||
        models->findText(QStringLiteral("PP-OCRv4 (en)")) < 0 ||
        models->findText(QStringLiteral("yolov8s-world")) < 0 ||
        models->findText(QStringLiteral("yoloe-26n-seg-pf")) < 0 ||
        models->findText(QStringLiteral("ram_plus_swin_large_14m")) < 0 ||
        models->findText(QStringLiteral("tag2text_swin_14m")) < 0 ||
        models->findText(QStringLiteral("relsgg-vits16plus")) < 0 ||
        models->findText(QStringLiteral("relsgg-convnext-tiny")) < 0 ||
        models->findText(QStringLiteral("relsgg-vits16plus-text-student")) >=
                0) {
        std::fprintf(stderr,
                     "SAM text prompt visibility or model catalog failed\n");
        std::fprintf(
                stderr,
                "Model controls failed: models=%p samText=%p textEncoder=%p "
                "quant=%p backend=%p radius=%p mode=%p target=%p\n",
                static_cast<void*>(models), static_cast<void*>(samText),
                static_cast<void*>(textEncoder),
                static_cast<void*>(quantization), static_cast<void*>(backend),
                static_cast<void*>(brushRadius), static_cast<void*>(brushMode),
                static_cast<void*>(brushTarget));
        return 1;
    }
    auto* browseModels = window->findChild<QPushButton*>(
            QStringLiteral("AnnotationModelBrowse"));
    auto* initialRun = window->findChild<QPushButton*>(
            QStringLiteral("AnnotationRunModel"));
    if (models->currentIndex() != 0 ||
        models->currentText() != QStringLiteral("No Model") ||
        quantization->count() != 0 || quantization->isVisible() ||
        backend->isVisible() || !initialRun || initialRun->isVisible() ||
        initialRun->isEnabled()) {
        std::fprintf(stderr,
                     "Initial model state must be No Model with hidden "
                     "inference controls\n");
        return 1;
    }
    if (!browseModels) {
        std::fprintf(stderr, "AICore model browser button is missing\n");
        return 1;
    }
    const QSize modelControlsWindowSize = window->size();
    for (const QSize size : {QSize(1440, 980), window->minimumSizeHint()}) {
        window->resize(size);
        QCoreApplication::processEvents();
        if (browseModels->width() < browseModels->sizeHint().width()) {
            std::fprintf(stderr,
                         "AICore model browser text is clipped: width=%d "
                         "hint=%d minimum=%d\n",
                         browseModels->width(),
                         browseModels->sizeHint().width(),
                         browseModels->minimumWidth());
            return 1;
        }
    }
    window->resize(modelControlsWindowSize);
    QCoreApplication::processEvents();
    QTemporaryDir pickerCache;
    const auto* firstPreset = aicore_vision_language_preset_at(0);
    const auto* secondPreset = aicore_vision_language_preset_at(1);
    if (!pickerCache.isValid() || !firstPreset || !secondPreset) return 1;
    const QByteArray previousDataRoot = qgetenv("CLOUDVIEWER_DATA_ROOT");
    const bool hadDataRoot = qEnvironmentVariableIsSet("CLOUDVIEWER_DATA_ROOT");
    const auto restoreDataRoot = [&]() {
        if (hadDataRoot)
            qputenv("CLOUDVIEWER_DATA_ROOT", previousDataRoot);
        else
            qunsetenv("CLOUDVIEWER_DATA_ROOT");
    };
    qputenv("CLOUDVIEWER_DATA_ROOT", pickerCache.path().toUtf8());
    char* cache = aicore_vision_language_model_cache_dir();
    const QString cacheDirectory = QString::fromUtf8(cache ? cache : "");
    aicore_vision_language_free_buffer(cache);
    restoreDataRoot();
    if (cacheDirectory.isEmpty() || !QDir().mkpath(cacheDirectory)) return 1;
    const QString firstFilename = QString::fromUtf8(firstPreset->filename);
    const QString secondFilename = QString::fromUtf8(secondPreset->filename);
    // Cache-display fixtures only; neither file is passed to inference.
    for (const auto& filename : {firstFilename, secondFilename}) {
        QByteArray bytes(64 * 1024, '\0');
        bytes.replace(0, 4, filename == firstFilename ? "GGUF" : "junk");
        QFile file(QDir(cacheDirectory).filePath(filename));
        if (!file.open(QIODevice::WriteOnly) ||
            file.write(bytes) != bytes.size())
            return 1;
    }
    bool pickerSearchPassed = false;
    bool pickerFuzzySearchPassed = false;
    bool pickerEmptySearchPassed = false;
    bool pickerCatalogShapePassed = false;
    bool pickerCachePassed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* search = dialog ? dialog->findChild<QLineEdit*>(
                                        QStringLiteral("AnnotationModelSearch"))
                              : nullptr;
        auto* favorites = dialog ? dialog->findChild<QCheckBox*>(QStringLiteral(
                                           "AnnotationModelFavoritesOnly"))
                                 : nullptr;
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      QStringLiteral("AnnotationModelCatalog"))
                            : nullptr;
        if (search && favorites && tree && tree->topLevelItemCount() > 0) {
            QSet<QString> selectableRows;
            int serviceRows = 0;
            int checkedCacheRows = 0;
            pickerCachePassed = true;
            pickerCatalogShapePassed = tree->columnCount() == 3 &&
                                       tree->headerItem() &&
                                       tree->headerItem()->text(1) ==
                                               QStringLiteral("Local cache");
            for (int taskIndex = 0; taskIndex < tree->topLevelItemCount();
                 ++taskIndex) {
                const auto* task = tree->topLevelItem(taskIndex);
                for (int familyIndex = 0; familyIndex < task->childCount();
                     ++familyIndex) {
                    const auto* family = task->child(familyIndex);
                    for (int modelIndex = 0; modelIndex < family->childCount();
                         ++modelIndex) {
                        const auto* model = family->child(modelIndex);
                        const QString filename =
                                model->data(0, Qt::UserRole).toString();
                        const QString taskId =
                                model->data(0, Qt::UserRole + 2).toString();
                        if (model->text(1).isEmpty())
                            pickerCatalogShapePassed = false;
                        if (taskId == QStringLiteral("florence2") &&
                            (filename == firstFilename ||
                             filename == secondFilename)) {
                            ++checkedCacheRows;
                            pickerCachePassed &=
                                    model->text(1) ==
                                    (filename == firstFilename
                                             ? QStringLiteral("Cached")
                                             : QStringLiteral("Invalid cache"));
                        }
                        if (taskId == QStringLiteral("grounding_dino_api") ||
                            taskId == QStringLiteral("remote-server")) {
                            ++serviceRows;
                            continue;
                        }
                        QString selectableKey =
                                model->data(0, Qt::UserRole + 1).toString();
                        selectableKey += QLatin1Char('\n');
                        selectableKey += filename;
                        if (!filename.endsWith(QStringLiteral(".gguf"),
                                               Qt::CaseInsensitive) ||
                            selectableRows.contains(selectableKey))
                            pickerCatalogShapePassed = false;
                        selectableRows.insert(selectableKey);
                    }
                }
            }
            pickerCatalogShapePassed &= serviceRows == 2;
            pickerCachePassed &= checkedCacheRows == 2;
            search->setText(QStringLiteral("florence2-large-ft-f16.gguf"));
            QCoreApplication::processEvents();
            const auto matches = tree->findItems(
                    QStringLiteral("florence2-large-ft-f16.gguf"),
                    Qt::MatchExactly | Qt::MatchRecursive, 0);
            if (matches.size() == 1) {
                tree->setCurrentItem(matches.front());
                search->setText(QStringLiteral("__no_catalog_model_734961__"));
                QCoreApplication::processEvents();
                auto* empty = dialog->findChild<QLabel*>(
                        QStringLiteral("AnnotationModelEmpty"));
                auto* buttons = dialog->findChild<QDialogButtonBox*>();
                auto* importButton = dialog->findChild<QPushButton*>(
                        QStringLiteral("AnnotationModelImport"));
                pickerEmptySearchPassed =
                        empty && empty->isVisible() &&
                        empty->text() == QStringLiteral("No models found.") &&
                        tree->isHidden() && buttons &&
                        !buttons->button(QDialogButtonBox::Ok)->isEnabled() &&
                        importButton && !importButton->isEnabled();
                search->clear();
                QCoreApplication::processEvents();
                pickerEmptySearchPassed &=
                        empty && empty->isHidden() && tree->isVisible() &&
                        buttons &&
                        buttons->button(QDialogButtonBox::Ok)->isEnabled();
                pickerFuzzySearchPassed = true;
                for (const auto& query :
                     QStringList{"florence2-lagre-ft-f16.gguf",
                                 "FLORENCE2-LAGRE-FT-F16.GGUF", "flrxzc2-ff16",
                                 " "}) {
                    search->setText(query);
                    QCoreApplication::processEvents();
                    const bool expected =
                            query.contains("LAGRE", Qt::CaseInsensitive);
                    pickerFuzzySearchPassed &=
                            !matches.front()->isHidden() == expected;
                }
                search->setText(QStringLiteral("florence2-large-ft-f16.gguf"));
                QCoreApplication::processEvents();
                auto* family = matches.front()->parent();
                auto* task = family ? family->parent() : nullptr;
                pickerSearchPassed = !matches.front()->isHidden() && family &&
                                     !family->isHidden() && task &&
                                     !task->isHidden();
                if (pickerSearchPassed) {
                    tree->setCurrentItem(matches.front());
                    dialog->accept();
                    return;
                }
            }
        }
        if (dialog) dialog->reject();
    });
    qputenv("CLOUDVIEWER_DATA_ROOT", pickerCache.path().toUtf8());
    browseModels->click();
    restoreDataRoot();
    if (!pickerSearchPassed || !pickerFuzzySearchPassed ||
        !pickerEmptySearchPassed || !pickerCatalogShapePassed ||
        !pickerCachePassed) {
        std::fprintf(
                stderr,
                "AICore model browser catalog failed: searchable=%d fuzzy=%d "
                "empty=%d "
                "GGUF-only/no-ambiguous-family-selection/two-services=%d "
                "per-file-cache=%d\n",
                pickerSearchPassed, pickerFuzzySearchPassed,
                pickerEmptySearchPassed, pickerCatalogShapePassed,
                pickerCachePassed);
        return 1;
    }
    if (models->currentText() != QStringLiteral("Florence-2-large-ft") ||
        quantization->currentData().toString() !=
                QStringLiteral("florence2-large-ft-f16.gguf")) {
        std::fprintf(stderr,
                     "Selecting an exact GGUF row did not update the model "
                     "family and quantization\n");
        return 1;
    }
    // Import keeps the selected catalog template but preserves the user's path.
    const QString customPath =
            QDir(pickerCache.path()).filePath("renamed-model.gguf");
    if (!QFile::copy(QDir(cacheDirectory).filePath(firstFilename), customPath))
        return 1;
    bool customImportPassed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      "AnnotationModelCatalog")
                            : nullptr;
        auto* importModel = dialog ? dialog->findChild<QPushButton*>(
                                             "AnnotationModelImport")
                                   : nullptr;
        if (!tree || !importModel) {
            if (dialog) dialog->reject();
            return;
        }
        const auto rows = tree->findItems(
                firstFilename, Qt::MatchExactly | Qt::MatchRecursive, 0);
        if (rows.size() != 1) {
            dialog->reject();
            return;
        }
        tree->setCurrentItem(rows.front());
        QTimer::singleShot(0, [&]() {
            auto* fileDialog = qobject_cast<QFileDialog*>(
                    QApplication::activeModalWidget());
            if (fileDialog)
                qtCompatFileDialogSelectAndAccept(fileDialog, customPath);
        });
        importModel->click();
        customImportPassed = dialog->result() == QDialog::Accepted;
    });
    browseModels->click();
    const QVariantList customReferences =
            QSettings().value("qAnyLabeling/customModels").toList();
    if (!customImportPassed || customReferences.size() != 1 ||
        customReferences.front().toMap().value("path").toString() !=
                QFileInfo(customPath).canonicalFilePath() ||
        quantization->currentData().toString() != firstFilename ||
        !models->currentText().contains(customPath)) {
        std::fprintf(stderr, "Custom GGUF path/template persistence failed\n");
        return 1;
    }
    bool customRemovalPassed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* removeModel = dialog ? dialog->findChild<QPushButton*>(
                                             "AnnotationModelRemove")
                                   : nullptr;
        if (removeModel && removeModel->isEnabled() &&
            removeModel->text() == "Remove reference") {
            customRemovalPassed = true;
            removeModel->click();
        } else if (dialog)
            dialog->reject();
    });
    browseModels->click();
    if (!customRemovalPassed || !QFileInfo::exists(customPath) ||
        !QSettings().value("qAnyLabeling/customModels").toList().isEmpty() ||
        models->currentIndex() != 0 ||
        models->currentText() != QStringLiteral("No Model") ||
        quantization->count() != 0) {
        std::fprintf(stderr,
                     "Removing a custom reference deleted user data or "
                     "retained the reference or selection\n");
        return 1;
    }
    auto* runButton = window->findChild<QPushButton*>(
            QStringLiteral("AnnotationRunModel"));
    if (!runButton || runButton->isEnabled()) {
        std::fprintf(stderr,
                     "Removing the selected custom model left inference "
                     "enabled\n");
        return 1;
    }
    // Cached-file deletion has a cancel path and never removes sibling files.
    bool cacheDeletionPassed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      "AnnotationModelCatalog")
                            : nullptr;
        auto* removeModel = dialog ? dialog->findChild<QPushButton*>(
                                             "AnnotationModelRemove")
                                   : nullptr;
        if (!tree || !removeModel) {
            if (dialog) dialog->reject();
            return;
        }
        const auto rows = tree->findItems(
                secondFilename, Qt::MatchExactly | Qt::MatchRecursive, 0);
        if (rows.size() != 1) {
            dialog->reject();
            return;
        }
        tree->setCurrentItem(rows.front());
        const QString path = QDir(cacheDirectory).filePath(secondFilename);
        for (const auto answer : {QMessageBox::No, QMessageBox::Yes}) {
            QTimer::singleShot(0, [answer]() {
                auto* question = qobject_cast<QMessageBox*>(
                        QApplication::activeModalWidget());
                if (question && question->button(answer))
                    question->button(answer)->click();
            });
            removeModel->click();
            if (QFileInfo::exists(path) != (answer == QMessageBox::No)) {
                dialog->reject();
                return;
            }
        }
        cacheDeletionPassed =
                QFileInfo::exists(customPath) &&
                QFileInfo::exists(
                        QDir(cacheDirectory).filePath(firstFilename)) &&
                rows.front()->text(1) == "Not cached" &&
                !removeModel->isEnabled();
        dialog->reject();
    });
    qputenv("CLOUDVIEWER_DATA_ROOT", pickerCache.path().toUtf8());
    browseModels->click();
    restoreDataRoot();
    if (!cacheDeletionPassed) {
        std::fprintf(
                stderr,
                "Model cache deletion/cancellation affected the wrong file\n");
        return 1;
    }
    bool activeCacheRemovalPassed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      "AnnotationModelCatalog")
                            : nullptr;
        if (!tree) {
            if (dialog) dialog->reject();
            return;
        }
        const auto rows = tree->findItems(
                firstFilename, Qt::MatchExactly | Qt::MatchRecursive, 0);
        if (rows.size() == 1) {
            tree->setCurrentItem(rows.front());
            dialog->accept();
        } else {
            dialog->reject();
        }
    });
    qputenv("CLOUDVIEWER_DATA_ROOT", pickerCache.path().toUtf8());
    browseModels->click();
    restoreDataRoot();
    const bool cachedModelSelected =
            models->currentText() == QStringLiteral("Florence-2-large-ft") &&
            quantization->currentData().toString() == firstFilename &&
            runButton->isEnabled();
    bool activeCacheDeletionDialogPassed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      "AnnotationModelCatalog")
                            : nullptr;
        auto* removeModel = dialog ? dialog->findChild<QPushButton*>(
                                             "AnnotationModelRemove")
                                   : nullptr;
        if (!tree || !removeModel) {
            if (dialog) dialog->reject();
            return;
        }
        const auto rows = tree->findItems(
                firstFilename, Qt::MatchExactly | Qt::MatchRecursive, 0);
        if (rows.size() != 1) {
            dialog->reject();
            return;
        }
        tree->setCurrentItem(rows.front());
        if (!removeModel->isEnabled()) {
            dialog->reject();
            return;
        }
        const QString path = QDir(cacheDirectory).filePath(firstFilename);
        QTimer::singleShot(0, []() {
            auto* question = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget());
            if (question && question->button(QMessageBox::Yes))
                question->button(QMessageBox::Yes)->click();
        });
        removeModel->click();
        activeCacheDeletionDialogPassed =
                !QFileInfo::exists(path) && !removeModel->isEnabled();
        dialog->reject();
    });
    qputenv("CLOUDVIEWER_DATA_ROOT", pickerCache.path().toUtf8());
    browseModels->click();
    restoreDataRoot();
    activeCacheRemovalPassed =
            cachedModelSelected && activeCacheDeletionDialogPassed &&
            models->currentIndex() == 0 &&
            models->currentText() == QStringLiteral("No Model") &&
            !runButton->isEnabled() && runButton->isHidden() &&
            !QFileInfo::exists(QDir(cacheDirectory).filePath(firstFilename));
    if (!activeCacheRemovalPassed) {
        std::fprintf(stderr,
                     "Removing the selected cached model did not clear the "
                     "selection and inference action\n");
        return 1;
    }
    bool groundingServicePickerPassed = false;
    QTimer::singleShot(0, [&groundingServicePickerPassed]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* search = dialog ? dialog->findChild<QLineEdit*>(
                                        QStringLiteral("AnnotationModelSearch"))
                              : nullptr;
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      QStringLiteral("AnnotationModelCatalog"))
                            : nullptr;
        if (search && tree) {
            search->setText(QStringLiteral("grounding_dino_api"));
            QCoreApplication::processEvents();
            const auto matches =
                    tree->findItems(QStringLiteral("grounding_dino_api"),
                                    Qt::MatchExactly | Qt::MatchRecursive, 0);
            if (matches.size() == 1 && !matches.front()->isHidden()) {
                tree->setCurrentItem(matches.front());
                groundingServicePickerPassed = true;
                dialog->accept();
                return;
            }
        }
        if (dialog) dialog->reject();
    });
    browseModels->click();
    auto* groundingApiMode = window->findChild<QComboBox*>(
            QStringLiteral("GroundingDinoApiMode"));
    auto* groundingApiToken = window->findChild<QPushButton*>(
            QStringLiteral("GroundingDinoApiToken"));
    if (!groundingServicePickerPassed ||
        models->currentText() != QStringLiteral("GroundingDINO (API)") ||
        quantization->currentData().toString() !=
                QStringLiteral("grounding_dino_api") ||
        !groundingApiMode || !groundingApiMode->isVisible() ||
        !groundingApiToken || !groundingApiToken->isVisible()) {
        std::fprintf(stderr,
                     "GroundingDINO API service was not searchable/selectable "
                     "from the model browser\n");
        return 1;
    }
    bool remoteServicePickerPassed = false;
    QTimer::singleShot(0, [&remoteServicePickerPassed]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* search = dialog ? dialog->findChild<QLineEdit*>(
                                        QStringLiteral("AnnotationModelSearch"))
                              : nullptr;
        auto* tree = dialog ? dialog->findChild<QTreeWidget*>(
                                      QStringLiteral("AnnotationModelCatalog"))
                            : nullptr;
        if (search && tree) {
            search->setText(QStringLiteral("remote-server"));
            QCoreApplication::processEvents();
            const auto matches =
                    tree->findItems(QStringLiteral("remote-server"),
                                    Qt::MatchExactly | Qt::MatchRecursive, 0);
            if (matches.size() == 1 && !matches.front()->isHidden()) {
                tree->setCurrentItem(matches.front());
                remoteServicePickerPassed = true;
                dialog->accept();
                return;
            }
        }
        if (dialog) dialog->reject();
    });
    browseModels->click();
    if (!remoteServicePickerPassed ||
        models->currentText() != QStringLiteral("Remote Server") ||
        quantization->currentData().toString() !=
                QStringLiteral("remote-server")) {
        std::fprintf(stderr,
                     "Remote Server service was not searchable/selectable "
                     "from the model browser\n");
        return 1;
    }
    // Every family published by AICore must expose at least one exact GGUF
    // filename in the quantization selector. This catches catalog/UI drift
    // without duplicating the catalog in the plugin test.
    for (int familyIndex = 1; familyIndex < models->count(); ++familyIndex) {
        models->setCurrentIndex(familyIndex);
        QCoreApplication::processEvents();
        if (quantization->count() == 0) {
            std::fprintf(stderr, "Model family has no quantization: %s\n",
                         models->currentText().toLocal8Bit().constData());
            return 1;
        }
        for (int quantIndex = 0; quantIndex < quantization->count();
             ++quantIndex) {
            if (quantization->itemData(quantIndex).toString().isEmpty()) {
                std::fprintf(stderr,
                             "Quantization row has no GGUF filename: %s\n",
                             models->currentText().toLocal8Bit().constData());
                return 1;
            }
        }
    }
    auto* ocrDirection = window->findChild<QCheckBox*>(
            QStringLiteral("AnnotationOcrAngleClassifier"));
    if (!ocrDirection || !ocrDirection->isChecked()) {
        std::fprintf(stderr,
                     "OCR orientation classifier missing or not enabled by "
                     "default\n");
        return 1;
    }
    // The public catalog defines the file set; the real picker must not omit
    // published quantizations, mix recipes or duplicate files. Unpublished
    // recipes retain only local F32 fallback. O(P*C): preset/catalog tables are
    // small and bounded; enumerate independently to verify the UI projection.
    for (int pi = 0; pi < aicore_ocr_preset_count(); ++pi) {
        const auto* preset = aicore_ocr_preset_at(pi);
        if (!preset || !preset->display_name || !preset->rec_stem) return 1;
        const QString family = QString::fromUtf8(preset->display_name);
        QSet<QString> expectedFiles;
        for (int ci = 0; ci < aicore_ocr_model_count(); ++ci) {
            const auto* entry = aicore_ocr_model_at(ci);
            if (!entry || !entry->filename || !entry->role ||
                qstrcmp(entry->role, "rec") != 0)
                continue;
            if (aicore_ocr_preset_by_rec_filename(entry->filename) == preset)
                expectedFiles.insert(QString::fromUtf8(entry->filename));
        }
        if (expectedFiles.isEmpty())
            expectedFiles.insert(QString::fromUtf8(preset->rec_stem) +
                                 QStringLiteral("-f32.gguf"));
        if (models->findText(family) < 0) {
            std::fprintf(stderr, "Missing OCR recipe family: %s\n",
                         qPrintable(family));
            return 1;
        }
        models->setCurrentText(family);
        QSet<QString> actualFiles;
        for (int qi = 0; qi < quantization->count(); ++qi)
            actualFiles.insert(quantization->itemData(qi).toString());
        if (!ocrDirection->isVisible() || actualFiles != expectedFiles ||
            actualFiles.size() != quantization->count()) {
            std::fprintf(
                    stderr,
                    "OCR catalog/picker mismatch: %s actual=%s expected=%s\n",
                    qPrintable(family),
                    qPrintable(QStringList(actualFiles.values()).join(',')),
                    qPrintable(QStringList(expectedFiles.values()).join(',')));
            return 1;
        }
    }
    models->setCurrentText(QStringLiteral("sam3"));
    if (ocrDirection->isVisible()) return 1;
    auto* samOutput = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationGroundingOutput"));
    auto* samCrop = window->findChild<QPushButton*>(
            QStringLiteral("AnnotationGroundingCrop"));
    if (!samOutput || !samCrop) return 1;
    for (const QString& family :
         {QStringLiteral("sam3"), QStringLiteral("sam-hq-vit-l-source-q8"),
          QStringLiteral("sam2.1_hiera_tiny"),
          QStringLiteral("D-FINE-Seg-N (COCO-80)"),
          QStringLiteral("rfdetr-seg-preview-xanylabeling"),
          QStringLiteral("Remote Server"), QStringLiteral("sam3")}) {
        models->setCurrentText(family);
        const bool sam2 = family.startsWith(QStringLiteral("sam2"));
        const bool remote = family == QStringLiteral("Remote Server");
        const bool dfine = family.startsWith(QStringLiteral("D-FINE-Seg"));
        const bool rfdetr = family.startsWith(QStringLiteral("rfdetr-seg"));
        QStringList expectedModes{"rectangle"};
        if (!remote) expectedModes.prepend("polygon");
        if (!remote && !dfine && !rfdetr) expectedModes.append("rotation");
        if (sam2) expectedModes.append("contour");
        QStringList actualModes;
        for (int i = 0; i < samOutput->count(); ++i)
            actualModes.append(samOutput->itemData(i).toString());
        if (samOutput->isVisible() != (!remote && !rfdetr) ||
            actualModes != expectedModes ||
            samOutput->currentData() != (remote ? QStringLiteral("rectangle")
                                                : QStringLiteral("polygon")) ||
            samOutput->findData(QStringLiteral("rectangle")) < 0 ||
            (samOutput->findData(QStringLiteral("rotation")) >= 0) !=
                    (!remote && !dfine && !rfdetr) ||
            (samOutput->findData(QStringLiteral("contour")) >= 0) != sam2 ||
            samCrop->isVisible() != sam2) {
            std::fprintf(stderr, "Output modes differ for %s\n",
                         qPrintable(family));
            return 1;
        }
    }
    models->setCurrentText(QStringLiteral("sam3"));
    if (!samText->isVisible()) {
        std::fprintf(stderr, "SAM 3 text prompt is hidden\n");
        return 1;
    }
    models->setCurrentText(QStringLiteral("sam2.1_hiera_tiny"));
    if (samText->isVisible()) {
        std::fprintf(stderr, "Visual-only SAM model exposes a text prompt\n");
        return 1;
    }
    models->setCurrentText(QStringLiteral("gkd_fullset"));
    if (!samText->isVisible() || textEncoder->isVisible()) return 1;
    models->setCurrentText(QStringLiteral("depth-anything-nested-anyview"));
    if (samText->isVisible() || textEncoder->isVisible() ||
        quantization->findData(QStringLiteral(
                "depth-anything-nested-anyview-q8_0.gguf")) < 0 ||
        quantization->findData(
                QStringLiteral("depth-anything-nested-anyview-q4_k.gguf")) < 0)
        return 1;
    models->setCurrentText(QStringLiteral("yolov8s-world"));
    if (!samText->isVisible() || !textEncoder->isVisible() ||
        textEncoder->findText(QStringLiteral("F16")) < 0)
        return 1;
    models->setCurrentText(QStringLiteral("yoloe-26n-seg-pf"));
    if (samText->isVisible() || textEncoder->isVisible()) return 1;
    QTemporaryDir directory;
    if (!directory.isValid()) return 1;
    const QString imagePath = directory.path() + QStringLiteral("/sample.png");
    const QString sidecarPath =
            directory.path() + QStringLiteral("/sample.json");
    const QString checkedImagePath =
            directory.path() + QStringLiteral("/sample2.png");
    const QString uncheckedImagePath =
            directory.path() + QStringLiteral("/sample3.png");
    QImage image(64, 48, QImage::Format_RGB32);
    image.fill(QColor(80, 120, 140));
    if (!image.save(imagePath) || !image.save(checkedImagePath) ||
        !image.save(uncheckedImagePath))
        return 1;
    QFile checkedSidecar(directory.path() + QStringLiteral("/sample2.json"));
    if (!checkedSidecar.open(QIODevice::WriteOnly) ||
        checkedSidecar.write("{\"checked\":true,\"shapes\":[]}") < 0)
        return 1;
    checkedSidecar.close();
    QJsonObject shape{
            {QStringLiteral("label"), QStringLiteral("vehicle")},
            {QStringLiteral("shape_type"), QStringLiteral("rectangle")},
            {QStringLiteral("points"),
             QJsonArray{QJsonArray{1, 2}, QJsonArray{20, 2}, QJsonArray{20, 30},
                        QJsonArray{1, 30}}},
            {QStringLiteral("score"), 0.92},
            {QStringLiteral("group_id"), 7}};
    QJsonObject document{
            {QStringLiteral("version"), QStringLiteral("4.0.6")},
            {QStringLiteral("imagePath"), QStringLiteral("sample.png")},
            {QStringLiteral("imageData"), QJsonValue::Null},
            {QStringLiteral("shapes"), QJsonArray{shape}},
            {QStringLiteral("tags"),
             QJsonArray{QStringLiteral(" machine "), QStringLiteral("camera"),
                        QStringLiteral("machine"), 12}},
            {QStringLiteral("custom_field"), QStringLiteral("keep")}};
    QFile sidecar(sidecarPath);
    if (!sidecar.open(QIODevice::WriteOnly) ||
        sidecar.write(QJsonDocument(document).toJson()) < 0)
        return 1;
    sidecar.close();

    QAction* save = nullptr;
    QAction* copy = nullptr;
    QAction* paste = nullptr;
    QAction* editLabel = nullptr;
    QAction* labelManager = nullptr;
    QAction* duplicate = nullptr;
    QAction* hideSelected = nullptr;
    QAction* showHidden = nullptr;
    QAction* nextUnchecked = nullptr;
    QAction* poseExport = nullptr;
    QAction* cocoPoseExport = nullptr;
    QAction* maskExport = nullptr;
    QAction* importMenu = nullptr;
    QAction* sam3ArchiveImport = nullptr;
    QAction* sam3Workspace = nullptr;
    QAction* cocoImport = nullptr;
    QAction* group = nullptr;
    QAction* ungroup = nullptr;
    QAction* objectUnion = nullptr;
    QAction* undo = nullptr;
    QAction* motsExport = nullptr;
    QAction* vlmAction = nullptr;
    QAction* openImage = nullptr;
    QAction* openVideo = nullptr;
    QAction* openFolder = nullptr;
    QAction* autoLabel = nullptr;
    QAction* polygonTool = nullptr;
    QAction* brushTool = nullptr;
    QAction* fitImage = nullptr;
    QAction* compareView = nullptr;
    QAction* saveAs = nullptr;
    QAction* closeImage = nullptr;
    QAction* deleteLabelFile = nullptr;
    QAction* deleteImageFile = nullptr;
    QAction* autoLabelPanel = nullptr;
    QAction* zoomOriginal = nullptr;
    QAction* fitWidth = nullptr;
    QAction* showShapes = nullptr;
    QAction* showLabels = nullptr;
    QAction* keepPreviousBrightness = nullptr;
    QAction* keepPreviousContrast = nullptr;
    QAction* autoUseLastLabel = nullptr;
    QAction* createBrush = nullptr;
    QAction* imageTags = nullptr;
    QAction* imageFlagsAction = nullptr;
    QAction* aiDescribe = nullptr;
    QAction* settingsAction = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Save")) save = action;
        if (action->text() == QStringLiteral("Copy objects")) copy = action;
        if (action->text() == QStringLiteral("Paste objects")) paste = action;
        if (action->text() == QStringLiteral("Edit label")) editLabel = action;
        if (action->text() == QStringLiteral("Label Manager"))
            labelManager = action;
        if (action->text() == QStringLiteral("Duplicate objects"))
            duplicate = action;
        if (action->text() == QStringLiteral("Hide selected polygons"))
            hideSelected = action;
        if (action->text() == QStringLiteral("Show hidden polygons"))
            showHidden = action;
        if (action->text() == QStringLiteral("Next Unchecked Image"))
            nextUnchecked = action;
        if (action->text() == QStringLiteral("YOLO Pose")) poseExport = action;
        if (action->text() == QStringLiteral("COCO Keypoints"))
            cocoPoseExport = action;
        if (action->text() == QStringLiteral("MASK")) maskExport = action;
        if (action->text() == QStringLiteral("Upload")) importMenu = action;
        if (action->text() == QStringLiteral("SAM3 tracking archive"))
            sam3ArchiveImport = action;
        if (action->text() == QStringLiteral("Open SAM3 archive workspace"))
            sam3Workspace = action;
        if (action->text() == QStringLiteral("COCO Keypoints"))
            cocoImport = action;
        if (action->text() == QStringLiteral("Group selected shapes"))
            group = action;
        if (action->text() == QStringLiteral("Ungroup selected shapes"))
            ungroup = action;
        if (action->text() == QStringLiteral("Union selected objects"))
            objectUnion = action;
        if (action->text() == QStringLiteral("Undo")) undo = action;
        if (action->text() == QStringLiteral("MOTS")) motsExport = action;
        if (action->text() == QStringLiteral("VLM-R1 OVD")) vlmAction = action;
        if (action->text() == QStringLiteral("Open File")) openImage = action;
        if (action->text() == QStringLiteral("Open Video")) openVideo = action;
        if (action->text() == QStringLiteral("Open Dir")) openFolder = action;
        if (action->text() == QStringLiteral("Auto Run")) autoLabel = action;
        if (action->text() == QStringLiteral("Polygon")) polygonTool = action;
        if (action->text() == QStringLiteral("Brush edit")) brushTool = action;
        if (action->text() == QStringLiteral("Fit Window")) fitImage = action;
        if (action->text() == QStringLiteral("Compare View"))
            compareView = action;
        if (action->text() == QStringLiteral("Save As")) saveAs = action;
        if (action->text() == QStringLiteral("Close")) closeImage = action;
        if (action->text() == QStringLiteral("Delete File"))
            deleteLabelFile = action;
        if (action->text() == QStringLiteral("Delete Image File"))
            deleteImageFile = action;
        if (action->text() == QStringLiteral("Auto Labeling"))
            autoLabelPanel = action;
        if (action->text() == QStringLiteral("Original Size"))
            zoomOriginal = action;
        if (action->text() == QStringLiteral("Fit Width")) fitWidth = action;
        if (action->text() == QStringLiteral("Show Shapes"))
            showShapes = action;
        if (action->text() == QStringLiteral("Show Labels"))
            showLabels = action;
        if (action->text() == QStringLiteral("Keep Previous Brightness"))
            keepPreviousBrightness = action;
        if (action->text() == QStringLiteral("Keep Previous Contrast"))
            keepPreviousContrast = action;
        if (action->text() == QStringLiteral("Auto use last label"))
            autoUseLastLabel = action;
        if (action->text() == QStringLiteral("Create Brush Polygons"))
            createBrush = action;
        if (action->text() == QStringLiteral("Image Tags")) imageTags = action;
        if (action->text() == QStringLiteral("Image Flags"))
            imageFlagsAction = action;
        if (action->text() == QStringLiteral("AI Describe"))
            aiDescribe = action;
        if (action->objectName() == QStringLiteral("AnnotationSettings"))
            settingsAction = action;
    }
    // Source lifecycle state binding: commands that depend on an image or
    // the file list start disabled before any image is opened.
    QAction* nextImage = nullptr;
    QAction* prevImage = nullptr;
    QAction* markChecked = nullptr;
    QAction* zoomIn = nullptr;
    QAction* zoomOut = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Next Image")) nextImage = action;
        if (action->text() == QStringLiteral("Prev Image")) prevImage = action;
        if (action->text() == QStringLiteral("Mark as Checked"))
            markChecked = action;
        if (action->text() == QStringLiteral("Zoom In")) zoomIn = action;
        if (action->text() == QStringLiteral("Zoom Out")) zoomOut = action;
    }
    if (!nextImage || !prevImage || !markChecked || !zoomIn || !zoomOut ||
        save->isEnabled() || nextImage->isEnabled() || prevImage->isEnabled() ||
        nextUnchecked->isEnabled() || markChecked->isEnabled() ||
        deleteLabelFile->isEnabled() || saveAs->isEnabled() ||
        fitImage->isEnabled() || fitWidth->isEnabled() || zoomIn->isEnabled() ||
        zoomOut->isEnabled() || zoomOriginal->isEnabled() ||
        !closeImage->isEnabled()) {
        std::fprintf(stderr, "Image commands must start disabled\n");
        return 1;
    }
    // The focus-free review popup shows the source loop messages without
    // stealing canvas focus, and Ctrl+Q quits through the close confirmation.
    auto* reviewPopup = window->findChild<QWidget*>(
            QStringLiteral("AnnotationReviewPopup"));
    QAction* loopThrough = nullptr;
    QAction* quitAction = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Loop Through Labels"))
            loopThrough = action;
        if (action->text() == QStringLiteral("Quit")) quitAction = action;
    }
    Q_UNUSED(loopThrough);
    if (!reviewPopup || !loopThrough || !quitAction ||
        quitAction->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_Q)) {
        std::fprintf(stderr,
                     "Review popup or quit action missing: popup=%p loop=%p "
                     "quit=%p\n",
                     (void*)reviewPopup, (void*)loopThrough, (void*)quitAction);
        return 1;
    }
    if (!reviewPopup->windowFlags().testFlag(Qt::WindowDoesNotAcceptFocus) ||
        !reviewPopup->windowFlags().testFlag(Qt::WindowTransparentForInput)) {
        std::fprintf(stderr,
                     "Review popup must be focus-free and click-through\n");
        return 1;
    }
    const bool imageOpened =
            QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                      Q_ARG(QString, imagePath));
    QMenu* uploadMenu = importMenu ? importMenu->menu() : nullptr;
    QMenu* exportMenu = nullptr;
    for (QAction* action : window->menuBar()->actions()) {
        if (action->text() == QStringLiteral("Export")) {
            exportMenu = action->menu();
            break;
        }
    }
    const auto menuHasIcons = [](QMenu* menu) {
        if (!menu) return false;
        for (QAction* action : menu->actions()) {
            if (!action->isSeparator() && action->icon().isNull()) return false;
        }
        return true;
    };
    // The implemented template uploads keep their official names, icons
    // and tooltips but are now enabled.
    const auto enabledUpload = [uploadMenu](const QString& objectName) {
        if (!uploadMenu) return false;
        for (QAction* action : uploadMenu->actions()) {
            if (action->objectName() == objectName)
                return action->isEnabled() && !action->icon().isNull() &&
                       !action->toolTip().isEmpty();
        }
        return false;
    };
    if (!save || !copy || !paste || !editLabel || !labelManager || !duplicate ||
        !hideSelected || !showHidden || !nextUnchecked || !poseExport ||
        !cocoPoseExport || !maskExport || !importMenu || !sam3ArchiveImport ||
        !sam3Workspace || !cocoImport || !group || !ungroup || !objectUnion ||
        !undo || !motsExport || !vlmAction || !openImage || !openVideo ||
        !openFolder || !autoLabel || !polygonTool || !brushTool || !fitImage ||
        !compareView || !saveAs || !closeImage || !deleteLabelFile ||
        !deleteImageFile || !autoLabelPanel || !zoomOriginal || !fitWidth ||
        !showShapes || !showLabels || !imageTags || !keepPreviousBrightness ||
        !keepPreviousContrast || !autoUseLastLabel || !createBrush ||
        !autoUseLastLabel->isCheckable() || !imageFlagsAction ||
        imageFlagsAction->icon().isNull() || !aiDescribe ||
        aiDescribe->icon().isNull() || aiDescribe->toolTip().isEmpty() ||
        imageFlagsAction->toolTip() !=
                QStringLiteral("Upload Custom Image Flags File") ||
        !settingsAction ||
        settingsAction->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_0) ||
        !keepPreviousBrightness->isCheckable() ||
        !keepPreviousContrast->isCheckable() || !menuHasIcons(uploadMenu) ||
        !menuHasIcons(exportMenu) ||
        !enabledUpload(QStringLiteral("AnnotationUploadLabelFlags")) ||
        !enabledUpload(QStringLiteral("AnnotationUploadAttributes")) ||
        !enabledUpload(QStringLiteral("AnnotationUploadLabelClasses")) ||
        !enabledUpload(QStringLiteral("AnnotationImportMmgd")) ||
        !imageOpened) {
        std::fprintf(
                stderr,
                "Action/data contract failed: save=%p copy=%p paste=%p edit=%p "
                "label=%p duplicate=%p hide=%p show=%p next=%p pose=%p coco=%p "
                "mask=%p import=%p archive=%p workspace=%p group=%p ungroup=%p "
                "union=%p undo=%p mots=%p vlm=%p openImage=%p openVideo=%p "
                "openFolder=%p auto=%p polygon=%p brush=%p fit=%p compare=%p "
                "saveAs=%p close=%p deleteLabel=%p deleteImage=%p panel=%p "
                "zoom=%p fitWidth=%p showShapes=%p showLabels=%p tags=%p "
                "brightness=%p contrast=%p last=%p createBrush=%p settings=%p "
                "imageOpened=%d\n",
                static_cast<void*>(save), static_cast<void*>(copy),
                static_cast<void*>(paste), static_cast<void*>(editLabel),
                static_cast<void*>(labelManager), static_cast<void*>(duplicate),
                static_cast<void*>(hideSelected),
                static_cast<void*>(showHidden),
                static_cast<void*>(nextUnchecked),
                static_cast<void*>(poseExport),
                static_cast<void*>(cocoPoseExport),
                static_cast<void*>(maskExport), static_cast<void*>(importMenu),
                static_cast<void*>(sam3ArchiveImport),
                static_cast<void*>(sam3Workspace), static_cast<void*>(group),
                static_cast<void*>(ungroup), static_cast<void*>(objectUnion),
                static_cast<void*>(undo), static_cast<void*>(motsExport),
                static_cast<void*>(vlmAction), static_cast<void*>(openImage),
                static_cast<void*>(openVideo), static_cast<void*>(openFolder),
                static_cast<void*>(autoLabel), static_cast<void*>(polygonTool),
                static_cast<void*>(brushTool), static_cast<void*>(fitImage),
                static_cast<void*>(compareView), static_cast<void*>(saveAs),
                static_cast<void*>(closeImage),
                static_cast<void*>(deleteLabelFile),
                static_cast<void*>(deleteImageFile),
                static_cast<void*>(autoLabelPanel),
                static_cast<void*>(zoomOriginal), static_cast<void*>(fitWidth),
                static_cast<void*>(showShapes), static_cast<void*>(showLabels),
                static_cast<void*>(imageTags),
                static_cast<void*>(keepPreviousBrightness),
                static_cast<void*>(keepPreviousContrast),
                static_cast<void*>(autoUseLastLabel),
                static_cast<void*>(createBrush),
                static_cast<void*>(settingsAction), imageOpened);
        return 1;
    }
    // After opening an image the lifecycle-bound commands become available;
    // the fixture image has a sidecar and shapes, so Delete File and Save As
    // follow it too.
    if (!nextImage->isEnabled() || !prevImage->isEnabled() ||
        !nextUnchecked->isEnabled() || !markChecked->isEnabled() ||
        !fitImage->isEnabled() || !fitWidth->isEnabled() ||
        !zoomIn->isEnabled() || !zoomOut->isEnabled() ||
        !zoomOriginal->isEnabled() || !save->isEnabled() ||
        !saveAs->isEnabled() || !closeImage->isEnabled() ||
        !deleteImageFile->isEnabled() || !deleteLabelFile->isEnabled()) {
        std::fprintf(stderr,
                     "Image lifecycle state binding failed after load: "
                     "next=%d prev=%d nextU=%d mark=%d fit=%d fitW=%d "
                     "zoomIn=%d zoomOut=%d zoomOrg=%d save=%d saveAs=%d "
                     "close=%d delImg=%d delLabel=%d\n",
                     nextImage->isEnabled(), prevImage->isEnabled(),
                     nextUnchecked->isEnabled(), markChecked->isEnabled(),
                     fitImage->isEnabled(), fitWidth->isEnabled(),
                     zoomIn->isEnabled(), zoomOut->isEnabled(),
                     zoomOriginal->isEnabled(), save->isEnabled(),
                     saveAs->isEnabled(), closeImage->isEnabled(),
                     deleteImageFile->isEnabled(),
                     deleteLabelFile->isEnabled());
        return 1;
    }
    auto* visualizationVideo = window->findChild<QAction*>(
            QStringLiteral("AnnotationVisualizationVideoAction"));
    if (!visualizationVideo) return 1;
#ifdef QAL_TEST_EXPECT_VISUALIZATION_VIDEO
    if (!visualizationVideo->isEnabled()) {
        std::fprintf(stderr,
                     "visualization video action disabled with an encoder\n");
        return 1;
    }
#endif
    if (visualizationVideo->isEnabled()) {
        if (!sidecar.open(QIODevice::ReadOnly)) return 1;
        const QByteArray annotationBeforeExport = sidecar.readAll();
        sidecar.close();
        for (int pass = 0; pass < 2; ++pass) {
            const QString videoPath = directory.filePath(
                    QStringLiteral("visualization-%1.mp4").arg(pass));
            bool controlsMatch = false;
            QTimer::singleShot(0, [&]() {
                auto* dialog = qobject_cast<QDialog*>(
                        QApplication::activeModalWidget());
                if (!dialog ||
                    dialog->objectName() !=
                            QStringLiteral("AnnotationVisualizationVideo"))
                    return;
                auto* fps =
                        dialog->findChild<QSpinBox*>("VisualizationVideoFps");
                auto* rectangle = dialog->findChild<QCheckBox*>(
                        "VisualizationType_rectangle");
                auto* skip =
                        dialog->findChild<QCheckBox*>("VisualizationSkipEmpty");
                auto* destination =
                        dialog->findChild<QLineEdit*>("VisualizationVideoPath");
                auto* layout = qobject_cast<QVBoxLayout*>(dialog->layout());
                auto* shapeGrid = dialog->findChild<QGridLayout*>(
                        "VisualizationVideoShapeGrid");
                auto* optionGrid = dialog->findChild<QGridLayout*>(
                        "VisualizationVideoOptionGrid");
                int shapeRow = -1, shapeColumn = -1;
                int skipRow = -1, skipColumn = -1;
                int rowSpan = 0, columnSpan = 0;
                auto* cuboid = dialog->findChild<QCheckBox*>(
                        "VisualizationType_cuboid");
                if (auto* grid = qobject_cast<QGridLayout*>(shapeGrid)) {
                    const int index = cuboid ? grid->indexOf(cuboid) : -1;
                    if (index >= 0)
                        grid->getItemPosition(index, &shapeRow, &shapeColumn,
                                              &rowSpan, &columnSpan);
                }
                if (auto* grid = qobject_cast<QGridLayout*>(optionGrid)) {
                    const int index = skip ? grid->indexOf(skip) : -1;
                    if (index >= 0)
                        grid->getItemPosition(index, &skipRow, &skipColumn,
                                              &rowSpan, &columnSpan);
                }
                auto* ok =
                        dialog->findChild<QPushButton*>("VisualizationVideoOk");
                auto* cancel = dialog->findChild<QPushButton*>(
                        "VisualizationVideoCancel");
                const QString sourceDefaultPath =
                        QDir::cleanPath(directory.path() +
                                        QStringLiteral("/../visualizations/") +
                                        QFileInfo(directory.path()).fileName() +
                                        QStringLiteral("_visualization.mp4"));
                controlsMatch =
                        fps && rectangle && skip && destination && layout &&
                        dialog->minimumWidth() == 520 &&
                        layout->contentsMargins() == QMargins(24, 24, 24, 24) &&
                        layout->spacing() == 16 && shapeRow == 2 &&
                        shapeColumn == 2 && skipRow == 2 && skipColumn == 1 &&
                        ok && cancel && ok->text() == QStringLiteral("OK") &&
                        cancel->text() == QStringLiteral("Cancel") &&
                        dialog->findChild<QLabel*>(
                                "VisualizationVideoOptionsTitle") &&
                        fps->value() == 25 && fps->minimum() == 1 &&
                        fps->maximum() == 120 && !rectangle->isChecked() &&
                        !skip->isChecked() &&
                        destination->text() == sourceDefaultPath;
                if (!controlsMatch) {
                    dialog->reject();
                    return;
                }
                const QString artifacts =
                        QString::fromLocal8Bit(qgetenv("QAL_UI_ARTIFACT_DIR"));
                if (!artifacts.isEmpty() && pass == 0) {
                    QDir output(artifacts);
                    output.mkpath(QStringLiteral("."));
                    dialog->grab().save(output.filePath(
                            QStringLiteral("visualization-video.png")));
                    QJsonArray widgets;
                    for (auto* widget : dialog->findChildren<QWidget*>()) {
                        QString text;
                        if (auto* label = qobject_cast<QLabel*>(widget))
                            text = label->text();
                        if (auto* button =
                                    qobject_cast<QAbstractButton*>(widget))
                            text = button->text();
                        if (text.isEmpty() &&
                            !qobject_cast<QLineEdit*>(widget) &&
                            !qobject_cast<QSpinBox*>(widget))
                            continue;
                        const QPoint position = widget->mapTo(dialog, QPoint());
                        widgets.append(QJsonObject{
                                {"kind", widget->metaObject()->className()},
                                {"text", text},
                                {"x", position.x()},
                                {"y", position.y()},
                                {"width", widget->width()},
                                {"height", widget->height()},
                                {"font", widget->font().toString()}});
                    }
                    QFile geometry(output.filePath(QStringLiteral(
                            "visualization-video-geometry.json")));
                    if (geometry.open(QIODevice::WriteOnly))
                        geometry.write(
                                QJsonDocument(
                                        QJsonObject{
                                                {"qt", qVersion()},
                                                {"width", dialog->width()},
                                                {"height", dialog->height()},
                                                {"widgets", widgets}})
                                        .toJson());
                }
                rectangle->setChecked(true);
                skip->setChecked(pass == 0);
                fps->setValue(pass == 0 ? 25 : 17);
                destination->setText(videoPath);
                ok->click();
            });
            visualizationVideo->trigger();
            QFile video(videoPath);
            if (!controlsMatch || !video.open(QIODevice::ReadOnly)) {
                std::fprintf(stderr,
                             "visualization video dialog/export failed\n");
                return 1;
            }
            const QByteArray encoded = video.readAll();
            const int sampleTable = encoded.indexOf("stsz");
            if (!encoded.contains("ftyp") || sampleTable < 0 ||
                sampleTable + 16 > encoded.size() ||
                qFromBigEndian<quint32>(reinterpret_cast<const uchar*>(
                        encoded.constData() + sampleTable + 12)) !=
                        quint32(pass == 0 ? 1 : 3)) {
                std::fprintf(stderr,
                             "visualization skip-empty/frame count mismatch\n");
                return 1;
            }
        }
        if (!sidecar.open(QIODevice::ReadOnly) ||
            sidecar.readAll() != annotationBeforeExport) {
            std::fprintf(stderr,
                         "visualization export modified annotation document\n");
            return 1;
        }
        sidecar.close();
    } else if (!visualizationVideo->toolTip().contains(
                       QStringLiteral("unavailable"))) {
        return 1;
    }
    // Selection-driven enable states: one rectangle sidecar shape exists.
    QAction* copyCoordinates = nullptr;
    QAction* loopSelect = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->objectName() == QStringLiteral("AnnotationCopyCoordinates"))
            copyCoordinates = action;
        if (action->text() == QStringLiteral("Loop Select Labels"))
            loopSelect = action;
    }
    if (!copyCoordinates || copyCoordinates->isEnabled() || !loopSelect) {
        std::fprintf(
                stderr,
                "Copy Coordinates must start disabled without a selection\n");
        return 1;
    }
    auto* objectList = window->findChild<QListWidget*>(
            QStringLiteral("AnnotationObjects"));
    if (!objectList || objectList->count() != 1) {
        std::fprintf(stderr, "Object list missing for selection contract\n");
        return 1;
    }
    objectList->setCurrentRow(0);
    QCoreApplication::processEvents();
    if (!copyCoordinates->isEnabled()) {
        std::fprintf(stderr, "Copy Coordinates did not follow the selection\n");
        return 1;
    }
    copyCoordinates->trigger();
    if (QApplication::clipboard()->text() != QStringLiteral("[1, 2, 20, 30]")) {
        std::fprintf(
                stderr, "Copy Coordinates payload mismatch: %s\n",
                QApplication::clipboard()->text().toLocal8Bit().constData());
        return 1;
    }
    // Label dialog fixture: exec() opens a nested loop, so a queued timer
    // exercises sort/completion/accept from inside it.
    QTimer::singleShot(0, window, [window]() {
        QDialog* modal =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        // Upstream LabelDialog sets no window title; identify by objectName.
        if (!modal || modal->objectName() != QStringLiteral("LabelDialog")) {
            std::fprintf(stderr, "Label dialog fixture: dialog missing\n");
            if (modal) modal->reject();
            return;
        }
        auto* list = modal->findChild<QListWidget*>(
                QStringLiteral("AnnotationLabelDialogList"));
        QLineEdit* edit = nullptr;
        QLineEdit* groupEdit = nullptr;
        QLineEdit* linkingInput = nullptr;
        for (auto* lineEdit : modal->findChildren<QLineEdit*>()) {
            const QString placeholder = lineEdit->placeholderText();
            if (placeholder == QStringLiteral("Enter object label"))
                edit = lineEdit;
            else if (placeholder == QStringLiteral("Group ID"))
                groupEdit = lineEdit;
            else if (placeholder ==
                     QStringLiteral("Enter linking, e.g., [0,1]"))
                linkingInput = lineEdit;
        }
        if (!list || list->count() != 1 ||
            list->item(0)->text() != QStringLiteral("vehicle")) {
            std::fprintf(stderr, "Label dialog fixture: list content wrong\n");
            modal->reject();
            return;
        }
        // Upstream completion: the label list is never filtered by typing;
        // a completer on the edit provides startswith/contains completion.
        if (!edit || !edit->completer()) {
            std::fprintf(
                    stderr,
                    "Label dialog fixture: label edit/completer missing\n");
            modal->reject();
            return;
        }
        edit->setText(QStringLiteral("veh"));
        if (list->count() != 1) {
            std::fprintf(stderr,
                         "Label dialog fixture: list must not filter on "
                         "typing\n");
            modal->reject();
            return;
        }
        edit->setText(QStringLiteral("vehicle"));
        // Upstream pop_up fields: Group ID prefilled from the shape, the
        // linking input plus Add button, a 50px description field and the
        // useDifficult checkbox next to the icon-bearing OK/Cancel buttons.
        QPushButton* okButton = nullptr;
        QPushButton* cancelButton = nullptr;
        QPushButton* addButton = nullptr;
        QRadioButton* missedRadio = nullptr;
        QCheckBox* difficult = nullptr;
        for (auto* button : modal->findChildren<QPushButton*>()) {
            if (button->text() == QStringLiteral("OK")) okButton = button;
            if (button->text() == QStringLiteral("Cancel"))
                cancelButton = button;
            if (button->text() == QStringLiteral("Add")) addButton = button;
        }
        for (auto* radio : modal->findChildren<QRadioButton*>())
            if (radio->text() == QStringLiteral("Missed")) missedRadio = radio;
        for (auto* box : modal->findChildren<QCheckBox*>())
            if (box->text() == QStringLiteral("useDifficult")) difficult = box;
        auto* description = modal->findChild<QTextEdit*>();
        auto* linkingList = modal->findChild<QListWidget*>(
                QString(), Qt::FindDirectChildrenOnly);
        auto* labelPanel =
                modal->findChild<QFrame*>(QStringLiteral("labelChoicesPanel"));
        const auto margins = modal->layout()->contentsMargins();
        if (!groupEdit || groupEdit->text() != QStringLiteral("7") ||
            !linkingInput || !addButton || !description ||
            description->height() != 50 || !difficult ||
            difficult->isChecked() || !okButton || !cancelButton ||
            okButton->icon().isNull() || cancelButton->icon().isNull() ||
            !linkingList || linkingList->isVisible() || !missedRadio ||
            !labelPanel || list->parentWidget() != labelPanel ||
            edit->height() != 24 || okButton->height() != 24 ||
            !labelPanel->styleSheet().contains(
                    QStringLiteral("border-radius: 8px")) ||
            !modal->styleSheet().contains(QStringLiteral("min-width: 72px")) ||
            okButton->y() <= missedRadio->y() ||
            okButton->x() != missedRadio->x() || margins.left() != 10 ||
            margins.top() != 10) {
            std::fprintf(stderr,
                         "Label dialog fixture: upstream layout mismatch\n");
            modal->reject();
            return;
        }
        // Context round trip: add a linking pair and flip useDifficult,
        // keeping the shape's group id untouched.
        linkingInput->setText(QStringLiteral("[0,1]"));
        addButton->click();
        difficult->setChecked(true);
        if (linkingList->count() != 1 || linkingList->isHidden()) {
            std::fprintf(stderr,
                         "Label dialog fixture: linking pair not added\n");
            modal->reject();
            return;
        }
        const QString artifactDir =
                QString::fromLocal8Bit(qgetenv("QAL_UI_ARTIFACT_DIR"));
        if (!artifactDir.isEmpty()) {
            QDir dir(artifactDir);
            dir.mkpath(QStringLiteral("."));
            modal->grab().save(
                    dir.filePath(QStringLiteral("label-dialog.png")));
        }
        modal->accept();
    });
    editLabel->trigger();
    QCoreApplication::processEvents();
    {
        QDialog* leftover =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (leftover &&
            leftover->objectName() == QStringLiteral("LabelDialog")) {
            std::fprintf(stderr, "Label dialog fixture: dialog stayed open\n");
            leftover->reject();
            return 1;
        }
    }
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonObject contextShape = QJsonDocument::fromJson(sidecar.readAll())
                                             .object()
                                             .value(QStringLiteral("shapes"))
                                             .toArray()
                                             .at(0)
                                             .toObject();
    sidecar.close();
    if (contextShape.value(QStringLiteral("group_id")).toInt() != 7 ||
        contextShape.value(QStringLiteral("difficult")).toBool() != true ||
        contextShape.value(QStringLiteral("kie_linking")).toArray() !=
                QJsonArray{QJsonValue(QJsonArray{0, 1})}) {
        std::fprintf(stderr,
                     "Label dialog context did not persist to the sidecar: "
                     "%s\n",
                     QJsonDocument(contextShape)
                             .toJson(QJsonDocument::Compact)
                             .constData());
        return 1;
    }
    // Second pass: Delete removes the selected linking pair and clearing
    // useDifficult restores the serialized defaults (toJson fills the
    // labelme-style default fields explicitly).
    QTimer::singleShot(0, window, [window]() {
        QDialog* modal =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!modal || modal->objectName() != QStringLiteral("LabelDialog")) {
            if (modal) modal->reject();
            return;
        }
        auto* linkingList = modal->findChild<QListWidget*>(
                QString(), Qt::FindDirectChildrenOnly);
        QCheckBox* difficult = nullptr;
        for (auto* box : modal->findChildren<QCheckBox*>())
            if (box->text() == QStringLiteral("useDifficult")) difficult = box;
        if (!linkingList || linkingList->isHidden() ||
            linkingList->count() != 1 || !difficult ||
            !difficult->isChecked()) {
            std::fprintf(stderr,
                         "Label dialog fixture: context not restored\n");
            modal->reject();
            return;
        }
        linkingList->setCurrentRow(0);
        QKeyEvent deletePress(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier);
        QApplication::sendEvent(modal, &deletePress);
        difficult->setChecked(false);
        if (linkingList->count() != 0) {
            std::fprintf(stderr,
                         "Label dialog fixture: Delete kept the linking "
                         "pair\n");
            modal->reject();
            return;
        }
        modal->accept();
    });
    editLabel->trigger();
    QCoreApplication::processEvents();
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonObject clearedShape = QJsonDocument::fromJson(sidecar.readAll())
                                             .object()
                                             .value(QStringLiteral("shapes"))
                                             .toArray()
                                             .at(0)
                                             .toObject();
    sidecar.close();
    if (clearedShape.contains(QStringLiteral("kie_linking")) ||
        clearedShape.value(QStringLiteral("difficult")).toBool() != false ||
        !clearedShape.value(QStringLiteral("description"))
                 .toString()
                 .isEmpty() ||
        clearedShape.value(QStringLiteral("group_id")).toInt() != 7) {
        std::fprintf(stderr,
                     "Label dialog defaults must return to the serialized "
                     "defaults: %s\n",
                     QJsonDocument(clearedShape).toJson().constData());
        return 1;
    }
    // Loop Select Labels walks the object list and clears the selection at
    // the end, matching the source loop_select_labels behavior.
    loopSelect->trigger();
    QCoreApplication::processEvents();
    if (objectList->selectedItems().size() != 1) {
        std::fprintf(stderr, "Loop Select Labels did not select the object\n");
        return 1;
    }
    loopSelect->trigger();
    QCoreApplication::processEvents();
    if (!objectList->selectedItems().isEmpty()) {
        std::fprintf(
                stderr,
                "Loop Select Labels did not clear the selection at the end\n");
        return 1;
    }
    for (const auto& name : {QStringLiteral("AnnotationOpenChatbot"),
                             QStringLiteral("AnnotationOpenVQA")}) {
        auto* action = window->findChild<QAction*>(name);
        if (!action || !action->isEnabled() || action->icon().isNull())
            return 1;
        action->trigger();
        QCoreApplication::processEvents();
        auto* dialog = window->findChild<QDialog*>(
                name.endsWith("VQA") ? QStringLiteral("AnnotationVQA")
                                     : QStringLiteral("AnnotationChatbot"));
        if (!dialog || !dialog->isVisible()) return 1;
        auto* address = dialog->findChild<QLineEdit*>("ChatAddress");
        auto* temperature =
                dialog->findChild<QDoubleSpinBox*>("ChatTemperature");
        auto* tokens = dialog->findChild<QSpinBox*>("ChatMaxTokens");
        if (!address || address->text() != "http://localhost:11434/v1" ||
            !temperature || temperature->value() != 1 || !tokens ||
            tokens->value() != 0)
            return 1;
        dialog->close();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    }
    // Upstream Ctrl+4 opens its dedicated PaddleOCR document workspace.
    {
        QAction* paddleOcr = window->findChild<QAction*>(
                QStringLiteral("AnnotationOpenPaddleOCR"));
        if (!paddleOcr || !paddleOcr->isEnabled() ||
            paddleOcr->icon().isNull()) {
            std::fprintf(stderr,
                         "PaddleOCR toolbar entry must be live with an icon\n");
            return 1;
        }
        paddleOcr->trigger();
        auto* dialog = window->findChild<QDialog*>(
                QStringLiteral("AnnotationPaddleOCR"));
        if (!dialog || !dialog->isVisible() ||
            dialog->minimumSize() != QSize(1200, 760) ||
            !dialog->findChild<QListWidget*>(QStringLiteral("PpocrRecords"))) {
            std::fprintf(stderr,
                         "PaddleOCR entry must open its dedicated document "
                         "workspace\n");
            return 1;
        }
        const QDir documents(QDir(settingsDir.path())
                                     .filePath("xanylabeling_data/paddleocr"));
        auto* records = dialog->findChild<QListWidget*>("PpocrRecords");
        if (!records || !documents.exists("files") ||
            !documents.exists("jsons") || records->count() != 1 ||
            records->item(0)->data(Qt::UserRole).isValid() ||
            records->item(0)->flags() != Qt::NoItemFlags) {
            std::fprintf(stderr,
                         "PaddleOCR must use the configured work directory "
                         "without importing user history\n");
            return 1;
        }
        paddleOcr->trigger();
        if (window->findChildren<QDialog*>(
                          QStringLiteral("AnnotationPaddleOCR"))
                    .size() != 1)
            return 1;
        dialog->close();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    }
    // The zh_CN catalog is embedded in the plugin resources and translates
    // the core menu set; untranslated entries fall back to the source text.
    {
        QTranslator catalog;
        const bool loaded = catalog.load(QStringLiteral(
                ":/qAnyLabeling/translations/qanylabeling_zh_CN.qm"));
        const QString translated =
                loaded ? catalog.translate("AnnotationWindow", "File")
                       : QString();
        if (!loaded || translated != QStringLiteral("文件") ||
            catalog.translate("PointCloudWindow", "Assign semantic") !=
                    QStringLiteral("赋予语义类别") ||
            catalog.translate("PointCloudTaskDialog", "Create task") !=
                    QStringLiteral("创建任务") ||
            catalog.translate("AnnotationChat", "Model settings") !=
                    QStringLiteral("模型设置") ||
            catalog.translate("ChatServiceClient", "Chat request timed out.") !=
                    QStringLiteral("聊天请求超时。")) {
            std::fprintf(
                    stderr,
                    "zh_CN translation catalog failed to load: "
                    "exists=%d size=%lld translated=[%s]\n",
                    QFile::exists(QStringLiteral(":/qAnyLabeling/translations/"
                                                 "qanylabeling_zh_CN.qm")),
                    QFileInfo(QStringLiteral(":/qAnyLabeling/translations/"
                                             "qanylabeling_zh_CN.qm"))
                            .size(),
                    translated.toUtf8().constData());
            return 1;
        }
    }
    if (qgetenv("QANYLABELING_HOLD_WINDOW") == QByteArrayLiteral("1")) {
        QTimer::singleShot(300, window, [window]() {
            const QByteArray screenshot = qgetenv("QANYLABELING_SCREENSHOT");
            if (!screenshot.isEmpty())
                window->grab().save(QString::fromLocal8Bit(screenshot));
            QTimer::singleShot(300, qApp, &QCoreApplication::quit);
        });
        return app.exec();
    }
    auto* recentMenu =
            window->findChild<QMenu*>(QStringLiteral("AnnotationRecentMenu"));
    if (!recentMenu || recentMenu->actions().isEmpty()) {
        std::fprintf(stderr, "Recent image menu was not initialized\n");
        return 1;
    }
    auto& shortcuts = ecvKeySequences::instance();
    QMainWindow hostWindow;
    QAction hostGlobal(QStringLiteral("Host global"), &hostWindow);
    hostWindow.addAction(&hostGlobal);
    hostGlobal.setShortcut(QKeySequence("Ctrl+Alt+F12"));
    hostGlobal.setShortcutContext(Qt::ApplicationShortcut);
    if (!shortcuts.registerCommand("tests.qany.host-global", &hostGlobal,
                                   "Host")) {
        std::fprintf(stderr, "Unable to register host-global test action\\n");
        return 1;
    }
    hostWindow.show();
    window->activateWindow();
    QCoreApplication::processEvents();
    if (hostGlobal.shortcutContext() != Qt::ApplicationShortcut) {
        std::fprintf(stderr, "Host action shortcut context changed\\n");
        return 1;
    }
    const QString saveId = save->property("shortcutCommandId").toString();
    const auto originalBindings = shortcuts.bindings();
    auto candidate = originalBindings;
    candidate[saveId] = {QKeySequence("Ctrl+Alt+F12")};
    QStringList shortcutErrors;
    if (shortcuts.applyBindings(candidate, &shortcutErrors, false) ||
        shortcuts.bindings() != originalBindings) {
        std::fprintf(stderr, "Central plugin/host conflict was not atomic\n");
        return 1;
    }
    candidate[saveId] = {QKeySequence("Ctrl+Alt+8")};
    if (!shortcuts.applyBindings(candidate, &shortcutErrors)) {
        std::fprintf(stderr, "Central plugin remap rejected: %s\n",
                     shortcutErrors.join("; ").toUtf8().constData());
        return 1;
    }
    bool settingsDialogReady = false;
    QString requestedPlugin;
    const auto requestConnection = QObject::connect(
            &shortcuts, &ecvKeySequences::shortcutSettingsRequested, window,
            [&requestedPlugin](const QString& plugin) {
                requestedPlugin = plugin;
            });
    QTimer::singleShot(0, window, [&settingsDialogReady] {
        for (QWidget* widget : QApplication::topLevelWidgets()) {
            auto* dialog = qobject_cast<QDialog*>(widget);
            if (!dialog || dialog->objectName() != "AnnotationSettingsDialog")
                continue;
            auto* radius = dialog->findChild<QSpinBox*>(
                    "AnnotationSettingsBrushRadius");
            auto* opacity = dialog->findChild<QSlider*>(
                    "AnnotationSettingsMaskOpacity");
            auto* scores = dialog->findChild<QCheckBox*>(
                    "AnnotationSettingsShowScores");
            auto* files = dialog->findChild<QCheckBox*>(
                    "AnnotationSettingsFileListEditable");
            auto* configure = dialog->findChild<QPushButton*>(
                    "AnnotationConfigureShortcuts");
            auto* navigation = dialog->findChild<QListWidget*>(
                    "AnnotationSettingsNavigation");
            auto* buttons = dialog->findChild<QDialogButtonBox*>();
            if (!radius || !opacity || !scores || !files || !configure ||
                !navigation || navigation->count() != 4 || !buttons ||
                dialog->minimumSize() != QSize(920, 600) ||
                dialog->findChild<QTableWidget*>("AnnotationShortcutTable")) {
                dialog->reject();
                return;
            }
            configure->click();
            radius->setValue(33);
            opacity->setValue(61);
            scores->setChecked(false);
            files->setChecked(true);
            settingsDialogReady = true;
            buttons->button(QDialogButtonBox::Ok)->click();
        }
    });
    settingsAction->trigger();
    QObject::disconnect(requestConnection);
    auto* configuredRadius =
            window->findChild<QSpinBox*>("AnnotationBrushRadius");
    auto* configuredOpacity = window->findChild<QSlider*>("AnnotationOpacity");
    if (!settingsDialogReady ||
        requestedPlugin != "cvcorp.cloudviewer.plugin.qAnyLabeling" ||
        !configuredRadius || configuredRadius->value() != 33 ||
        !configuredOpacity || configuredOpacity->value() != 100 ||
        QSettings().value("qAnyLabeling/brushRadius") != 33 ||
        QSettings().value("qAnyLabeling/maskOpacity") != 61 ||
        QSettings().value("qAnyLabeling/showScores").toBool() ||
        !QSettings().value("qAnyLabeling/fileListCheckboxEditable").toBool() ||
        shortcuts.bindings().value(saveId) != candidate.value(saveId) ||
        hostGlobal.shortcutContext() != Qt::ApplicationShortcut ||
        QSettings().contains("qAnyLabeling/shortcuts/save")) {
        std::fprintf(stderr, "Unified shortcut/settings integration failed\n");
        return 1;
    }
    QAction* showScoresAction = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Show Scores")) {
            showScoresAction = action;
            break;
        }
    }
    if (!showScoresAction || showScoresAction->isChecked()) {
        std::fprintf(stderr, "Canvas display action ignored settings\n");
        return 1;
    }
    showScoresAction->setChecked(true);
    if (!QSettings()
                 .value(QStringLiteral("qAnyLabeling/showScores"))
                 .toBool()) {
        std::fprintf(stderr, "Canvas display action was not persisted\n");
        return 1;
    }
    bool restoredDisplayState = false;
    QTimer::singleShot(0, window, [&restoredDisplayState] {
        for (QWidget* widget : QApplication::topLevelWidgets()) {
            auto* dialog = qobject_cast<QDialog*>(widget);
            if (!dialog || dialog->objectName() !=
                                   QStringLiteral("AnnotationSettingsDialog"))
                continue;
            auto* showScores = dialog->findChild<QCheckBox*>(
                    QStringLiteral("AnnotationSettingsShowScores"));
            restoredDisplayState = showScores && showScores->isChecked();
            dialog->accept();
        }
    });
    settingsAction->trigger();
    if (!restoredDisplayState) return 1;
    const QString blockedSettingsPath =
            settingsDir.path() + QStringLiteral("/not-a-directory");
    QFile blockedSettings(blockedSettingsPath);
    if (!blockedSettings.open(QIODevice::WriteOnly)) return 1;
    blockedSettings.close();
    const auto beforeFailedSave = shortcuts.bindings();
    const auto persistedBindings = QSettings().value("Shortcuts/commands-v2");
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       blockedSettingsPath);
    candidate = beforeFailedSave;
    candidate[saveId] = {QKeySequence("Ctrl+Alt+6")};
    const bool rejectedWrite =
            !shortcuts.applyBindings(candidate, &shortcutErrors);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settingsDir.path());
    if (!rejectedWrite || shortcuts.bindings() != beforeFailedSave ||
        QSettings().value("Shortcuts/commands-v2") != persistedBindings) {
        std::fprintf(stderr,
                     "Failed central settings write changed bindings\n");
        return 1;
    }
    if (!shortcuts.applyBindings(originalBindings, &shortcutErrors)) return 1;
    auto* flagList = window->findChild<QListWidget*>(
            QStringLiteral("AnnotationImageFlags"));
    auto* flagsDock =
            window->findChild<QDockWidget*>(QStringLiteral("ImageFlags"));
    if (!flagList || !flagsDock || !flagsDock->isHidden() ||
        window->findChild<QToolButton*>(
                QStringLiteral("AnnotationAddImageFlag")) ||
        window->findChild<QToolButton*>(
                QStringLiteral("AnnotationRemoveImageFlag")))
        return 1;
    const QString imageFlagsPath =
            directory.path() + QStringLiteral("/image_flags.txt");
    QFile imageFlagsFile(imageFlagsPath);
    if (!imageFlagsFile.open(QIODevice::WriteOnly) ||
        imageFlagsFile.write("occluded\nverified\n") !=
                QByteArrayLiteral("occluded\nverified\n").size())
        return 1;
    imageFlagsFile.close();
    QTimer::singleShot(0, window, [imageFlagsPath] {
        for (QWidget* widget : QApplication::topLevelWidgets()) {
            auto* dialog = qobject_cast<QFileDialog*>(widget);
            if (!dialog) continue;
            qtCompatFileDialogSelectAndAccept(dialog, imageFlagsPath);
        }
    });
    imageFlagsAction->trigger();
    if (!flagsDock->isVisible() || flagList->count() != 2 ||
        flagList->item(0)->text() != QStringLiteral("occluded") ||
        flagList->item(1)->text() != QStringLiteral("verified") ||
        flagList->item(0)->checkState() != Qt::Unchecked ||
        flagList->item(1)->checkState() != Qt::Unchecked) {
        std::fprintf(stderr, "Image flag template import failed\n");
        return 1;
    }
    flagList->item(0)->setCheckState(Qt::Checked);
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const bool storedFlag = QJsonDocument::fromJson(sidecar.readAll())
                                    .object()
                                    .value(QStringLiteral("flags"))
                                    .toObject()
                                    .value(QStringLiteral("occluded"))
                                    .toBool();
    sidecar.close();
    if (!storedFlag) {
        std::fprintf(stderr, "Checked image flag was not saved\n");
        return 1;
    }
    // Classification is a view of the main document flags: category changes
    // must preserve geometry and unrelated sidecar fields under auto-save.
    auto* classifierAction = window->findChild<QAction*>(
            QStringLiteral("AnnotationImageClassifierAction"));
    bool classifierReady = false;
    int classifierStage = 0;
    QTimer::singleShot(
            0, window,
            [&classifierReady, &classifierStage, save, window, &directory]() {
                classifierStage = 1;
                auto* files = window->findChild<QListWidget*>(
                        QStringLiteral("AnnotationFiles"));
                auto* dialog = qobject_cast<QDialog*>(
                        QApplication::activeModalWidget());
                if (!dialog ||
                    dialog->objectName() !=
                            QStringLiteral("AnnotationImageClassifier"))
                    return;
                auto* multi = dialog->findChild<QPushButton*>(
                        QStringLiteral("ClassifierMultiClass"));
                auto* many = dialog->findChild<QPushButton*>(
                        QStringLiteral("ClassifierMultiLabel"));
                auto* search = dialog->findChild<QLineEdit*>(
                        QStringLiteral("ClassifierSearch"));
                auto* filename = dialog->findChild<QLabel*>(
                        QStringLiteral("ClassifierFilename"));
                const auto expectedTitle = [&](bool labeled) {
                    return QStringLiteral("%1 (%2/%3)%4")
                            .arg(QFileInfo(files->currentItem()
                                                   ->data(Qt::UserRole)
                                                   .toString())
                                         .fileName())
                            .arg(files->currentRow() + 1)
                            .arg(files->count())
                            .arg(labeled ? QStringLiteral(" \u2705")
                                         : QStringLiteral(" \u274c"));
                };
                const auto categories = dialog->findChildren<QCheckBox*>(
                        QStringLiteral("ClassifierCategory"));
                if (!multi || !multi->isChecked() || !many || !search ||
                    !filename || !files || !files->currentItem() ||
                    categories.size() != 2 ||
                    filename->text() != expectedTitle(true)) {
                    dialog->reject();
                    return;
                }
                classifierStage = 2;
                categories[1]->setChecked(true);
                if (categories[0]->isChecked() || !categories[1]->isChecked()) {
                    dialog->reject();
                    return;
                }
                categories[1]->setChecked(false);
                if (filename->text() != expectedTitle(false)) {
                    dialog->reject();
                    return;
                }
                categories[1]->setChecked(true);
                if (filename->text() != expectedTitle(true)) {
                    dialog->reject();
                    return;
                }
                classifierStage = 3;
                many->click();
                categories[0]->setChecked(true);
                if (!categories[0]->isChecked() ||
                    !categories[1]->isChecked()) {
                    dialog->reject();
                    return;
                }
                classifierStage = 4;
                search->setText(QStringLiteral("verified missing"));
                if (!categories[0]->isHidden() || !categories[1]->isHidden()) {
                    dialog->reject();
                    return;
                }
                search->setText(QStringLiteral("verified"));
                if (!categories[0]->isHidden() || categories[1]->isHidden()) {
                    dialog->reject();
                    return;
                }
                search->clear();
                classifierStage = 5;
                save->trigger();
                auto* page = dialog->findChild<QLineEdit*>(
                        QStringLiteral("ClassifierPage"));
                if (!page || files->count() < 2) {
                    dialog->reject();
                    return;
                }
                // Upstream jump_to_page: the Return key opens the typed page.
                const auto jumpToPage = [page](int number) {
                    page->setText(QString::number(number));
                    QMetaObject::invokeMethod(page, "returnPressed");
                };
                const int originalPage = page->text().toInt();
                classifierStage = 6;
                jumpToPage(originalPage == 1 ? 2 : 1);
                if (files->currentRow() + 1 == originalPage) {
                    dialog->reject();
                    return;
                }
                classifierStage = 7;
                jumpToPage(originalPage);
                if (files->currentRow() + 1 != originalPage ||
                    !categories[0]->isChecked() ||
                    !categories[1]->isChecked() ||
                    filename->text() != expectedTitle(true)) {
                    dialog->reject();
                    return;
                }
                QTimer::singleShot(0, dialog, [] {
                    if (auto* question = qobject_cast<QMessageBox*>(
                                QApplication::activeModalWidget()))
                        question->button(QMessageBox::Yes)->click();
                });
                classifierStage = 8;
                multi->click();
                if (!multi->isChecked()) {
                    dialog->reject();
                    return;
                }
                classifierStage = 9;
                const QString exportPath =
                        directory.path() + QStringLiteral("/classified");
                if (!QDir().mkpath(exportPath)) {
                    dialog->reject();
                    return;
                }
                QTimer::singleShot(0, dialog, [exportPath] {
                    if (auto* chooser = qobject_cast<QFileDialog*>(
                                QApplication::activeModalWidget())) {
                        chooser->setDirectory(exportPath);
                        qtCompatFileDialogSelectAndAccept(
                                chooser, exportPath, [] {
                                    if (auto* message = qobject_cast<
                                                QMessageBox*>(
                                                QApplication::
                                                        activeModalWidget()))
                                        message->accept();
                                });
                    }
                });
                auto* exportButton = dialog->findChild<QPushButton*>(
                        QStringLiteral("ClassifierExport"));
                if (!exportButton) {
                    dialog->reject();
                    return;
                }
                classifierStage = 10;
                exportButton->click();
                classifierStage = 11;
                const QString sourceName = files->currentItem()->text();
                if (!QFileInfo::exists(exportPath +
                                       QStringLiteral("/occluded/") +
                                       sourceName)) {
                    dialog->reject();
                    return;
                }
                classifierReady = true;
                dialog->accept();
            });
    if (!classifierAction || !classifierAction->isEnabled()) return 1;
    classifierAction->trigger();
    if (!classifierReady) {
        std::fprintf(
                stderr,
                "Image Classifier interaction contract failed at stage %d\n",
                classifierStage);
        return 1;
    }
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonObject classifiedDocument =
            QJsonDocument::fromJson(sidecar.readAll()).object();
    sidecar.close();
    const QJsonObject classifiedFlags =
            classifiedDocument.value(QStringLiteral("flags")).toObject();
    if (!classifiedFlags.value(QStringLiteral("occluded")).toBool() ||
        !classifiedFlags.value(QStringLiteral("verified")).toBool() ||
        classifiedDocument.value(QStringLiteral("shapes"))
                .toArray()
                .isEmpty()) {
        std::fprintf(stderr,
                     "Classifier must save flags without losing shapes\n");
        return 1;
    }
    if (!deleteLabelFile->isEnabled()) {
        std::fprintf(stderr, "Delete File did not follow the saved sidecar\n");
        return 1;
    }
    saveWithImageData->setChecked(true);
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonValue embeddedImage =
            QJsonDocument::fromJson(sidecar.readAll())
                    .object()
                    .value(QStringLiteral("imageData"));
    sidecar.close();
    saveWithImageData->setChecked(false);
    if (!embeddedImage.isString() || embeddedImage.toString().isEmpty()) {
        std::fprintf(stderr, "Embedded image data was not saved\n");
        return 1;
    }
    // Upstream widgets/image_tags_widget.py contract: rounded flow chips
    // with inline round action buttons, inline add/edit editors and a batch
    // selection mode (no full-width button row, no QListWidget).
    auto* tags = window->findChild<QFrame*>(QStringLiteral("imageTagsPanel"));
    // The plugin is loaded through QPluginLoader, so reach the tag model
    // via the meta object instead of linking the widget class.
    const auto tagTexts = [tags]() {
        QStringList list;
        if (tags)
            QMetaObject::invokeMethod(tags, "tags",
                                      Q_RETURN_ARG(QStringList, list));
        return list;
    };
    // render() rebuilds the buttons on every mode change, so look them up
    // fresh instead of caching pointers across interactions.
    const auto tagButton = [tags](const char* name) {
        return tags ? tags->findChild<QPushButton*>(QLatin1String(name))
                    : nullptr;
    };
    const auto tagChip = [tags](const QString& text) -> QFrame* {
        if (!tags) return nullptr;
        const auto chips =
                tags->findChildren<QFrame*>(QStringLiteral("imageTagChip"));
        for (QFrame* chip : chips)
            if (chip->accessibleName() == text) return chip;
        return nullptr;
    };
    const auto clickChip = [](QFrame* chip) {
        const QPointF center(chip->width() / 2.0, chip->height() / 2.0);
        QMouseEvent press(QEvent::MouseButtonPress, center, Qt::LeftButton,
                          Qt::LeftButton, Qt::NoModifier);
        QMouseEvent release(QEvent::MouseButtonRelease, center, Qt::LeftButton,
                            Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(chip, &press);
        QApplication::sendEvent(chip, &release);
    };
    QPushButton* addTag = tagButton("addImageTagButton");
    QPushButton* batchTags = tagButton("batchDeleteImageTagsButton");
    QPushButton* copyTags = tagButton("copyAllImageTagsButton");
    const auto chips =
            tags ? tags->findChildren<QFrame*>(QStringLiteral("imageTagChip"))
                 : QList<QFrame*>();
    bool chipGeometry = chips.size() == 2;
    for (QFrame* chip : chips)
        chipGeometry = chipGeometry && chip->minimumHeight() == 28 &&
                       chip->maximumHeight() == 28 &&
                       chip->styleSheet().contains(
                               QStringLiteral("border-radius: 14px"));
    if (!tags || !addTag || !batchTags || !copyTags ||
        !imageTags->isChecked() || !tags->isVisible() ||
        imageTags->shortcut() !=
                QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_T) ||
        tagTexts() != QStringList{QStringLiteral("machine"),
                                  QStringLiteral("camera")} ||
        !chipGeometry || addTag->minimumSize() != QSize(28, 28) ||
        addTag->maximumSize() != QSize(28, 28) ||
        window->findChild<QCheckBox*>(QStringLiteral("AnnotationChecked"))) {
        std::fprintf(stderr,
                     "Image tag panel failed: panel=%p add=%p batch=%p "
                     "copy=%p checked=%d visible=%d shortcut=%s count=%d\n",
                     static_cast<void*>(tags), static_cast<void*>(addTag),
                     static_cast<void*>(batchTags),
                     static_cast<void*>(copyTags), imageTags->isChecked(),
                     tags && tags->isVisible(),
                     imageTags->shortcut().toString().toLocal8Bit().constData(),
                     tags ? tagTexts().size() : -1);
        return 1;
    }
    // Capture the bottom tag bar in idle / hover / batch states for the
    // layout-alignment visual record (offscreen grab). QEvent::Enter/Leave
    // drives QWidget::enterEvent/leaveEvent on both Qt5 and Qt6.
    {
        const QString artifactDir =
                QString::fromLocal8Bit(qgetenv("QAL_UI_ARTIFACT_DIR"));
        const QDir dir(artifactDir.isEmpty() ? QDir::tempPath() : artifactDir);
        dir.mkpath(QStringLiteral("."));
        const auto grabTags = [&](const QString& name) {
            QApplication::processEvents();
            tags->grab().save(dir.filePath(name));
        };
        grabTags(QStringLiteral("image-tags-idle.png"));
        if (!chips.isEmpty()) {
            QEvent enter(QEvent::Enter);
            QApplication::sendEvent(chips.first(), &enter);
            grabTags(QStringLiteral("image-tags-hover.png"));
            QEvent leave(QEvent::Leave);
            QApplication::sendEvent(chips.first(), &leave);
            QApplication::processEvents();
        }
        if (batchTags) {
            batchTags->click();
            QApplication::processEvents();
            QFrame* firstChip = tagChip(QStringLiteral("machine"));
            if (firstChip) clickChip(firstChip);
            grabTags(QStringLiteral("image-tags-batch.png"));
            QPushButton* cancel = tagButton("imageTagsCancelButton");
            if (cancel) cancel->click();
            QApplication::processEvents();
        }
    }
    // Upstream central layout order: canvas RoundedPanel, then the inline
    // CompareViewSlider, then the image-tags panel; the slider stays hidden
    // until a compare directory is opened.
    {
        auto* canvasPanel =
                window->findChild<QFrame*>(QStringLiteral("sidebarPanel"));
        auto* compareBar = window->findChild<QWidget*>(
                QStringLiteral("CompareViewSlider"));
        QLayout* centralLayout =
                tags->parentWidget() ? tags->parentWidget()->layout() : nullptr;
        if (!canvasPanel || !compareBar || compareBar->isVisible() ||
            !centralLayout || centralLayout->indexOf(canvasPanel) < 0 ||
            centralLayout->indexOf(canvasPanel) >=
                    centralLayout->indexOf(compareBar) ||
            centralLayout->indexOf(compareBar) >=
                    centralLayout->indexOf(tags)) {
            std::fprintf(stderr, "Central canvas/compare/tags order failed\n");
            return 1;
        }
    }
    addTag->click();
    QApplication::processEvents();
    auto* tagInput =
            tags->findChild<QLineEdit*>(QStringLiteral("imageTagEditor"));
    if (!tagInput || !tagInput->isVisible() ||
        tagInput->text() != QStringLiteral("tag")) {
        std::fprintf(stderr, "Image tag default value failed\n");
        return 1;
    }
    tagInput->setText(QStringLiteral("  inspected  "));
    QKeyEvent acceptAdd(QEvent::KeyPress, Qt::Key_Return, Qt::NoModifier);
    QApplication::sendEvent(tagInput, &acceptAdd);
    QApplication::processEvents();
    if (tagTexts() != QStringList{QStringLiteral("machine"),
                                  QStringLiteral("camera"),
                                  QStringLiteral("inspected")}) {
        std::fprintf(stderr, "Image tag add failed: count=%d\n",
                     tagTexts().size());
        return 1;
    }
    QFrame* inspectedChip = tagChip(QStringLiteral("inspected"));
    if (!inspectedChip) {
        std::fprintf(stderr, "Image tag chip missing after add\n");
        return 1;
    }
    const QPointF chipCenter(inspectedChip->width() / 2.0,
                             inspectedChip->height() / 2.0);
    QMouseEvent editClick(QEvent::MouseButtonDblClick, chipCenter,
                          Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(inspectedChip, &editClick);
    QApplication::processEvents();
    auto* tagEditor =
            tags->findChild<QLineEdit*>(QStringLiteral("imageTagEditor"));
    if (!tagEditor || tagEditor->text() != QStringLiteral("inspected") ||
        tagEditor->hasSelectedText()) {
        std::fprintf(stderr, "Image tag inline editor did not open\n");
        return 1;
    }
    tagEditor->setText(QStringLiteral("reviewed"));
    QKeyEvent acceptTag(QEvent::KeyPress, Qt::Key_Return, Qt::NoModifier);
    QApplication::sendEvent(tagEditor, &acceptTag);
    QApplication::processEvents();
    if (tagTexts() != QStringList{QStringLiteral("machine"),
                                  QStringLiteral("camera"),
                                  QStringLiteral("reviewed")}) {
        std::fprintf(stderr, "Image tag rename failed\n");
        return 1;
    }
    tagButton("copyAllImageTagsButton")->click();
    if (QApplication::clipboard()->text() !=
        QStringLiteral("machine,camera,reviewed")) {
        std::fprintf(stderr, "Image tag copy failed\n");
        return 1;
    }
    tagButton("batchDeleteImageTagsButton")->click();
    QApplication::processEvents();
    QPushButton* selectAll = tagButton("imageTagsSelectAllButton");
    QPushButton* deleteSelected = tagButton("imageTagsDeleteSelectedButton");
    QPushButton* cancelBatch = tagButton("imageTagsCancelButton");
    if (tagButton("addImageTagButton") || !selectAll || !deleteSelected ||
        !cancelBatch || selectAll->text() != QStringLiteral("Select All") ||
        deleteSelected->text() != QStringLiteral("Delete") ||
        deleteSelected->isEnabled() ||
        cancelBatch->text() != QStringLiteral("Cancel")) {
        std::fprintf(stderr, "Image tag batch mode did not start\n");
        return 1;
    }
    QFrame* machineChip = tagChip(QStringLiteral("machine"));
    if (!machineChip) {
        std::fprintf(stderr, "Image tag chip missing in batch mode\n");
        return 1;
    }
    clickChip(machineChip);
    if (!deleteSelected->isEnabled()) {
        std::fprintf(stderr, "Image tag batch selection was not registered\n");
        return 1;
    }
    // The selected chip paints a strikethrough across its text; grabbing
    // before/after deselection proves the batch rendering changed.
    const QImage struckThrough = machineChip->grab().toImage();
    clickChip(machineChip);
    if (deleteSelected->isEnabled()) {
        std::fprintf(stderr, "Image tag batch deselection failed\n");
        return 1;
    }
    if (struckThrough == machineChip->grab().toImage()) {
        std::fprintf(stderr, "Image tag batch selection was not rendered\n");
        return 1;
    }
    clickChip(machineChip);
    cancelBatch->click();
    QApplication::processEvents();
    if (!tagButton("addImageTagButton") ||
        tagButton("imageTagsSelectAllButton") || tagTexts().size() != 3) {
        std::fprintf(stderr, "Image tag batch mode did not cancel\n");
        return 1;
    }
    tagButton("batchDeleteImageTagsButton")->click();
    QApplication::processEvents();
    clickChip(tagChip(QStringLiteral("machine")));
    QTimer::singleShot(0, window, [] {
        for (QWidget* widget : QApplication::topLevelWidgets()) {
            if (auto* dialog = qobject_cast<QMessageBox*>(widget))
                dialog->button(QMessageBox::Yes)->click();
        }
    });
    tagButton("imageTagsDeleteSelectedButton")->click();
    if (tagTexts() !=
        QStringList{QStringLiteral("camera"), QStringLiteral("reviewed")}) {
        std::fprintf(stderr, "Image tag delete failed: count=%d\n",
                     tagTexts().size());
        return 1;
    }
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonObject tagged =
            QJsonDocument::fromJson(sidecar.readAll()).object();
    sidecar.close();
    if (tagged.value(QStringLiteral("tags")).toArray() !=
                QJsonArray{QStringLiteral("camera"),
                           QStringLiteral("reviewed")} ||
        tagged.value(QStringLiteral("custom_field")).toString() !=
                QStringLiteral("keep")) {
        std::fprintf(stderr, "Image tag save failed\n");
        return 1;
    }
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, imagePath)) ||
        tagTexts() != QStringList{QStringLiteral("camera"),
                                  QStringLiteral("reviewed")}) {
        std::fprintf(stderr, "Image tag reopen failed\n");
        return 1;
    }
    tagButton("addImageTagButton")->click();
    QApplication::processEvents();
    tagInput = tags->findChild<QLineEdit*>(QStringLiteral("imageTagEditor"));
    if (!tagInput || tagInput->text() != QStringLiteral("tag") ||
        !tagInput->isVisible()) {
        std::fprintf(stderr, "Image tag default value failed\n");
        return 1;
    }
    QKeyEvent escape(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QApplication::sendEvent(tagInput, &escape);
    QApplication::processEvents();
    if (tags->findChild<QLineEdit*>(QStringLiteral("imageTagEditor")) ||
        tagTexts().size() != 2) {
        std::fprintf(stderr, "Image tag Escape cancel failed\n");
        return 1;
    }
    tagButton("addImageTagButton")->click();
    QApplication::processEvents();
    tagInput = tags->findChild<QLineEdit*>(QStringLiteral("imageTagEditor"));
    if (!tagInput) {
        std::fprintf(stderr, "Image tag editor missing before switch\n");
        return 1;
    }
    tagInput->setText(QStringLiteral("pending-switch"));
    QTimer::singleShot(0, window, [] {
        for (QWidget* widget : QApplication::topLevelWidgets()) {
            if (auto* dialog = qobject_cast<QMessageBox*>(widget))
                dialog->button(QMessageBox::Save)->click();
        }
    });
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, checkedImagePath)) ||
        tags->findChild<QLineEdit*>(QStringLiteral("imageTagEditor")) ||
        !tagTexts().isEmpty() || !imageTags->isChecked()) {
        // Upstream v4.2.1 keeps the image-tags panel visible by default;
        // switching to a tag-less image clears the tags but not the panel.
        std::fprintf(stderr,
                     "Image tag switch failed: count=%d checked=%d "
                     "visible=%d\n",
                     tagTexts().size(), imageTags->isChecked(),
                     tags->isVisible());
        return 1;
    }
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonArray switchedTags = QJsonDocument::fromJson(sidecar.readAll())
                                            .object()
                                            .value(QStringLiteral("tags"))
                                            .toArray();
    sidecar.close();
    if (switchedTags != QJsonArray{QStringLiteral("camera"),
                                   QStringLiteral("reviewed"),
                                   QStringLiteral("pending-switch")}) {
        std::fprintf(stderr, "Pending image tag was lost on image switch\n");
        return 1;
    }
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, imagePath)) ||
        tagTexts().size() != 3 || !imageTags->isChecked()) {
        std::fprintf(stderr, "Image tag switch-back failed\n");
        return 1;
    }
    // Let the flow layout place the rebuilt chips before reading geometry.
    QApplication::processEvents();
    // Drag reorder through the real drop path: dropping chip 0 past the
    // last chip moves it to the end (upstream mime contract).
    auto* tagScroll = tags->findChild<QScrollArea*>();
    QFrame* lastChip = tagChip(QStringLiteral("pending-switch"));
    if (!tagScroll || !tagScroll->widget() || !lastChip) {
        std::fprintf(stderr, "Image tag drop target missing\n");
        return 1;
    }
    const QPoint dropPoint = lastChip->geometry().bottomRight() + QPoint(8, 8);
    QMimeData tagMime;
    tagMime.setData(QStringLiteral("application/x-xanylabeling-image-tag"),
                    QByteArrayLiteral("0"));
    // QApplication only routes a drop to a widget that accepted the enter.
    QDragEnterEvent tagEnter(dropPoint, Qt::MoveAction, &tagMime,
                             Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(tagScroll->widget(), &tagEnter);
    if (!tagEnter.isAccepted()) {
        std::fprintf(stderr, "Image tag drag was not accepted\n");
        return 1;
    }
    QDropEvent tagDrop(QPointF(dropPoint), Qt::MoveAction, &tagMime,
                       Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(tagScroll->widget(), &tagDrop);
    QApplication::processEvents();
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonArray reorderedTags = QJsonDocument::fromJson(sidecar.readAll())
                                             .object()
                                             .value(QStringLiteral("tags"))
                                             .toArray();
    sidecar.close();
    if (reorderedTags != QJsonArray{QStringLiteral("reviewed"),
                                    QStringLiteral("pending-switch"),
                                    QStringLiteral("camera")}) {
        std::fprintf(stderr, "Image tag reorder was not saved\n");
        return 1;
    }
    // Upstream kTagMaxRows=3: the bar caps at 3*28+2*6=96px and scrolls
    // vertically instead of growing without bound.
    QStringList manyTags;
    for (int i = 0; i < 24; ++i) manyTags << QStringLiteral("tag-%1").arg(i);
    QMetaObject::invokeMethod(tags, "setTags", Q_ARG(QStringList, manyTags));
    tags->setFixedWidth(180);
    QApplication::processEvents();
    if (tagScroll->maximumHeight() > 96) {
        std::fprintf(stderr, "Image tag bar exceeded the 3-row cap: %d\n",
                     tagScroll->maximumHeight());
        return 1;
    }
    tags->setMinimumWidth(0);
    tags->setMaximumWidth(QWIDGETSIZE_MAX);
    const QStringList restoredTags{QStringLiteral("reviewed"),
                                   QStringLiteral("pending-switch"),
                                   QStringLiteral("camera")};
    QMetaObject::invokeMethod(tags, "setTags",
                              Q_ARG(QStringList, restoredTags));
    QApplication::processEvents();
    if (editLabel->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_E) ||
        editLabel->shortcutContext() != Qt::WindowShortcut ||
        labelManager->shortcut() != QKeySequence(Qt::ALT | Qt::Key_L) ||
        labelManager->shortcutContext() != Qt::WindowShortcut ||
        openImage->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_I) ||
        openVideo->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_O) ||
        openFolder->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_U) ||
        autoLabel->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_B) ||
        duplicate->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_D) ||
        hideSelected->shortcut() != QKeySequence(Qt::Key_S) ||
        showHidden->shortcut() != QKeySequence(Qt::Key_W) ||
        polygonTool->shortcut() != QKeySequence(Qt::Key_P) ||
        brushTool->shortcut() != QKeySequence(Qt::SHIFT | Qt::Key_B) ||
        fitImage->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_F) ||
        compareView->shortcut() !=
                QKeySequence(Qt::CTRL | Qt::ALT | Qt::Key_C) ||
        saveAs->shortcut() != QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_S) ||
        closeImage->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_W) ||
        deleteLabelFile->shortcut() !=
                QKeySequence(Qt::CTRL | Qt::Key_Delete) ||
        deleteImageFile->shortcut() !=
                QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Delete) ||
        autoLabelPanel->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_A) ||
        zoomOriginal->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_Equal) ||
        fitWidth->shortcut() !=
                QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_F) ||
        showShapes->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_H) ||
        showLabels->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_L) ||
        autoUseLastLabel->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_Y) ||
        createBrush->shortcut() != QKeySequence(Qt::CTRL | Qt::Key_N) ||
        polygonTool->shortcutContext() != Qt::WindowShortcut ||
        brushTool->shortcutContext() != Qt::WindowShortcut ||
        openVideo->shortcutContext() != Qt::WindowShortcut ||
        autoUseLastLabel->shortcutContext() != Qt::WindowShortcut ||
        createBrush->shortcutContext() != Qt::WindowShortcut ||
        duplicate->shortcutContext() != Qt::WindowShortcut ||
        hideSelected->shortcutContext() != Qt::WindowShortcut ||
        showHidden->shortcutContext() != Qt::WindowShortcut) {
        std::fprintf(stderr, "Source-compatible annotation shortcuts failed\n");
        return 1;
    }
    auto* objects = window->findChild<QListWidget*>(
            QStringLiteral("AnnotationObjects"));
    auto* toolbarScroll = window->findChild<QScrollArea*>(
            QStringLiteral("AnnotationToolbarScrollArea"));
    auto* canvasScroll = window->findChild<QScrollArea*>(
            QStringLiteral("AnnotationCanvasScrollArea"));
    auto* workspaceSplitter = window->findChild<QSplitter*>(
            QStringLiteral("AnnotationWorkspaceSplitter"));
    auto* rightSidebar = window->findChild<QWidget*>(
            QStringLiteral("AnnotationRightSidebar"));
    auto* sidebarToggle = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationSidebarToggle"));
    auto* annotationToolbar =
            window->findChild<QToolBar*>(QStringLiteral("AnnotationToolbar"));
    // Upstream toolbar_scroll_area(): the strip is 26px tall and grows by
    // six pixels only while the horizontal scrollbar has a live range.
    const int expectedStripHeight =
            toolbarScroll
                    ? 26 + (toolbarScroll->horizontalScrollBar()->maximum() >
                                            toolbarScroll->horizontalScrollBar()
                                                    ->minimum()
                                    ? 6
                                    : 0)
                    : -1;
    if (!toolbarScroll || toolbarScroll->height() != expectedStripHeight ||
        toolbarScroll->viewport()->height() < 26 ||
        toolbarScroll->horizontalScrollBar()->sizeHint().height() != 6 ||
        !canvasScroll || !workspaceSplitter || !rightSidebar ||
        !sidebarToggle || !rightSidebar->isVisible() ||
        sidebarToggle->width() != 26 || !annotationToolbar ||
        annotationToolbar->orientation() != Qt::Horizontal) {
        std::fprintf(stderr,
                     "Upstream workspace layout failed to initialize: "
                     "stripHeight=%d expected=%d\n",
                     toolbarScroll ? toolbarScroll->height() : -1,
                     expectedStripHeight);
        return 1;
    }
    // Upstream hides the instruction label and builds the strip from fixed
    // 26x26 cells with a 2px gap (widgets/toolbar.py).
    auto* instructionLabel = window->findChild<QLabel*>(
            QStringLiteral("AnnotationInstructions"));
    QToolButton* firstToolCell = nullptr;
    for (QAction* action : annotationToolbar->actions()) {
        if (action->isSeparator()) continue;
        firstToolCell = qobject_cast<QToolButton*>(
                annotationToolbar->widgetForAction(action));
        if (firstToolCell) break;
    }
    if (!instructionLabel || instructionLabel->isVisible() || !firstToolCell ||
        firstToolCell->width() != 26 || firstToolCell->height() != 26 ||
        annotationToolbar->layout()->spacing() != 2) {
        std::fprintf(stderr,
                     "Upstream tool strip metrics failed to initialize: "
                     "instruction=%p visible=%d cell=%p size=%dx%d "
                     "spacing=%d\n",
                     static_cast<void*>(instructionLabel),
                     instructionLabel ? instructionLabel->isVisible() : -1,
                     static_cast<void*>(firstToolCell),
                     firstToolCell ? firstToolCell->width() : -1,
                     firstToolCell ? firstToolCell->height() : -1,
                     annotationToolbar->layout()->spacing());
        return 1;
    }
    // Visual record of the aligned tool strip (offscreen grab).
    {
        const QString artifactDir =
                QString::fromLocal8Bit(qgetenv("QAL_UI_ARTIFACT_DIR"));
        if (!artifactDir.isEmpty()) {
            QDir dir(artifactDir);
            dir.mkpath(QStringLiteral("."));
            QApplication::processEvents();
            annotationToolbar->grab().save(
                    dir.filePath(QStringLiteral("toolbar-strip.png")));
        }
    }
    QStringList toolbarIds;
    for (QAction* action : annotationToolbar->actions()) {
        const QVariant id = action->property("qAnyToolbarId");
        if (id.isValid()) toolbarIds.append(id.toString());
    }
    const QStringList upstreamToolbarIds = {
            QStringLiteral("open_dir"),
            QStringLiteral("jump_next_images"),
            QStringLiteral("open_next"),
            QStringLiteral("open_prev"),
            QStringLiteral("jump_prev_images"),
            QStringLiteral("save"),
            QStringLiteral("delete_file"),
            QStringLiteral("tool_polygon"),
            QStringLiteral("create_brush_polygon"),
            QStringLiteral("tool_magic_wand"),
            QStringLiteral("tool_rectangle"),
            QStringLiteral("tool_cuboid"),
            QStringLiteral("tool_rotation"),
            QStringLiteral("tool_quadrilateral"),
            QStringLiteral("tool_circle"),
            QStringLiteral("tool_line"),
            QStringLiteral("tool_point"),
            QStringLiteral("tool_linestrip"),
            QStringLiteral("edit_brush_mode"),
            QStringLiteral("tool_edit"),
            QStringLiteral("create_relation"),
            QStringLiteral("delete_polygon"),
            QStringLiteral("undo"),
            QStringLiteral("loop_thru_labels"),
            QStringLiteral("loop_select_labels"),
            QStringLiteral("select_toggle_shapes"),
            QStringLiteral("fit_image"),
            QStringLiteral("fit_width"),
            QStringLiteral("auto_label"),
            QStringLiteral("auto_run"),
            QStringLiteral("group_selected_shapes"),
            QStringLiteral("ungroup_selected_shapes")};
    if (toolbarIds.size() < upstreamToolbarIds.size() ||
        toolbarIds.mid(0, upstreamToolbarIds.size()) != upstreamToolbarIds) {
        std::fprintf(stderr, "Upstream toolbar action order drifted: %s\n",
                     toolbarIds.join(QStringLiteral(", "))
                             .toLocal8Bit()
                             .constData());
        return 1;
    }
    for (const QString& id : upstreamToolbarIds) {
        bool found = false;
        for (QAction* action : annotationToolbar->actions()) {
            if (action->property("qAnyToolbarId").toString() != id) continue;
            found = true;
            if (action->icon().isNull()) {
                std::fprintf(stderr, "Upstream toolbar icon missing: %s\n",
                             id.toLocal8Bit().constData());
                return 1;
            }
            break;
        }
        if (!found) {
            std::fprintf(stderr, "Upstream toolbar action missing: %s\n",
                         id.toLocal8Bit().constData());
            return 1;
        }
    }
    auto* zoomWidget = window->findChild<QSpinBox*>(
            QStringLiteral("AnnotationZoomWidget"));
    // Upstream widgets/zoom_widget.py: setRange(10, 1000) + "%" suffix.
    if (!zoomWidget || zoomWidget->minimum() != 10 ||
        zoomWidget->maximum() != 1000 ||
        zoomWidget->suffix() != QStringLiteral("%")) {
        std::fprintf(stderr, "Source zoom widget contract failed\n");
        return 1;
    }
    sidebarToggle->click();
    QCoreApplication::processEvents();
    if (rightSidebar->isVisible()) {
        std::fprintf(stderr, "Right sidebar toggle did not hide the sidebar\n");
        return 1;
    }
    sidebarToggle->click();
    QCoreApplication::processEvents();
    if (!rightSidebar->isVisible()) {
        std::fprintf(stderr,
                     "Right sidebar toggle did not restore the sidebar\n");
        return 1;
    }
    if (!objects ||
        objects->selectionMode() != QAbstractItemView::ExtendedSelection ||
        objects->count() != 1 ||
        !objects->item(0)->text().contains(QStringLiteral("[7]"))) {
        std::fprintf(stderr, "Grouped object list failed to initialize\n");
        return 1;
    }
    objects->setCurrentRow(0);
    auto* description = window->findChild<QPlainTextEdit*>(
            QStringLiteral("AnnotationDescription"));
    auto* settingsButton = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationSettingsButton"));
    if (!description || !settingsButton || !settingsButton->isVisible() ||
        !description->isEnabled()) {
        std::fprintf(stderr, "Description or settings panel missing\n");
        return 1;
    }
    description->setPlainText(QStringLiteral("First object description"));
    description->moveCursor(QTextCursor::End);
    description->insertPlainText(QStringLiteral(" continued"));
    if (description->toPlainText() !=
                QStringLiteral("First object description continued") ||
        objects->selectedItems().size() != 1) {
        std::fprintf(stderr, "Object description edit lost its selection\n");
        return 1;
    }
    objects->clearSelection();
    description->setPlainText(QStringLiteral("Image description"));
    objects->setCurrentRow(0);
    objects->item(0)->setSelected(true);
    if (description->toPlainText() !=
        QStringLiteral("First object description continued")) {
        std::fprintf(stderr, "Object and image descriptions were mixed\n");
        return 1;
    }
    // Upstream create_brush_polygon: the action switches to the polygon tool
    // and latches freehand drawing; a second press returns to edit mode.
    createBrush->trigger();
    QCoreApplication::processEvents();
    if (!createBrush->isChecked() || !polygonTool->isChecked() ||
        brushTool->isChecked()) {
        std::fprintf(stderr, "Brush polygons did not latch drawing\n");
        return 1;
    }
    createBrush->trigger();
    QCoreApplication::processEvents();
    if (createBrush->isChecked() || polygonTool->isChecked()) {
        std::fprintf(stderr, "Brush polygons did not return to edit\n");
        return 1;
    }
    openVideo->trigger();
    QCoreApplication::processEvents();
    QDialog* embeddedVideo = nullptr;
    for (QWidget* widget : QApplication::topLevelWidgets()) {
        if (widget->windowTitle() == QStringLiteral("SAM3 video tracking") &&
            widget->isVisible())
            embeddedVideo = qobject_cast<QDialog*>(widget);
    }
    if (!embeddedVideo || embeddedVideo == videoDialog) {
        std::fprintf(stderr, "Image workspace video tracking did not open\n");
        return 1;
    }
    auto* videoModel = embeddedVideo->findChild<QComboBox*>(
            QStringLiteral("SAM3VideoModel"));
    auto* videoDevice = embeddedVideo->findChild<QComboBox*>(
            QStringLiteral("SAM3VideoDevice"));
    auto* videoBackend = embeddedVideo->findChild<QLabel*>(
            QStringLiteral("SAM3VideoBackend"));
    if (!videoModel || videoModel->count() == 0 || !videoDevice ||
        !videoDevice->isVisible() || videoDevice->count() == 0 ||
        !videoBackend || !videoBackend->isVisible()) {
        std::fprintf(
                stderr,
                "Standalone video model/device/backend controls missing\n");
        return 1;
    }
    for (int i = 0; i < videoDevice->count(); ++i) {
        if (videoDevice->itemData(i).toString().isEmpty()) {
            std::fprintf(stderr, "Video device row has no AICore ID\n");
            return 1;
        }
    }
    embeddedVideo->close();
    objects->setCurrentRow(0);
    copy->trigger();
    paste->trigger();
    if (objects->count() != 2) {
        std::fprintf(stderr, "Object copy/paste failed\n");
        return 1;
    }
    objects->setCurrentRow(1);
    duplicate->trigger();
    // Canvas context-menu end-to-end fixture: exec() runs a nested loop that
    // a queued timer uses to inspect and close the popup.
    QWidget* canvasWidget = canvasScroll->widget();
    QTimer::singleShot(0, window, [window, canvasWidget]() {
        QWidget* popup = QApplication::activePopupWidget();
        QMenu* menu = popup ? qobject_cast<QMenu*>(popup) : nullptr;
        if (!menu || menu->actions().size() < 12) {
            std::fprintf(stderr, "Canvas menu fixture: popup missing\n");
            if (popup) popup->close();
            return;
        }
        const QList<QAction*> actions = menu->actions();
        if (!actions.at(0)->menu() ||
            actions.at(0)->menu()->title() !=
                    QStringLiteral("Filter by Label") ||
            !actions.at(1)->menu() ||
            actions.at(1)->menu()->title() !=
                    QStringLiteral("Filter by Group ID")) {
            std::fprintf(stderr,
                         "Canvas menu fixture: filter submenus missing\n");
            popup->close();
            return;
        }
        QMenu* labelMenu = actions.at(0)->menu();
        labelMenu->popup(QPoint(0, 0));
        const QList<QAction*> options = labelMenu->actions();
        bool hasAll = false, hasVehicle = false;
        for (QAction* option : options) {
            hasAll |= option->text() == QStringLiteral("All Labels");
            hasVehicle |= option->text() == QStringLiteral("vehicle");
        }
        if (!hasAll || !hasVehicle) {
            std::fprintf(stderr,
                         "Canvas menu fixture: label options missing\n");
            popup->close();
            return;
        }
        popup->close();
    });
    {
        QContextMenuEvent contextEvent(
                QContextMenuEvent::Mouse, QPoint(40, 40),
                canvasWidget->mapToGlobal(QPoint(40, 40)));
        QCoreApplication::sendEvent(canvasWidget, &contextEvent);
        QCoreApplication::processEvents();
    }
    if (QApplication::activePopupWidget()) {
        std::fprintf(stderr, "Canvas menu fixture: menu stayed open\n");
        if (QApplication::activePopupWidget())
            QApplication::activePopupWidget()->close();
        return 1;
    }
    // SAM tools keep the right click for negative prompts: no popup opens.
    QAction* samTool = nullptr;
    QAction* editTool = nullptr;
    for (QAction* action : window->findChildren<QAction*>()) {
        if (action->data().toString() == QStringLiteral("sam_point"))
            samTool = action;
        if (action->data().toString() == QStringLiteral("edit"))
            editTool = action;
    }
    if (!samTool || !editTool) return 1;
    samTool->trigger();
    QCoreApplication::processEvents();
    {
        QContextMenuEvent contextEvent(
                QContextMenuEvent::Mouse, QPoint(40, 40),
                canvasWidget->mapToGlobal(QPoint(40, 40)));
        QCoreApplication::sendEvent(canvasWidget, &contextEvent);
        QCoreApplication::processEvents();
    }
    const bool samSuppressed = QApplication::activePopupWidget() == nullptr;
    if (QApplication::activePopupWidget())
        QApplication::activePopupWidget()->close();
    editTool->trigger();
    QCoreApplication::processEvents();
    if (!samSuppressed) {
        std::fprintf(stderr, "Canvas menu must stay suppressed in SAM mode\n");
        return 1;
    }
    if (objects->count() != 3) {
        std::fprintf(stderr, "Object duplication failed\n");
        return 1;
    }
    hideSelected->trigger();
    if (window->findChild<QListWidget*>(QStringLiteral("AnnotationObjects"))
                ->count() != 3) {
        std::fprintf(stderr, "Object hiding changed object count\n");
        return 1;
    }
    showHidden->trigger();
    undo->trigger();
    undo->trigger();
    undo->trigger();
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonObject saved =
            QJsonDocument::fromJson(sidecar.readAll()).object();
    const QJsonArray savedShapes =
            saved.value(QStringLiteral("shapes")).toArray();
    if (saved.value(QStringLiteral("custom_field")).toString() !=
                QStringLiteral("keep") ||
        savedShapes.size() != 2 ||
        savedShapes[0].toObject().value(QStringLiteral("score")).toDouble() !=
                0.92 ||
        savedShapes[0].toObject().value(QStringLiteral("group_id")).toInt() !=
                7 ||
        savedShapes[1].toObject().value(QStringLiteral("group_id")).toInt() ==
                7 ||
        savedShapes[1].toObject()
                        .value(QStringLiteral("points"))
                        .toArray()[0]
                        .toArray()[0]
                        .toInt() != 11 ||
        saved.value(QStringLiteral("imageWidth")).toInt() != 64) {
        std::fprintf(stderr, "Annotation sidecar round-trip failed\n");
        return 1;
    }
    sidecar.close();
    objects->item(0)->setSelected(true);
    objects->item(1)->setSelected(true);
    group->trigger();
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonArray grouped = QJsonDocument::fromJson(sidecar.readAll())
                                       .object()
                                       .value(QStringLiteral("shapes"))
                                       .toArray();
    sidecar.close();
    if (grouped.size() != 2 ||
        grouped[0].toObject().value(QStringLiteral("group_id")).toInt() != 7 ||
        grouped[1].toObject().value(QStringLiteral("group_id")).toInt() != 7) {
        std::fprintf(stderr, "Grouping did not merge selected group IDs\n");
        return 1;
    }
    objects->item(0)->setSelected(true);
    ungroup->trigger();
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonArray ungrouped = QJsonDocument::fromJson(sidecar.readAll())
                                         .object()
                                         .value(QStringLiteral("shapes"))
                                         .toArray();
    sidecar.close();
    if (ungrouped.size() != 2 ||
        !ungrouped[0].toObject().value(QStringLiteral("group_id")).isNull() ||
        !ungrouped[1].toObject().value(QStringLiteral("group_id")).isNull()) {
        std::fprintf(stderr,
                     "Ungrouping did not clear the entire selected group\n");
        return 1;
    }
    objects->item(0)->setSelected(true);
    objects->item(1)->setSelected(true);
    objectUnion->trigger();
    save->trigger();
    if (!sidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonArray merged = QJsonDocument::fromJson(sidecar.readAll())
                                      .object()
                                      .value(QStringLiteral("shapes"))
                                      .toArray();
    sidecar.close();
    if (merged.size() != 1 ||
        merged[0].toObject().value(QStringLiteral("shape_type")).toString() !=
                QStringLiteral("rectangle") ||
        merged[0].toObject()
                        .value(QStringLiteral("points"))
                        .toArray()[0]
                        .toArray() != QJsonArray{1, 2} ||
        merged[0].toObject()
                        .value(QStringLiteral("points"))
                        .toArray()[2]
                        .toArray() != QJsonArray{30, 40}) {
        std::fprintf(stderr, "Merged JSON: %s\n",
                     QJsonDocument(merged)
                             .toJson(QJsonDocument::Compact)
                             .constData());
        std::fprintf(stderr,
                     "Rectangle union did not preserve the combined bounds\n");
        return 1;
    }
    undo->trigger();
    if (objects->count() != 2) {
        std::fprintf(stderr, "Undo did not restore merged objects\n");
        return 1;
    }
    save->trigger();

    const QString polygonPath =
            directory.path() + QStringLiteral("/polygons.png");
    if (!image.save(polygonPath)) return 1;
    QJsonObject polygonA{
            {QStringLiteral("label"), QStringLiteral("area")},
            {QStringLiteral("shape_type"), QStringLiteral("polygon")},
            {QStringLiteral("points"),
             QJsonArray{QJsonArray{5, 5}, QJsonArray{20, 5}, QJsonArray{20, 20},
                        QJsonArray{5, 20}}}};
    QJsonObject polygonB{
            {QStringLiteral("label"), QStringLiteral("area")},
            {QStringLiteral("shape_type"), QStringLiteral("polygon")},
            {QStringLiteral("points"),
             QJsonArray{QJsonArray{15, 15}, QJsonArray{30, 15},
                        QJsonArray{30, 30}, QJsonArray{15, 30}}}};
    QFile polygonSidecar(directory.path() + QStringLiteral("/polygons.json"));
    if (!polygonSidecar.open(QIODevice::WriteOnly) ||
        polygonSidecar.write(
                QJsonDocument(QJsonObject{{QStringLiteral("shapes"),
                                           QJsonArray{polygonA, polygonB}}})
                        .toJson()) < 0)
        return 1;
    polygonSidecar.close();
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, polygonPath)) ||
        objects->count() != 2)
        return 1;
    recentMenu->aboutToShow();
    bool recentSample = false;
    for (QAction* action : recentMenu->actions())
        recentSample |= action->text().contains(QStringLiteral("sample.png"));
    if (!recentSample) {
        std::fprintf(stderr, "Recent image was not listed after navigation\n");
        return 1;
    }
    objects->item(0)->setSelected(true);
    objects->item(1)->setSelected(true);
    objectUnion->trigger();
    save->trigger();
    if (!polygonSidecar.open(QIODevice::ReadOnly)) return 1;
    const QJsonArray polygonUnion =
            QJsonDocument::fromJson(polygonSidecar.readAll())
                    .object()
                    .value(QStringLiteral("shapes"))
                    .toArray();
    polygonSidecar.close();
    if (polygonUnion.size() != 1 ||
        polygonUnion[0].toObject()
                        .value(QStringLiteral("shape_type"))
                        .toString() != QStringLiteral("polygon") ||
        polygonUnion[0].toObject()
                        .value(QStringLiteral("points"))
                        .toArray()
                        .size() < 6) {
        std::fprintf(stderr,
                     "Overlapping polygon union did not produce one external "
                     "polygon\n");
        return 1;
    }
    auto* files =
            window->findChild<QListWidget*>(QStringLiteral("AnnotationFiles"));
    if (!files ||
        !QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, checkedImagePath)))
        return 1;
    auto* brightnessSlider =
            window->findChild<QSlider*>(QStringLiteral("AnnotationBrightness"));
    auto* contrastSlider =
            window->findChild<QSlider*>(QStringLiteral("AnnotationContrast"));
    if (!brightnessSlider || !contrastSlider) {
        std::fprintf(stderr, "Canvas adjustment sliders are not addressable\n");
        return 1;
    }
    auto* opacitySlider =
            window->findChild<QSlider*>(QStringLiteral("AnnotationOpacity"));
    auto* opacityPin = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationOpacityPin"));
    auto* brightnessPin = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationBrightnessPin"));
    auto* contrastPin = window->findChild<QToolButton*>(
            QStringLiteral("AnnotationContrastPin"));
    if (!opacitySlider || !opacityPin || !brightnessPin || !contrastPin ||
        !opacityPin->isChecked()) {
        std::fprintf(stderr, "Canvas adjustment keep controls are missing\n");
        return 1;
    }
    keepPreviousBrightness->setChecked(false);
    keepPreviousContrast->setChecked(false);
    brightnessPin->click();
    contrastPin->click();
    if (!keepPreviousBrightness->isChecked() ||
        !keepPreviousContrast->isChecked()) {
        std::fprintf(stderr,
                     "Canvas keep buttons did not update the menu actions\n");
        return 1;
    }
    const AnnotationCanvas* adjustmentCanvas = nullptr;
    for (auto* widget : window->findChildren<QWidget*>()) {
        if (widget->inherits("AnnotationCanvas")) {
            adjustmentCanvas = static_cast<const AnnotationCanvas*>(widget);
            break;
        }
    }
    if (!adjustmentCanvas) {
        std::fprintf(stderr, "Canvas owner not found for opacity navigation\n");
        return 1;
    }
    gridSettings->click();
    QCoreApplication::processEvents();
    if (!gridPopup->isVisible()) {
        std::fprintf(stderr, "Grid settings popup did not open\n");
        return 1;
    }
    gridSize->setValue(5);
    gridColor->setCurrentIndex(gridColor->findData(QStringLiteral("red")));
    gridLabels->setChecked(true);
    gridOpacity->setValue(37);
    QSettings gridSaved;
    if (gridValue->text() != QStringLiteral("37%") ||
        !gridSaved.value(QStringLiteral("qAnyLabeling/grid/enabled"))
                 .toBool() ||
        gridSaved.value(QStringLiteral("qAnyLabeling/grid/size")).toInt() !=
                5 ||
        gridSaved.value(QStringLiteral("qAnyLabeling/grid/color")).toString() !=
                QStringLiteral("red") ||
        !gridSaved.value(QStringLiteral("qAnyLabeling/grid/labels")).toBool() ||
        gridSaved.value(QStringLiteral("qAnyLabeling/grid/opacity")).toInt() !=
                37) {
        std::fprintf(stderr,
                     "Grid controls did not persist the current options\n");
        return 1;
    }
    gridSettings->click();
    QCoreApplication::processEvents();
    if (gridPopup->isVisible()) return 1;
    gridReset->click();
    if (gridOpacity->value() != 0 || gridSize->value() != 100 ||
        gridColor->currentData().toString() != QStringLiteral("white") ||
        gridLabels->isChecked() || gridValue->text() != QStringLiteral("0%") ||
        QSettings()
                .value(QStringLiteral("qAnyLabeling/grid/enabled"))
                .toBool()) {
        std::fprintf(stderr,
                     "Grid reset did not restore the frozen defaults\n");
        return 1;
    }
    opacitySlider->setValue(43);
    brightnessSlider->setValue(83);
    contrastSlider->setValue(67);
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, uncheckedImagePath)) ||
        brightnessSlider->value() != 83 || contrastSlider->value() != 67 ||
        opacitySlider->value() != 43 ||
        adjustmentCanvas->shapeOpacity() != 43) {
        std::fprintf(stderr,
                     "Keep-previous display adjustments did not follow the "
                     "next image\n");
        return 1;
    }
    keepPreviousBrightness->setChecked(false);
    keepPreviousContrast->setChecked(false);
    if (brightnessPin->isChecked() || contrastPin->isChecked()) {
        std::fprintf(stderr,
                     "Canvas keep buttons did not follow menu changes\n");
        return 1;
    }
    opacityPin->click();
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, uncheckedImagePath)) ||
        opacitySlider->value() != 43 ||
        adjustmentCanvas->shapeOpacity() != 43) {
        std::fprintf(stderr, "Reloading an image reset its fill opacity\n");
        return 1;
    }
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, checkedImagePath)) ||
        opacitySlider->value() != 100 ||
        adjustmentCanvas->shapeOpacity() != 100) {
        std::fprintf(stderr,
                     "Unpinned fill opacity did not reset across images\n");
        return 1;
    }
    opacitySlider->setValue(43);
    nextUnchecked->trigger();
    if (opacitySlider->value() != 100 ||
        adjustmentCanvas->shapeOpacity() != 100) {
        std::fprintf(
                stderr,
                "Unpinned fill opacity did not reset for the next image\n");
        return 1;
    }
    if (!files ||
        files->currentItem()->text() != QStringLiteral("sample3.png")) {
        std::fprintf(stderr, "Unchecked image navigation failed\n");
        return 1;
    }
    models->setCurrentText(QStringLiteral("yoloe-26n-seg-pf"));
    bool rangeChecked = false;
    QTimer::singleShot(0, window, [&] {
        auto* dialog = window->findChild<QDialog*>(
                QStringLiteral("AnnotationBatchRangeDialog"));
        auto* from = dialog ? dialog->findChild<QSpinBox*>(
                                      QStringLiteral("AnnotationBatchFrom"))
                            : nullptr;
        auto* to = dialog ? dialog->findChild<QSpinBox*>(
                                    QStringLiteral("AnnotationBatchTo"))
                          : nullptr;
        if (from && to && from->value() == files->currentRow() + 1 &&
            to->value() == files->count()) {
            from->setValue(1);
            to->setValue(2);
            rangeChecked = to->value() == 2;
        }
        if (dialog) dialog->reject();
    });
    autoLabel->trigger();
    if (!rangeChecked || window->findChild<QDialog*>(
                                 QStringLiteral("AnnotationBatchProgress"))) {
        std::fprintf(stderr, "Auto Run range or cancellation failed\n");
        return 1;
    }
    const QString droppedImage =
            directory.path() + QStringLiteral("/dropped.png");
    if (!image.save(droppedImage)) return 1;
    QMimeData droppedMime;
    droppedMime.setUrls({QUrl::fromLocalFile(droppedImage)});
    QDragEnterEvent enter(QPoint(20, 20), Qt::CopyAction, &droppedMime,
                          Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window->centralWidget(), &enter);
    if (!enter.isAccepted()) {
        std::fprintf(stderr, "Image drag was not accepted\n");
        return 1;
    }
    QDragMoveEvent dragMove(QPoint(20, 20), Qt::CopyAction, &droppedMime,
                            Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window->centralWidget(), &dragMove);
    if (!dragMove.isAccepted()) return 1;
    QDropEvent drop(QPoint(20, 20), Qt::CopyAction, &droppedMime,
                    Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window->centralWidget(), &drop);
    if (!drop.isAccepted() || !files->currentItem() ||
        files->currentItem()->text() != QStringLiteral("dropped.png")) {
        std::fprintf(
                stderr, "Dropped image did not open (accepted=%d current=%s)\n",
                int(drop.isAccepted()),
                files->currentItem()
                        ? files->currentItem()->text().toLocal8Bit().constData()
                        : "<none>");
        return 1;
    }
    QMimeData invalidMime;
    QFile unsupportedFile(directory.path() +
                          QStringLiteral("/unsupported.txt"));
    if (!unsupportedFile.open(QIODevice::WriteOnly)) return 1;
    unsupportedFile.close();
    invalidMime.setUrls({QUrl::fromLocalFile(unsupportedFile.fileName())});
    QDragEnterEvent invalidEnter(QPoint(20, 20), Qt::CopyAction, &invalidMime,
                                 Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window->centralWidget(), &invalidEnter);
    if (invalidEnter.isAccepted()) {
        std::fprintf(stderr, "Unsupported drag was accepted\n");
        return 1;
    }
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, imagePath)))
        return 1;
    bool managerChecked = false;
    QTimer::singleShot(0, window, [&] {
        auto* dialog = window->findChild<QDialog*>(
                QStringLiteral("AnnotationLabelManager"));
        auto* table = dialog ? dialog->findChild<QTableWidget*>(
                                       QStringLiteral("AnnotationLabelTable"))
                             : nullptr;
        auto* from = dialog ? dialog->findChild<QSpinBox*>(
                                      QStringLiteral("AnnotationLabelFrom"))
                            : nullptr;
        auto* to = dialog ? dialog->findChild<QSpinBox*>(
                                    QStringLiteral("AnnotationLabelTo"))
                          : nullptr;
        auto* buttons =
                dialog ? dialog->findChild<QDialogButtonBox*>(
                                 QStringLiteral("AnnotationLabelButtons"))
                       : nullptr;
        if (table && from && to && buttons && table->columnCount() == 6 &&
            table->rowCount() >= 1) {
            int vehicleRow = -1;
            for (int row = 0; row < table->rowCount(); ++row)
                if (table->item(row, 0)->text() == QStringLiteral("vehicle"))
                    vehicleRow = row;
            if (vehicleRow >= 0) {
                auto* replacement = qobject_cast<QLineEdit*>(
                        table->cellWidget(vehicleRow, 2));
                auto* visible = table->cellWidget(vehicleRow, 3)
                                        ->findChild<QCheckBox*>();
                auto* lock = table->cellWidget(vehicleRow, 4)
                                     ->findChild<QCheckBox*>();
                if (replacement && visible && lock) {
                    replacement->setText(QStringLiteral("car"));
                    visible->setChecked(false);
                    lock->setChecked(true);
                    for (int row = 0; row < files->count(); ++row)
                        if (files->item(row)->data(Qt::UserRole).toString() ==
                            imagePath) {
                            from->setValue(row + 1);
                            to->setValue(row + 1);
                        }
                    managerChecked = true;
                    buttons->button(QDialogButtonBox::Ok)->click();
                }
            }
        }
        if (dialog && !managerChecked) dialog->reject();
    });
    labelManager->trigger();
    if (!managerChecked || !sidecar.open(QIODevice::ReadOnly)) {
        std::fprintf(stderr, "Label manager did not apply changes\n");
        return 1;
    }
    const QJsonObject managed =
            QJsonDocument::fromJson(sidecar.readAll()).object();
    sidecar.close();
    const QJsonArray managedShapes =
            managed.value(QStringLiteral("shapes")).toArray();
    if (managed.value(QStringLiteral("custom_field")).toString() !=
                QStringLiteral("keep") ||
        managedShapes.size() != 2 ||
        managedShapes.at(0)
                        .toObject()
                        .value(QStringLiteral("label"))
                        .toString() != QStringLiteral("car") ||
        managedShapes.at(0)
                .toObject()
                .value(QStringLiteral("visible"))
                .toBool(true)) {
        std::fprintf(stderr,
                     "Label manager lost sidecar fields or visibility\n");
        return 1;
    }
    // Upstream Lock column: the toggle targets the current canvas shapes
    // of the (possibly renamed) label, independent of the file range. The
    // plugin's moc symbols are not linked into this loader test, so locate
    // the canvas by class name instead of findChild<AnnotationCanvas*>.
    bool lockApplied = false;
    for (auto* widget : window->findChildren<QWidget*>()) {
        if (!widget->inherits("AnnotationCanvas")) continue;
        const auto* canvas = static_cast<const AnnotationCanvas*>(widget);
        for (const AnnotationShape& shape : canvas->shapes())
            if (shape.label == QStringLiteral("car") && shape.locked)
                lockApplied = true;
    }
    if (!lockApplied) {
        std::fprintf(stderr, "Label manager lock column did not apply\n");
        return 1;
    }
    QImage ring(8, 8, QImage::Format_ARGB32);
    ring.fill(Qt::transparent);
    for (int y = 1; y < 7; ++y)
        for (int x = 1; x < 7; ++x)
            if (x < 3 || x > 4 || y < 3 || y > 4)
                ring.setPixelColor(x, y, QColor(255, 0, 0, 120));
    QByteArray ringBytes;
    QBuffer ringBuffer(&ringBytes);
    if (!ringBuffer.open(QIODevice::WriteOnly) ||
        !ring.save(&ringBuffer, "PNG"))
        return 1;
    QJsonObject ringShape{
            {QStringLiteral("label"), QStringLiteral("ring")},
            {QStringLiteral("shape_type"), QStringLiteral("polygon")},
            {QStringLiteral("points"),
             QJsonArray{QJsonArray{1, 1}, QJsonArray{6, 1}, QJsonArray{6, 6},
                        QJsonArray{1, 6}}},
            {QStringLiteral("acloudviewer_mask_png"),
             QString::fromLatin1(ringBytes.toBase64())}};
    if (!checkedSidecar.open(QIODevice::WriteOnly | QIODevice::Truncate) ||
        checkedSidecar.write(
                QJsonDocument(QJsonObject{{QStringLiteral("checked"), true},
                                          {QStringLiteral("shapes"),
                                           QJsonArray{ringShape}}})
                        .toJson()) < 0)
        return 1;
    checkedSidecar.close();
    // The Lock column leaves the canvas dirty; dismiss the save prompt so
    // the next manager pass can open.
    QTimer::singleShot(0, window, [] {
        if (auto* prompt = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget()))
            if (auto* discard = prompt->button(QMessageBox::Discard))
                discard->click();
    });
    bool colorChanged = false;
    QTimer::singleShot(0, window, [&] {
        auto* dialog = window->findChild<QDialog*>(
                QStringLiteral("AnnotationLabelManager"));
        auto* table = dialog ? dialog->findChild<QTableWidget*>(
                                       QStringLiteral("AnnotationLabelTable"))
                             : nullptr;
        auto* from = dialog ? dialog->findChild<QSpinBox*>(
                                      QStringLiteral("AnnotationLabelFrom"))
                            : nullptr;
        auto* to = dialog ? dialog->findChild<QSpinBox*>(
                                    QStringLiteral("AnnotationLabelTo"))
                          : nullptr;
        auto* buttons =
                dialog ? dialog->findChild<QDialogButtonBox*>(
                                 QStringLiteral("AnnotationLabelButtons"))
                       : nullptr;
        if (!table || !from || !to || !buttons) {
            if (dialog) dialog->reject();
            return;
        }
        int ringRow = -1;
        for (int row = 0; row < table->rowCount(); ++row)
            if (table->item(row, 0)->text() == QStringLiteral("ring"))
                ringRow = row;
        auto* swatch = ringRow >= 0 ? qobject_cast<QPushButton*>(
                                              table->cellWidget(ringRow, 5))
                                    : nullptr;
        if (!swatch) {
            dialog->reject();
            return;
        }
        for (int row = 0; row < files->count(); ++row)
            if (files->item(row)->data(Qt::UserRole).toString() ==
                checkedImagePath) {
                from->setValue(row + 1);
                to->setValue(row + 1);
            }
        QTimer::singleShot(0, window, [&] {
            for (QWidget* widget : QApplication::topLevelWidgets()) {
                auto* picker = qobject_cast<QColorDialog*>(widget);
                if (!picker || !picker->isVisible()) continue;
                picker->setCurrentColor(QColor(12, 200, 45, 180));
                picker->accept();
                colorChanged = true;
                break;
            }
        });
        swatch->click();
        if (colorChanged)
            buttons->button(QDialogButtonBox::Ok)->click();
        else
            dialog->reject();
    });
    labelManager->trigger();
    if (!colorChanged || !checkedSidecar.open(QIODevice::ReadOnly)) {
        std::fprintf(stderr, "Label color picker did not apply\n");
        return 1;
    }
    const QJsonObject colorDocument =
            QJsonDocument::fromJson(checkedSidecar.readAll()).object();
    checkedSidecar.close();
    const QJsonObject coloredRing =
            colorDocument.value(QStringLiteral("shapes"))
                    .toArray()
                    .at(0)
                    .toObject();
    const QJsonArray rgba =
            coloredRing.value(QStringLiteral("acloudviewer_color")).toArray();
    const QImage coloredMask = QImage::fromData(
            QByteArray::fromBase64(
                    coloredRing.value(QStringLiteral("acloudviewer_mask_png"))
                            .toString()
                            .toLatin1()),
            "PNG");
    if (rgba != QJsonArray{12, 200, 45, 180} || coloredMask.isNull() ||
        coloredMask.pixelColor(1, 1) != QColor(12, 200, 45, 120) ||
        coloredMask.pixelColor(3, 3).alpha() != 0 ||
        colorDocument.value(QStringLiteral("checked")).toBool() != true) {
        std::fprintf(stderr,
                     "Label color change lost mask alpha or metadata\n");
        return 1;
    }
    // Upstream GroupIDModifyDialog: cross-file remap and delete by ID.
    QJsonObject gidKeep{
            {QStringLiteral("label"), QStringLiteral("keep")},
            {QStringLiteral("shape_type"), QStringLiteral("rectangle")},
            {QStringLiteral("points"),
             QJsonArray{QJsonArray{0, 0}, QJsonArray{2, 2}}},
            {QStringLiteral("group_id"), 1}};
    QJsonObject gidDrop = gidKeep;
    gidDrop.insert(QStringLiteral("label"), QStringLiteral("drop"));
    gidDrop.insert(QStringLiteral("group_id"), 2);
    QJsonObject gidNone = gidKeep;
    gidNone.insert(QStringLiteral("label"), QStringLiteral("none"));
    gidNone.remove(QStringLiteral("group_id"));
    if (!checkedSidecar.open(QIODevice::WriteOnly | QIODevice::Truncate) ||
        checkedSidecar.write(
                QJsonDocument(
                        QJsonObject{{QStringLiteral("shapes"),
                                     QJsonArray{gidKeep, gidDrop, gidNone}}})
                        .toJson()) < 0)
        return 1;
    checkedSidecar.close();
    QAction* gidManager = nullptr;
    for (auto* action : window->findChildren<QAction*>())
        if (action->text() == QStringLiteral("Group ID Manager"))
            gidManager = action;
    if (!gidManager) {
        std::fprintf(stderr, "Group ID Manager action missing\n");
        return 1;
    }
    bool gidChecked = false;
    QTimer::singleShot(0, window, [&] {
        auto* dialog = window->findChild<QDialog*>(
                QStringLiteral("AnnotationGroupManager"));
        auto* table = dialog ? dialog->findChild<QTableWidget*>(
                                       QStringLiteral("AnnotationGroupTable"))
                             : nullptr;
        auto* go = dialog ? dialog->findChild<QPushButton*>(
                                    QStringLiteral("AnnotationGroupApplyRange"))
                          : nullptr;
        if (table && go && table->columnCount() == 3) {
            for (int row = 0; row < table->rowCount(); ++row) {
                const QString id = table->item(row, 0)->text();
                if (id == QStringLiteral("1")) {
                    auto* edit =
                            table->cellWidget(row, 1)->findChild<QLineEdit*>();
                    if (edit) edit->setText(QStringLiteral("7"));
                } else if (id == QStringLiteral("2")) {
                    auto* remove =
                            table->cellWidget(row, 2)->findChild<QCheckBox*>();
                    if (remove) remove->setChecked(true);
                }
            }
            gidChecked = true;
            go->click();
        }
        if (dialog && !gidChecked) dialog->reject();
    });
    gidManager->trigger();
    if (!gidChecked || !checkedSidecar.open(QIODevice::ReadOnly)) {
        std::fprintf(stderr, "Group ID manager did not apply changes\n");
        return 1;
    }
    const QJsonArray gidShapes =
            QJsonDocument::fromJson(checkedSidecar.readAll())
                    .object()
                    .value(QStringLiteral("shapes"))
                    .toArray();
    checkedSidecar.close();
    if (gidShapes.size() != 2 ||
        gidShapes.at(0).toObject().value(QStringLiteral("group_id")).toInt() !=
                7 ||
        gidShapes.at(1).toObject().contains(QStringLiteral("group_id"))) {
        std::fprintf(stderr, "Group ID manager remap/delete mismatch\n");
        return 1;
    }
    const QByteArray screenshot = qgetenv("QANYLABELING_SCREENSHOT");
    if (!screenshot.isEmpty()) {
        models->setCurrentText(QStringLiteral("sam3"));
        samText->setText(QStringLiteral("bus"));
        window->grab().save(QString::fromLocal8Bit(screenshot));
    }
    // Exercise the real window snapshot/undo/redo and sidecar path, beyond
    // the geometry-only cuboid tests. Unknown metadata survives all edits.
    save->trigger();
    // Drawing and shape history share one registered Undo command. The menu
    // proxy can be enabled while drawing, but must never own a second binding.
    QAction* undoPoint = nullptr;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyShortcutId").toString() ==
            QStringLiteral("undo_last_point"))
            undoPoint = action;
    if (!undoPoint || undoPoint->isEnabled() ||
        !undoPoint->property("shortcutProxy").toBool() ||
        !undoPoint->shortcuts().isEmpty() ||
        undoPoint->property("shortcutCommandId") !=
                undo->property("shortcutCommandId"))
        return 1;
    const bool hadUndo = undo->isEnabled();
    fitImage->trigger();
    QCoreApplication::processEvents();
    polygonTool->trigger();
    QMouseEvent beginPolygon(QEvent::MouseButtonPress,
                             QPointF(canvasWidget->rect().center()),
                             Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(canvasWidget, &beginPolygon);
    if (!undo->isEnabled() || !undoPoint->isEnabled() ||
        !undoPoint->shortcuts().isEmpty()) {
        std::fprintf(stderr,
                     "Drawing lost the single Undo command/proxy contract\n");
        return 1;
    }
    QKeyEvent cancelPolygon(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QApplication::sendEvent(canvasWidget, &cancelPolygon);
    if (undoPoint->isEnabled() || undo->isEnabled() != hadUndo) {
        std::fprintf(stderr, "Cancel did not restore the Undo owner\n");
        return 1;
    }
    QImage cuboidImage(400, 400, QImage::Format_RGB32);
    cuboidImage.fill(Qt::black);
    const QString cuboidImagePath =
            directory.path() + QStringLiteral("/cuboid.png");
    if (!cuboidImage.save(cuboidImagePath)) return 1;
    const QJsonArray cuboidPoints{QJsonArray{80, 100},  QJsonArray{200, 100},
                                  QJsonArray{200, 240}, QJsonArray{80, 240},
                                  QJsonArray{120, 60},  QJsonArray{240, 60},
                                  QJsonArray{240, 200}, QJsonArray{120, 200}};
    const QJsonObject cuboidShape{
            {QStringLiteral("label"), QStringLiteral("car")},
            {QStringLiteral("shape_type"), QStringLiteral("cuboid")},
            {QStringLiteral("points"), cuboidPoints},
            {QStringLiteral("cuboid3d"),
             QJsonObject{{QStringLiteral("source"), QStringLiteral("fixture")},
                         {QStringLiteral("custom"), 42}}}};
    QFile cuboidSidecar(directory.path() + QStringLiteral("/cuboid.json"));
    if (!cuboidSidecar.open(QIODevice::WriteOnly) ||
        cuboidSidecar.write(
                QJsonDocument(QJsonObject{{QStringLiteral("shapes"),
                                           QJsonArray{cuboidShape}}})
                        .toJson()) < 0)
        return 1;
    cuboidSidecar.close();
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, cuboidImagePath)))
        return 1;
    editTool->trigger();
    QCoreApplication::processEvents();
    zoomOriginal->trigger();
    QCoreApplication::processEvents();
    const QPointF cuboidOrigin((canvasWidget->width() - 400) / 2.0,
                               (canvasWidget->height() - 400) / 2.0);
    const auto cuboidMouse = [&](QEvent::Type type, const QPointF& point) {
        QMouseEvent event(type, cuboidOrigin + point, Qt::LeftButton,
                          type == QEvent::MouseButtonRelease ? Qt::NoButton
                                                             : Qt::LeftButton,
                          Qt::NoModifier);
        QCoreApplication::sendEvent(canvasWidget, &event);
    };
    cuboidMouse(QEvent::MouseButtonPress, QPointF(80, 100));
    cuboidMouse(QEvent::MouseMove, QPointF(60, 80));
    cuboidMouse(QEvent::MouseButtonRelease, QPointF(60, 80));
    if (!undo->isEnabled() || undoPoint->isEnabled()) {
        std::fprintf(stderr,
                     "Move did not retain the shape-history Undo owner\n");
        return 1;
    }
    const auto savedCuboid = [&]() {
        save->trigger();
        if (!cuboidSidecar.open(QIODevice::ReadOnly)) return QJsonObject();
        const QJsonArray shapes =
                QJsonDocument::fromJson(cuboidSidecar.readAll())
                        .object()
                        .value(QStringLiteral("shapes"))
                        .toArray();
        cuboidSidecar.close();
        return shapes.size() == 1 ? shapes.first().toObject() : QJsonObject();
    };
    const QJsonObject editedCuboid = savedCuboid();
    const QJsonArray editedPoints =
            editedCuboid.value(QStringLiteral("points")).toArray();
    if (editedPoints.size() != 8 ||
        editedPoints[0].toArray() != QJsonArray{60, 80} ||
        editedPoints[1].toArray() != QJsonArray{200, 80}) {
        std::fprintf(stderr,
                     "Window cuboid drag/save failed: canvas=%dx%d shapes=%s\n",
                     canvasWidget->width(), canvasWidget->height(),
                     QJsonDocument(editedCuboid)
                             .toJson(QJsonDocument::Compact)
                             .constData());
        return 1;
    }
    undo->trigger();
    if (savedCuboid().value(QStringLiteral("points")).toArray() !=
        cuboidPoints) {
        std::fprintf(stderr,
                     "Window cuboid undo did not restore all eight points\n");
        return 1;
    }
    QAction* cuboidRedo = nullptr;
    for (QAction* action : window->findChildren<QAction*>())
        if (action->text() == QStringLiteral("Redo")) cuboidRedo = action;
    if (!cuboidRedo || !cuboidRedo->isEnabled()) return 1;
    cuboidRedo->trigger();
    const QJsonObject redoneCuboid = savedCuboid();
    if (redoneCuboid.value(QStringLiteral("points")).toArray() !=
                editedPoints ||
        redoneCuboid.value(QStringLiteral("cuboid3d"))
                        .toObject()
                        .value(QStringLiteral("custom"))
                        .toInt() != 42) {
        std::fprintf(stderr,
                     "Window cuboid redo lost geometry or source metadata\n");
        return 1;
    }
    // Open a JSON outside the image folder through the real drag/drop path.
    // Saving must update that exact file with a path relative to its folder,
    // and must not overwrite the adjacent image's independent annotations.
    QDir root(directory.path());
    if (!root.mkdir(QStringLiteral("labels"))) return 1;
    QFile external(root.filePath(QStringLiteral("labels/review.json")));
    QJsonObject externalJson{
            {QStringLiteral("shapes"), QJsonArray{cuboidShape}},
            {QStringLiteral("imagePath"), QStringLiteral("../cuboid.png")},
            {QStringLiteral("imageData"), QJsonValue::Null},
            {QStringLiteral("custom_document"), 73}};
    if (!external.open(QIODevice::WriteOnly) ||
        external.write(QJsonDocument(externalJson).toJson()) < 0)
        return 1;
    external.close();
    QMimeData jsonMime;
    jsonMime.setUrls({QUrl::fromLocalFile(external.fileName())});
    QDragEnterEvent jsonEnter(QPoint(20, 20), Qt::CopyAction, &jsonMime,
                              Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window->centralWidget(), &jsonEnter);
    if (!jsonEnter.isAccepted()) return 1;
    QDropEvent jsonDrop(QPoint(20, 20), Qt::CopyAction, &jsonMime,
                        Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window->centralWidget(), &jsonDrop);
    save->trigger();
    if (!jsonDrop.isAccepted() || !external.open(QIODevice::ReadOnly)) return 1;
    const auto savedExternal =
            QJsonDocument::fromJson(external.readAll()).object();
    external.close();
    if (savedExternal.value(QStringLiteral("imagePath")).toString() !=
                QStringLiteral("../cuboid.png") ||
        savedExternal.value(QStringLiteral("custom_document")).toInt() != 73 ||
        savedExternal.value(QStringLiteral("shapes"))
                        .toArray()
                        .first()
                        .toObject()
                        .value(QStringLiteral("points")) !=
                cuboidShape.value(QStringLiteral("points"))) {
        std::fprintf(stderr,
                     "JSON-first open/save lost path or document identity\n");
        return 1;
    }
    if (!cuboidSidecar.open(QIODevice::ReadOnly)) return 1;
    const auto adjacent =
            QJsonDocument::fromJson(cuboidSidecar.readAll()).object();
    cuboidSidecar.close();
    if (adjacent.value(QStringLiteral("shapes")).toArray().first().toObject() !=
        redoneCuboid)
        return 1;
    // A malformed document must leave the current document usable and saveable.
    QFile broken(root.filePath(QStringLiteral("broken.json")));
    if (!broken.open(QIODevice::WriteOnly) || broken.write("{") != 1) return 1;
    broken.close();
    bool errorShown = false;
    QTimer::singleShot(0, window, [&]() {
        if (auto* box = qobject_cast<QMessageBox*>(
                    QApplication::activeModalWidget())) {
            errorShown = true;
            box->accept();
        }
    });
    if (!QMetaObject::invokeMethod(window, "openImage", Qt::DirectConnection,
                                   Q_ARG(QString, broken.fileName())))
        return 1;
    save->trigger();
    if (!errorShown || !external.open(QIODevice::ReadOnly)) return 1;
    const auto afterError =
            QJsonDocument::fromJson(external.readAll()).object();
    external.close();
    if (afterError != savedExternal) {
        std::fprintf(stderr, "Failed JSON load changed the active document\n");
        return 1;
    }

    // Drive the real batch dialog through its nested confirmation loop.
    if (!root.mkdir(QStringLiteral("batch"))) return 1;
    QDir batch(root.filePath(QStringLiteral("batch")));
    for (int i = 0; i < 3; ++i)
        if (!QFile::copy(cuboidImagePath,
                         batch.filePath(QStringLiteral("%1.png").arg(i))))
            return 1;
    QFile firstBatch(batch.filePath(QStringLiteral("0.json")));
    if (!firstBatch.open(QIODevice::WriteOnly) ||
        firstBatch.write(QJsonDocument(QJsonObject{{QStringLiteral("shapes"),
                                                    QJsonArray{cuboidShape}}})
                                 .toJson()) < 0)
        return 1;
    firstBatch.close();
    if (!QMetaObject::invokeMethod(
                window, "openImage", Qt::DirectConnection,
                Q_ARG(QString, batch.filePath(QStringLiteral("0.png")))))
        return 1;
    auto* batchObjects = window->findChild<QListWidget*>(
            QStringLiteral("AnnotationObjects"));
    auto* managerAction = window->findChild<QAction*>(
            QStringLiteral("qAnyShortcut_edit_shapes"));
    if (!batchObjects || batchObjects->count() != 1 || !managerAction ||
        !managerAction->isEnabled())
        return 1;
    batchObjects->item(0)->setSelected(true);
    bool batchControls = false, batchConfirmed = false;
    QTimer::singleShot(0, window, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!dialog ||
            dialog->objectName() != QStringLiteral("AnnotationShapeManager"))
            return;
        auto* from = dialog->findChild<QSpinBox*>(
                QStringLiteral("AnnotationShapeFrom"));
        auto* to = dialog->findChild<QSpinBox*>(
                QStringLiteral("AnnotationShapeTo"));
        auto* add = dialog->findChild<QCheckBox*>(
                QStringLiteral("AnnotationShapeOperation3"));
        auto* remove = dialog->findChild<QCheckBox*>(
                QStringLiteral("AnnotationShapeOperation2"));
        auto* go = dialog->findChild<QPushButton*>(
                QStringLiteral("AnnotationShapeGo"));
        batchControls = from && to && add && remove && go &&
                        from->value() == 1 && to->value() == 0 &&
                        add->isEnabled() && remove->isEnabled();
        if (!batchControls) {
            dialog->reject();
            return;
        }
        remove->setChecked(true);
        add->setChecked(true);
        batchControls &= !remove->isChecked();
        to->setValue(3);
        QTimer::singleShot(0, window, [&]() {
            if (auto* box = qobject_cast<QMessageBox*>(
                        QApplication::activeModalWidget())) {
                batchConfirmed = true;
                box->button(QMessageBox::Yes)->click();
            }
        });
        go->click();
    });
    managerAction->trigger();
    if (!batchControls || !batchConfirmed) return 1;
    for (int i = 0; i < 3; ++i) {
        QFile file(batch.filePath(QStringLiteral("%1.json").arg(i)));
        if (!file.open(QIODevice::ReadOnly)) return 1;
        const auto shapes = QJsonDocument::fromJson(file.readAll())
                                    .object()
                                    .value(QStringLiteral("shapes"))
                                    .toArray();
        if (shapes.size() != 1 ||
            shapes.first().toObject().value(QStringLiteral("points")) !=
                    cuboidShape.value(QStringLiteral("points"))) {
            std::fprintf(stderr,
                         "Shape Manager add/deduplicate did not persist "
                         "selected cuboid\n");
            return 1;
        }
    }
    // ACloudViewer extension, asset-gated: AI Describe runs the local VLM
    // over the open image and stores the caption as the image description.
    // The real model/accuracy gates live in the AICore llm validation matrix.
    const QString visionModel = LocalChatEngine::preferredVisionModel();
    QString recommendedVisionModel;
    for (const auto& value : LocalChatEngine::models()) {
        const auto entry = value.toObject();
        if (entry.value(QStringLiteral("vision")).toBool() &&
            entry.value(QStringLiteral("name"))
                    .toString()
                    .endsWith(QStringLiteral("(recommended)"),
                              Qt::CaseInsensitive)) {
            recommendedVisionModel =
                    entry.value(QStringLiteral("id")).toString();
            break;
        }
    }
    if (!recommendedVisionModel.isEmpty() &&
        visionModel != recommendedVisionModel) {
        std::fprintf(stderr,
                     "AI Describe did not select the recommended "
                     "vision model: got=%s expected=%s\n",
                     visionModel.toUtf8().constData(),
                     recommendedVisionModel.toUtf8().constData());
        return 1;
    }
    QVector<LocalChatEngine::Asset> visionAssets;
    QString visionAssetError;
    bool localVisionAssetsAvailable =
            !visionModel.isEmpty() &&
            LocalChatEngine::missingAssets(visionModel, &visionAssets,
                                           &visionAssetError);
    for (const auto& asset : visionAssets)
        localVisionAssetsAvailable =
                localVisionAssetsAvailable && QFileInfo::exists(asset.path);
    if (!localVisionAssetsAvailable) {
        std::fprintf(stderr,
                     "AI Describe e2e skipped: recommended vision assets "
                     "are not present locally\n");
    } else {
        auto* status =
                window->findChild<QLabel*>(QStringLiteral("AnnotationStatus"));
        auto* objects = window->findChild<QListWidget*>(
                QStringLiteral("AnnotationObjects"));
        auto* descriptionEditor = window->findChild<QPlainTextEdit*>(
                QStringLiteral("AnnotationDescription"));
        if (!aiDescribe || !status || !objects || !descriptionEditor) return 1;
        objects->clearSelection();
        const QString previousCaption = descriptionEditor->toPlainText();
        aiDescribe->trigger();
        QString last;
        for (int waited = 0; waited < 2400; ++waited) {
            QEventLoop loop;
            QTimer::singleShot(100, &loop, &QEventLoop::quit);
            loop.exec();
            last = status->text();
            if (last.startsWith(QStringLiteral("AI Describe")) &&
                !last.contains(QStringLiteral("running")) &&
                !last.contains(QStringLiteral("Downloading")))
                break;
        }
        if (!last.startsWith(QStringLiteral("AI Describe:"))) {
            std::fprintf(stderr,
                         "AI Describe e2e failed: status=\"%s\" "
                         "model=%s\n",
                         last.toUtf8().constData(),
                         visionModel.toUtf8().constData());
            return 1;
        }
        save->trigger();
        QFile described(batch.filePath(QStringLiteral("0.json")));
        if (!described.open(QIODevice::ReadOnly)) return 1;
        const QString caption = QJsonDocument::fromJson(described.readAll())
                                        .object()
                                        .value(QStringLiteral("description"))
                                        .toString();
        described.close();
        if (caption.isEmpty() || caption == previousCaption ||
            caption != descriptionEditor->toPlainText()) {
            std::fprintf(stderr,
                         "AI Describe e2e failed: the active image's fresh "
                         "description was not stored\n");
            return 1;
        }
        std::fprintf(stdout, "AI Describe caption: %s\n",
                     caption.toUtf8().constData());
    }
    // Region pass: open an image whose sidecar pre-registers one shape,
    // select its object row, and the per-shape pass must store a fresh crop
    // caption in that shape's sidecar description (the OCR sink), replacing
    // the fixture value. Like the image-level e2e above this is asset-gated:
    // with the model files absent the client would download the vision model
    // inside this UI regression test, turning a caption assertion into a
    // network/model-accuracy gate (those live in the AICore llm validation
    // matrix).
    if (!localVisionAssetsAvailable) {
        std::fprintf(stderr,
                     "AI Describe region pass skipped: recommended vision "
                     "assets are not present locally\n");
    } else {
        const QString regionImage =
                directory.path() + QStringLiteral("/region.png");
        const QString regionSidecar =
                directory.path() + QStringLiteral("/region.json");
        if (!image.save(regionImage)) return 1;
        QJsonObject regionShape{
                {QStringLiteral("label"), QStringLiteral("fixture")},
                {QStringLiteral("shape_type"), QStringLiteral("rectangle")},
                {QStringLiteral("points"),
                 QJsonArray{QJsonArray{4, 4}, QJsonArray{40, 4},
                            QJsonArray{40, 40}, QJsonArray{4, 40}}},
                {QStringLiteral("description"),
                 QStringLiteral("fixture description to replace")}};
        QFile regionFile(regionSidecar);
        if (!regionFile.open(QIODevice::WriteOnly) ||
            regionFile.write(
                    QJsonDocument(QJsonObject{{QStringLiteral("version"),
                                               QStringLiteral("4.0.6")},
                                              {QStringLiteral("imagePath"),
                                               QStringLiteral("region.png")},
                                              {QStringLiteral("imageData"),
                                               QJsonValue::Null},
                                              {QStringLiteral("shapes"),
                                               QJsonArray{regionShape}}})
                            .toJson()) < 0)
            return 1;
        regionFile.close();
        auto* objects = window->findChild<QListWidget*>(
                QStringLiteral("AnnotationObjects"));
        auto* status =
                window->findChild<QLabel*>(QStringLiteral("AnnotationStatus"));
        auto* descriptionEditor = window->findChild<QPlainTextEdit*>(
                QStringLiteral("AnnotationDescription"));
        if (!objects || !status || !aiDescribe || !descriptionEditor) return 1;
        if (!QMetaObject::invokeMethod(window, "openImage",
                                       Qt::DirectConnection,
                                       Q_ARG(QString, regionImage)))
            return 1;
        objects->setCurrentRow(0);
        if (objects->count() != 1 || objects->selectedItems().isEmpty()) {
            std::fprintf(stderr,
                         "AI Describe region pass skipped: object row not "
                         "selectable\n");
        } else {
            descriptionEditor->setPlainText(QString());
            aiDescribe->trigger();
            QString last;
            for (int waited = 0; waited < 2400; ++waited) {
                QEventLoop loop;
                QTimer::singleShot(100, &loop, &QEventLoop::quit);
                loop.exec();
                last = status->text();
                if (last.startsWith(QStringLiteral("AI Describe")) &&
                    !last.contains(QStringLiteral("running")) &&
                    !last.contains(QStringLiteral("Downloading")))
                    break;
            }
            save->trigger();
            QFile described(regionSidecar);
            if (!described.open(QIODevice::ReadOnly)) return 1;
            const QString regionCaption =
                    QJsonDocument::fromJson(described.readAll())
                            .object()
                            .value(QStringLiteral("shapes"))
                            .toArray()
                            .first()
                            .toObject()
                            .value(QStringLiteral("description"))
                            .toString();
            described.close();
            const QString inMemory = descriptionEditor->toPlainText();
            // Substantive acceptance: the fresh crop caption (never the
            // fixture value) landed both in the description editor and in
            // the sidecar shape, proving the selected-shape pass ran.
            if (inMemory.isEmpty() || regionCaption.isEmpty() ||
                inMemory != regionCaption ||
                inMemory == QStringLiteral("fixture description to replace") ||
                !last.startsWith(QStringLiteral("AI Describe"))) {
                std::fprintf(stderr,
                             "AI Describe region pass failed: status=\"%s\" "
                             "memory=\"%s\" sidecar=\"%s\"\n",
                             last.toUtf8().constData(),
                             inMemory.toUtf8().constData(),
                             regionCaption.toUtf8().constData());
                return 1;
            }
            std::fprintf(stdout, "AI Describe region caption: %s\n",
                         regionCaption.toUtf8().constData());
        }
    }
    // Use Test Data: the File > Use Test Data menu must exist and, with a
    // warm shared-repository cache, fill the requested mode from the
    // official demo bundle: image_modes (26 inputs), the KITTI point-cloud
    // window, the tracking video tab and the LLVIP compare pair. Cold
    // transport belongs to the dedicated repository test.
    QAction* testDataAction = window->findChild<QAction*>(
            QStringLiteral("AnnotationUseTestData"));
    if (!testDataAction || !testDataAction->isEnabled()) {
        std::fprintf(stderr, "Use Test Data action contract failed\n");
        return 1;
    }
    if (ecvTestDataRepository::instance().isDatasetAvailable(
                ecvTestDataRepository::Dataset::AnyLabeling)) {
        auto* status =
                window->findChild<QLabel*>(QStringLiteral("AnnotationStatus"));
        const QString demoDir =
                QDir(ecvTestDataRepository::dataRoot())
                        .filePath(QStringLiteral("anylabeling_demo"));
        QAction* imageModes = window->findChild<QAction*>(
                QStringLiteral("AnnotationTestImageModes"));
        if (!imageModes || !status) {
            std::fprintf(stderr, "Use Test Data menu entries missing\n");
            return 1;
        }
        imageModes->trigger();
        QCoreApplication::processEvents();
        auto* files = window->findChild<QListWidget*>(
                QStringLiteral("AnnotationFiles"));
        auto* objects = window->findChild<QListWidget*>(
                QStringLiteral("AnnotationObjects"));
        if (!files || files->count() != 26 || files->currentRow() != 0 ||
            !objects || objects->count() == 0 ||
            !status->text().contains(QStringLiteral("Official test data")) ||
            !QFileInfo(QDir(demoDir).filePath(QStringLiteral(
                               "image_modes/01_rectangle_demo.jpg")))
                     .isFile()) {
            std::fprintf(stderr,
                         "Use Test Data warm fill failed: files=%d row=%d "
                         "objects=%d status=\"%s\"\n",
                         files ? files->count() : -1,
                         files ? files->currentRow() : -1,
                         objects ? objects->count() : -1,
                         status ? status->text().toUtf8().constData() : "");
            return 1;
        }
        const int firstUnitShapes = objects->count();
        // Point cloud: the KITTI sample must land in the point-cloud
        // window through its public openFile entry.
        QAction* pointCloud = window->findChild<QAction*>(
                QStringLiteral("AnnotationTestPointCloud"));
        if (!pointCloud) {
            std::fprintf(stderr, "Point cloud test data entry missing\n");
            return 1;
        }
        pointCloud->trigger();
        QCoreApplication::processEvents();
        if (!status->text().contains(QStringLiteral("KITTI cuboid sample "
                                                    "loaded"))) {
            std::fprintf(stderr,
                         "Point cloud test-data fill failed: status=\"%s\"\n",
                         status->text().toUtf8().constData());
            return 1;
        }
        // Video tracking: the demo mp4 must reach the SAM3 video tab.
        QAction* videoTracking = window->findChild<QAction*>(
                QStringLiteral("AnnotationTestVideoTracking"));
        if (!videoTracking) {
            std::fprintf(stderr, "Video tracking test data entry missing\n");
            return 1;
        }
        // This gate checks input routing, not tracker inference. Leave the
        // existing model selector on Browse so opening a video cannot load
        // cached weights or ask to download an uncached multi-GB model.
        openVideo->trigger();
        videoModel =
                window->findChild<QComboBox*>(QStringLiteral("SAM3VideoModel"));
        const int browse = videoModel ? videoModel->findData("__browse__") : -1;
        if (browse < 0) return 1;
        videoModel->setCurrentIndex(browse);
        videoTracking->trigger();
        QCoreApplication::processEvents();
        // Success evidence: either our confirmation status, or the video
        // tab having already taken over the status with its video summary.
        if (!status->text().contains(QStringLiteral("Tracking demo loaded")) &&
            !status->text().contains(QStringLiteral("Video: demo_video.mp4"))) {
            std::fprintf(stderr,
                         "Video tracking test-data fill failed: "
                         "status=\"%s\"\n",
                         status->text().toUtf8().constData());
            return 1;
        }
        // Compare view: the fill copies the visible half into the session
        // area, opens it and pairs it against the infrared folder.
        QAction* compareView = window->findChild<QAction*>(
                QStringLiteral("AnnotationTestCompareView"));
        if (!compareView) {
            std::fprintf(stderr, "Compare view test data entry missing\n");
            return 1;
        }
        compareView->trigger();
        QCoreApplication::processEvents();
        if (!status->text().contains(QStringLiteral("Compare view: slide"))) {
            std::fprintf(stderr,
                         "Compare view test-data fill failed: "
                         "status=\"%s\"\n",
                         status->text().toUtf8().constData());
            return 1;
        }
        std::fprintf(stdout,
                     "Use Test Data warm fill: 26 image inputs + pointcloud "
                     "+ video + compare OK (first unit shapes=%d)\n",
                     firstUnitShapes);
    } else {
        std::fprintf(stdout,
                     "Use Test Data warm fill skipped (dataset not cached; "
                     "the repository test owns cold transport)\n");
    }
    // Train one-click fill: with the warm cache, the Data tab's Use Test
    // Data button must load the official Detect sample, build a real
    // dataset and fill Data/Model/epochs so Config > Next passes the
    // data-file validation without any manual input.
    if (ecvTestDataRepository::instance().isDatasetAvailable(
                ecvTestDataRepository::Dataset::AnyLabeling)) {
        QMenu* trainMenuForFill = nullptr;
        for (QAction* action : window->menuBar()->actions())
            if (action->text() == QStringLiteral("Train"))
                trainMenuForFill = action->menu();
        if (!trainMenuForFill) {
            std::fprintf(stderr, "Train fill: Train menu missing\n");
            return 1;
        }
        trainMenuForFill->actions().first()->trigger();
        QCoreApplication::processEvents();
        QDialog* fillDialog = nullptr;
        for (QDialog* dialog : window->findChildren<QDialog*>())
            if (qstrcmp(dialog->metaObject()->className(),
                        "UltralyticsTrainDialog") == 0)
                fillDialog = dialog;
        QPushButton* fillButton = nullptr;
        if (fillDialog)
            for (QPushButton* button : fillDialog->findChildren<QPushButton*>())
                if (button->text() == QStringLiteral("Use Test Data"))
                    fillButton = button;
        if (!fillDialog || !fillButton) {
            std::fprintf(stderr,
                         "Train fill: dialog or Use Test Data button "
                         "missing\n");
            return 1;
        }
        fillButton->click();
        QCoreApplication::processEvents();
        QTabWidget* fillTabs = fillDialog->findChild<QTabWidget*>();
        QLineEdit* dataEdit = nullptr;
        QLineEdit* modelEdit = nullptr;
        QSpinBox* epochsSpin = nullptr;
        for (QLineEdit* edit : fillDialog->findChildren<QLineEdit*>()) {
            if (edit->text().endsWith(QStringLiteral("data.yaml")))
                dataEdit = edit;
        }
        for (QLineEdit* edit : fillDialog->findChildren<QLineEdit*>()) {
            if (edit->text().endsWith(QStringLiteral(".pt"))) modelEdit = edit;
        }
        for (QSpinBox* spin : fillDialog->findChildren<QSpinBox*>())
            if (spin->value() == 3) epochsSpin = spin;
        if (!fillTabs || fillTabs->currentIndex() != 1 || !dataEdit ||
            !QFileInfo::exists(dataEdit->text()) || !modelEdit || !epochsSpin) {
            std::fprintf(stderr,
                         "Train fill failed: tab=%d data=\"%s\" model=%d "
                         "epochs=%d\n",
                         fillTabs ? fillTabs->currentIndex() : -1,
                         dataEdit ? dataEdit->text().toUtf8().constData() : "",
                         modelEdit != nullptr, epochsSpin != nullptr);
            return 1;
        }
        std::fprintf(stdout, "Train one-click fill: data=\"%s\" model=\"%s\"\n",
                     dataEdit->text().toUtf8().constData(),
                     modelEdit->text().toUtf8().constData());
        fillDialog->close();
        QCoreApplication::processEvents();
        QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
        QCoreApplication::processEvents();
    }
    // Close the heavyweight test-data windows (the point-cloud renderer
    // and the SAM3 video tab) before the app teardown, mirroring the user
    // flow: their worker threads must not outlive the QApplication.
    for (QWidget* widget : window->findChildren<QWidget*>()) {
        const QByteArray className = widget->metaObject()->className();
        if (className == QByteArrayLiteral("PointCloudWindow") ||
            className == QByteArrayLiteral("VideoTab")) {
            QWidget* topLevel = widget->window();
            if (topLevel && topLevel != window) topLevel->close();
        }
    }
    QCoreApplication::processEvents();
    for (int waited = 0; waited < 100; ++waited) {
        bool busy = false;
        for (QWidget* widget : window->findChildren<QWidget*>()) {
            const QByteArray className = widget->metaObject()->className();
            if (className == QByteArrayLiteral("PointCloudWindow") ||
                className == QByteArrayLiteral("VideoTab")) {
                busy = true;
                break;
            }
        }
        if (!busy) break;
        QEventLoop loop;
        QTimer::singleShot(50, &loop, &QEventLoop::quit);
        loop.exec();
    }
    if (!mmgdImportRoundTrip(window)) return 1;
    if (!pendingAutoLabelingRoundTrip(window)) return 1;
    if (!attributeDefaultsRoundTrip(window)) return 1;
    if (!batchLabelRoundTrip(window)) return 1;
    window->close();
    QCoreApplication::processEvents();
    // Reopen reuse: closing hides the workspace; a second trigger must
    // restore the same window instead of rebuilding the widget tree.
    {
        pluginActions.first()->trigger();
        QCoreApplication::processEvents();
        QMainWindow* reopened = nullptr;
        for (QWidget* widget : QApplication::topLevelWidgets()) {
            if (widget->objectName() == QStringLiteral("qAnyLabelingWorkspace"))
                reopened = qobject_cast<QMainWindow*>(widget);
        }
        if (reopened) {
            // The reused workspace has no parent in this harness; delete it
            // explicitly so its worker thread cannot outlive QApplication.
            delete reopened;
            QCoreApplication::processEvents();
        }
    }
    // A fresh workspace restores user references, including missing files.
    QSettings().setValue("qAnyLabeling/customModels", customReferences);
    if (!QFile::remove(customPath)) return 1;
    pluginActions.first()->trigger();
    QCoreApplication::processEvents();
    QMainWindow* restored = nullptr;
    for (QWidget* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == "qAnyLabelingWorkspace")
            restored = qobject_cast<QMainWindow*>(widget);
    auto* restoredModels =
            restored ? restored->findChild<QComboBox*>("AnnotationModelFamily")
                     : nullptr;
    if (!restoredModels) return 1;
    bool restoredReference = false;
    for (int i = 0; i < restoredModels->count(); ++i)
        restoredReference |= restoredModels->itemText(i).contains(customPath);
    if (!restoredReference) {
        std::fprintf(stderr,
                     "A missing custom GGUF reference disappeared during "
                     "workspace restoration\n");
        return 1;
    }
    if (!downloadProgressRoundTrip(restored)) return 1;
    QString recipeName;
    if (!wave2RoundTrip(restored, &recipeName)) return 1;
    delete restored;
    pluginActions.first()->trigger();
    QCoreApplication::processEvents();
    QMainWindow* recipeRestored = nullptr;
    for (QWidget* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == "qAnyLabelingWorkspace")
            recipeRestored = qobject_cast<QMainWindow*>(widget);
    auto* recipeModels = recipeRestored ? recipeRestored->findChild<QComboBox*>(
                                                  "AnnotationModelFamily")
                                        : nullptr;
    if (!recipeModels || recipeModels->findText(recipeName) < 0) return 1;
    recipeModels->setCurrentText(recipeName);
    const auto* recipeConfidence =
            recipeRestored->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    const auto* recipeIou =
            recipeRestored->findChild<QDoubleSpinBox*>("AnnotationIou");
    if (!recipeConfidence || !recipeIou ||
        qAbs(recipeConfidence->value() - .37) > .001 ||
        qAbs(recipeIou->value() - .62) > .001)
        return 1;
    std::puts("Wave 2 YAML recipe reload: PASS");
    delete recipeRestored;
    return 0;
}
