// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Drives the real "Run (i)" button of the qAnyLabeling workspace with real
// AICore models: RAM image tags and RelateAnything edges. Models and sample
// images come from the shared data cache; when they are absent the test is
// skipped (exit 77) instead of downloading.

#include <QtCompat.h>
#include <aicore/attribute_capi.h>
#include <aicore/backend_capi.h>
#include <aicore/dfine_capi.h>
#include <aicore/facedetect_capi.h>
#include <aicore/grounding_capi.h>
#include <aicore/rfdetr_capi.h>
#include <aicore/rmbg_capi.h>
#include <aicore/sam3_capi.h>
#include <aicore/vision_language_capi.h>
#include <aicore/wevisone_capi.h>
#include <aicore/yolo_capi.h>
#include <ecvAssetIntegrity.h>
#include <ecvModelDownloader.h>
#include <ecvStdPluginInterface.h>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QImage>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPlainTextEdit>
#include <QPluginLoader>
#include <QPointer>
#include <QProgressDialog>
#include <QPushButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QTableWidget>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QTimer>
#include <QTreeWidget>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>

#include "AnnotationCanvas.h"
#include "AnnotationTagging.h"
#include "BatchCommandHost.h"
#include "ecvTestDataRepository.h"

namespace {

// Cache preparation requires regular files. Retain the exact model bytes
// without duplicating large assets on the same filesystem; copy across disks.
bool stageModel(const QString& source, const QString& destination) {
    const QString canonical = QFileInfo(source).canonicalFilePath();
    if (canonical.isEmpty()) return false;
    std::error_code error;
    std::filesystem::create_hard_link(
            std::filesystem::u8path(canonical.toUtf8().constData()),
            std::filesystem::u8path(destination.toUtf8().constData()), error);
    return !error || QFile::copy(source, destination);
}

/** Explicit AICore catalog cache path of a published file (no
 *  environment injection: each task catalog owns its cache directory). */
template <typename Directory, typename Release>
QString catalogWeight(const char* filename,
                      Directory directory,
                      Release release) {
    char* raw = directory();
    if (!raw) return {};
    const QByteArray owned(raw);
    release(raw);
    return QDir(QString::fromUtf8(owned))
            .filePath(QString::fromLatin1(filename));
}

/** Converted PULC weight of the attribute catalog. */
QString attributeCatalogWeight(const char* filename) {
    return catalogWeight(filename, aicore_attribute_model_cache_dir,
                         aicore_attribute_free_buffer);
}

/** WeVisOne-VL catalog weight (VLM, mmproj or mask decoder). */
QString wevisoneCatalogWeight(const char* filename) {
    return catalogWeight(filename, aicore_wevisone_model_cache_dir,
                         aicore_wevisone_free_buffer);
}

bool check(bool condition, const char* message) {
    if (!condition) std::fprintf(stderr, "FAIL: %s\n", message);
    return condition;
}

bool finishPendingObject(QMainWindow* window) {
    QAction* finish = nullptr;
    for (auto* action : window->findChildren<QAction*>()) {
        if (action->property("qAnyShortcutId").toString() ==
            "toggle_auto_use_last_label")
            action->setChecked(true);
        if (action->property("qAnyShortcutId").toString() ==
            "auto_labeling_finish_object")
            finish = action;
    }
    if (!finish) return false;
    finish->trigger();
    return true;
}

QString dataRoot() {
    const QByteArray env = qgetenv("CLOUDVIEWER_DATA_ROOT");
    return env.isEmpty()
                   ? QDir::home().filePath(QStringLiteral("cloudViewer_data"))
                   : QString::fromLocal8Bit(env);
}

bool waitFor(const std::function<bool()>& condition, int timeoutMs) {
    QElapsedTimer timer;
    timer.start();
    while (timer.elapsed() < timeoutMs) {
        QEventLoop events;
        QTimer::singleShot(10, &events, &QEventLoop::quit);
        events.exec();
        if (condition()) return true;
    }
    return condition();
}

QJsonObject readJson(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return QJsonDocument::fromJson(file.readAll()).object();
}

QWidget* findCanvas(QWidget* window) {
    for (QWidget* widget : window->findChildren<QWidget*>())
        if (QByteArray(widget->metaObject()->className()) == "AnnotationCanvas")
            return widget;
    return nullptr;
}

bool selectModel(QMainWindow* window,
                 const QString& family,
                 const QString& filename) {
    auto* models = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationModelFamily"));
    auto* quant = window->findChild<QComboBox*>(
            QStringLiteral("AnnotationQuantization"));
    auto* backend =
            window->findChild<QComboBox*>(QStringLiteral("AnnotationBackend"));
    if (!models || !quant || !backend) return false;
    const int familyIndex = models->findText(family);
    if (familyIndex < 0) {
        std::fprintf(stderr, "Missing model family: %s (%d choices)\n",
                     family.toUtf8().constData(), models->count());
        return false;
    }
    models->setCurrentIndex(familyIndex);
    const int quantIndex = quant->findData(filename);
    int cpuIndex = backend->findData(QStringLiteral("cpu"));
    if (cpuIndex < 0 && backend->count() == 1 &&
        backend->itemData(0).toString() == QStringLiteral("auto") &&
        backend->itemText(0) == QStringLiteral("Auto (CPU)") &&
        QByteArray(aicore_auto_device_order()) == "CPU" &&
        aicore_device_available("cpu")) {
        // A build with no separately registered backend still resolves the
        // public auto device to its CPU fallback. Keep the test on CPU without
        // requiring the registry to invent a second device row.
        cpuIndex = 0;
    }
    if (quantIndex < 0 || cpuIndex < 0) {
        std::fprintf(stderr,
                     "Model selection indices: weights=%d cpu=%d for %s\n",
                     quantIndex, cpuIndex, filename.toUtf8().constData());
        for (int i = 0; i < backend->count(); ++i)
            std::fprintf(stderr, "Backend choice: %s (%s)\n",
                         backend->itemText(i).toUtf8().constData(),
                         backend->itemData(i).toString().toUtf8().constData());
        return false;
    }
    quant->setCurrentIndex(quantIndex);
    backend->setCurrentIndex(cpuIndex);
    return true;
}

bool importCustomModel(QMainWindow* window,
                       const QString& filename,
                       const QString& path) {
    auto* browse = window->findChild<QPushButton*>("AnnotationModelBrowse");
    if (!browse) return false;
    bool imported = false;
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
                filename, Qt::MatchExactly | Qt::MatchRecursive, 0);
        if (rows.size() != 1) {
            dialog->reject();
            return;
        }
        tree->setCurrentItem(rows.front());
        QTimer::singleShot(0, [&]() {
            auto* fileDialog = qobject_cast<QFileDialog*>(
                    QApplication::activeModalWidget());
            if (fileDialog) qtCompatFileDialogSelectAndAccept(fileDialog, path);
        });
        importModel->click();
        imported = dialog->result() == QDialog::Accepted;
    });
    browse->click();
    return imported;
}

// Wait for the window to handle the worker result, including an automatic
// prompt preview that is already running when this function is called.
bool waitForInference(QMainWindow* window, QString* statusOut, qint64* msOut) {
    auto* status =
            window->findChild<QLabel*>(QStringLiteral("AnnotationStatus"));
    if (!status) return false;
    const QString sentinel = QStringLiteral("<running>");
    QElapsedTimer timer;
    timer.start();
    // Status trajectory: the run path is event-driven, so the sequence of
    // status texts (not just the last one) is the diagnostic evidence.
    QString lastText = sentinel;
    // "Running ...", "Preparing ...", "Downloading ..." and the progress line
    // ("18.7 KB / 23.3 MB (0%)") are progress, not a result.
    const bool done = waitFor(
            [&]() {
                const QString text = status->text();
                if (text != lastText) {
                    lastText = text;
                    std::fprintf(stderr, "[runAndWait %lldms] status=\"%s\"\n",
                                 timer.elapsed(), text.toUtf8().constData());
                }
                const auto* downloader =
                        window->findChild<ecvModelDownloader*>();
                if (downloader && downloader->isBusy()) return false;
                return text != sentinel &&
                       !text.startsWith(QStringLiteral("Running")) &&
                       !text.startsWith(QStringLiteral("Preparing")) &&
                       !text.startsWith(QStringLiteral("Downloading")) &&
                       !(text.contains(QStringLiteral(" / ")) &&
                         text.contains(QStringLiteral("%")));
            },
            600000);
    if (msOut) *msOut = timer.elapsed();
    std::fprintf(stderr, "[runAndWait done=%d] final=\"%s\"\n", done,
                 status->text().toUtf8().constData());
    if (statusOut) *statusOut = status->text();
    return done;
}

bool runAndWait(
        QMainWindow* window,
        QString* statusOut,
        qint64* msOut,
        const QString& buttonName = QStringLiteral("AnnotationRunModel")) {
    auto* status = window->findChild<QLabel*>("AnnotationStatus");
    auto* run = window->findChild<QPushButton*>(buttonName);
    if (!status || !run) return false;
    status->setText(QStringLiteral("<running>"));
    std::fprintf(stderr, "[runAndWait] click: %s\n",
                 buttonName.toUtf8().constData());
    run->click();
    return waitForInference(window, statusOut, msOut);
}

bool selectClassFilter(QMainWindow* window,
                       const QStringList& selected,
                       const QStringList& previous = {}) {
    auto* button = window->findChild<QPushButton*>("AnnotationClassesFilter");
    if (!button) return false;
    bool accepted = false;
    for (int phase = 0; phase < 3; ++phase) {
        QTimer::singleShot(0, window, [&]() {
            auto* dialog = window->findChild<QDialog*>(
                    "AnnotationClassesFilterDialog");
            if (!dialog) return;
            auto* list =
                    dialog->findChild<QListWidget*>("AnnotationFilterClasses");
            if (list) {
                auto* search =
                        dialog->findChild<QLineEdit*>("AnnotationClassSearch");
                auto* confirm = dialog->findChild<QPushButton*>(
                        "AnnotationConfirmClasses");
                auto* cancel = dialog->findChild<QPushButton*>(
                        "AnnotationCancelClasses");
                auto* toggle = dialog->findChild<QPushButton*>(
                        "AnnotationToggleClasses");
                if (!search || !confirm || !cancel || !toggle ||
                    list->count() == 0) {
                    dialog->reject();
                    return;
                }
                const auto& initial = phase == 2 ? selected : previous;
                for (int i = 0; i < list->count(); ++i) {
                    const auto* item = list->item(i);
                    if (!check((item->checkState() == Qt::Checked) ==
                                       (initial.isEmpty() ||
                                        initial.contains(item->text())),
                               "Cancel and reopen retain the committed class "
                               "filter")) {
                        dialog->reject();
                        return;
                    }
                }
                if (phase == 2) {
                    cancel->click();
                    accepted = true;
                    return;
                }
                if (!selected.isEmpty()) {
                    search->setText("  " + selected.first().toUpper() + "  ");
                    int visible = 0;
                    for (int i = 0; i < list->count(); ++i) {
                        const auto* item = list->item(i);
                        if (!check(item->isHidden() !=
                                           item->text().contains(
                                                   selected.first(),
                                                   Qt::CaseInsensitive),
                                   "Source class search trims and ignores "
                                   "case")) {
                            dialog->reject();
                            return;
                        }
                        visible += !item->isHidden();
                    }
                    if (!check(visible > 0,
                               "Selected classes exist in vocabulary")) {
                        dialog->reject();
                        return;
                    }
                    if (phase == 0) {
                        bool all = true;
                        for (int i = 0; i < list->count(); ++i)
                            if (!list->item(i)->isHidden() &&
                                list->item(i)->checkState() != Qt::Checked)
                                all = false;
                        toggle->click();
                        for (int i = 0; i < list->count(); ++i) {
                            const auto* item = list->item(i);
                            if (!check((item->checkState() == Qt::Checked) ==
                                               (item->isHidden()
                                                        ? initial.isEmpty() ||
                                                                  initial.contains(
                                                                          item->text())
                                                        : !all),
                                       "Select or deselect all affects only "
                                       "visible classes")) {
                                dialog->reject();
                                return;
                            }
                        }
                    }
                }
                if (phase == 0) {
                    cancel->click();
                    accepted = true;
                    return;
                }
                search->clear();
                for (int i = 0; i < list->count(); ++i)
                    list->item(i)->setCheckState(
                            selected.contains(list->item(i)->text())
                                    ? Qt::Checked
                                    : Qt::Unchecked);
                confirm->click();
            } else {
                dialog->reject();
                return;
            }
            accepted = dialog->result() == QDialog::Accepted;
        });
        button->click();
        if (!accepted) return false;
        accepted = false;
    }
    return true;
}

bool setRamOptions(QMainWindow* window,
                   const QString& mode,
                   const QStringList& deleted,
                   const QStringList& retained) {
    auto* button = window->findChild<QPushButton*>("AnnotationRamOptions");
    if (!button) return false;
    bool accepted = false;
    QTimer::singleShot(0, window, [&]() {
        auto* dialog =
                window->findChild<QDialog*>("AnnotationRamOptionsDialog");
        if (!dialog) return;
        auto* language = dialog->findChild<QComboBox*>("RamTagMode");
        auto* remove = dialog->findChild<QPlainTextEdit*>("RamDeleteTags");
        auto* keep = dialog->findChild<QPlainTextEdit*>("RamFilterTags");
        auto* buttons = dialog->findChild<QDialogButtonBox*>();
        if (!language || !remove || !keep || !buttons) {
            dialog->reject();
            return;
        }
        language->setCurrentIndex(language->findData(mode));
        remove->setPlainText(deleted.join('\n'));
        keep->setPlainText(retained.join('\n'));
        buttons->button(QDialogButtonBox::Ok)->click();
        accepted = dialog->result() == QDialog::Accepted;
    });
    button->click();
    return accepted;
}

int runOcr(QMainWindow* window,
           const QTemporaryDir& work,
           const QString& root,
           const QString& device) {
    const QString image = work.filePath("text.jpg");
    const QString second = work.filePath("other.jpg");
    const QString sidecar = work.filePath("text.json");
    const QString source = root + "ppocr_testdata/scenes/ppocrv4_en.jpg";
    if (!check(QFile::copy(source, image) && QFile::copy(source, second),
               "copy OCR fixture"))
        return 1;
    auto write = [&](const QJsonObject& document) {
        QFile file(sidecar);
        return file.open(QIODevice::WriteOnly) &&
               file.write(QJsonDocument(document).toJson()) > 0;
    };
    const QJsonObject manual{
            {"label", "manual"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{1, 1}, QJsonArray{10, 10}}},
            {"description", "untouched"},
            {"fixture_extra", 17}};
    if (!write({{"imagePath", "text.jpg"},
                {"checked", true},
                {"fixture_meta", 42},
                {"shapes", QJsonArray{manual}}}))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    if (!check(selectModel(window, "PP-OCRv4 (en)", "ppocr-rec-en-q8_0.gguf"),
               "select English OCR"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    int deviceIndex = -1;
    for (int i = 0; i < backend->count(); ++i)
        if (backend->itemData(i).toString().contains(device,
                                                     Qt::CaseInsensitive)) {
            deviceIndex = i;
            break;
        }
    if (!check(deviceIndex >= 0, "OCR requested backend is enumerated"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    auto* layout = window->findChild<QComboBox*>("AnnotationOcrLayout");
    auto* skip = window->findChild<QPushButton*>("AnnotationOcrSkipDetection");
    if (!check(layout && layout->count() == 4 &&
                       layout->currentData().toString().isEmpty() && skip &&
                       !skip->isHidden() && skip->isCheckable() &&
                       !skip->isChecked() && skip->text() == "Skip Det (Off)",
               "OCR catalog layout picker defaults off and exposes skip "
               "detection toggle"))
        return 1;
    QString status;
    qint64 elapsed = 0;
    if (!check(runAndWait(window, &status, &elapsed) &&
                       status.contains("text region"),
               "run actual OCR")) {
        std::fprintf(stderr, "%s\n", status.toUtf8().constData());
        return 1;
    }
    QJsonObject document = readJson(sidecar);
    const QJsonArray detected = document["shapes"].toArray();
    if (!check(!detected.isEmpty() && document["fixture_meta"] == 42 &&
                       !document["checked"].toBool(),
               "OCR replaces prior annotations, preserves document metadata "
               "and saves unchecked state"))
        return 1;
    const QString customPath = work.filePath("renamed-recognizer.gguf");
    if (!check(QFile::copy(root + "ocr_models/ppocr-rec-en-q8_0.gguf",
                           customPath) &&
                       importCustomModel(window, "ppocr-rec-en-q8_0.gguf",
                                         customPath),
               "import renamed recognizer with catalog detector/classifier "
               "dependencies"))
        return 1;
    for (int i = 0; i < detected.size(); ++i) {
        const auto shape = detected[i].toObject();
        if (!check(shape["label"] == "text" && shape["group_id"] == i &&
                           shape["score"].toDouble() >= 0.5 &&
                           !shape.contains("reading_order"),
                   "OCR default ignores cached layout and uses consecutive "
                   "text groups"))
            return 1;
        for (const auto& point : shape["points"].toArray())
            for (const auto& coordinate : point.toArray())
                if (!check(coordinate.toDouble() == coordinate.toInt(),
                           "OCR corners use source integer-pixel contract"))
                    return 1;
    }
    QJsonObject selected = detected.first().toObject();
    // Exercise the real window's arbitrary-polygon path, rather than only
    // the worker API. Five fractional points must survive recognition,
    // autosave and undo/redo without being replaced by the normalized quad.
    auto selectedPoints = selected["points"].toArray();
    if (!check(selectedPoints.size() == 4, "detected OCR quadrilateral"))
        return 1;
    const auto cornerA = selectedPoints[0].toArray();
    const auto cornerB = selectedPoints[1].toArray();
    selectedPoints.insert(
            1,
            QJsonArray{
                    (cornerA[0].toDouble() + cornerB[0].toDouble()) / 2 + .25,
                    (cornerA[1].toDouble() + cornerB[1].toDouble()) / 2 + .25});
    selected.insert("points", selectedPoints);
    selected.insert("shape_type", "polygon");
    selected.insert("label", "custom-text-label");
    selected.insert("description", "before recognition");
    selected.insert("score", 0.123);
    selected.insert("group_id", 91);
    selected.insert("difficult", true);
    selected.insert("flags", QJsonObject{{"verified", true}});
    selected.insert("attributes", QJsonObject{{"kind", "invoice"}});
    selected.insert("kie_linking", QJsonArray{QJsonValue(QJsonArray{91, 92})});
    selected.insert("fixture_extra", 99);
    QJsonObject kept = detected.last().toObject();
    kept.insert("label", "manual");
    kept.insert("description", "untouched");
    kept.insert("fixture_extra", 17);
    QJsonObject locked = kept;
    locked.insert("locked", true);
    locked.insert("label", "locked-text");
    document.insert("checked", true);
    document.insert("shapes", QJsonArray{selected, kept, locked});
    if (!write(document)) return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, second));
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(objects && objects->count() == 3,
               "reload OCR existing-annotation fixture"))
        return 1;
    objects->item(0)->setSelected(true);
    objects->item(2)->setSelected(true);
    auto* statusLabel = window->findChild<QLabel*>("AnnotationStatus");
    statusLabel->setText(QStringLiteral("toggle-only marker"));
    skip->click();
    QApplication::processEvents();
    if (!check(skip->isChecked() && skip->text() == "Skip Det (On)" &&
                       statusLabel->text() == "toggle-only marker" &&
                       readJson(sidecar)["shapes"].toArray() ==
                               QJsonArray{selected, kept, locked},
               "skip-detection toggle changes state without running OCR"))
        return 1;
    objects->clearSelection();
    window->findChild<QPushButton*>("AnnotationRunModel")->click();
    if (!check(readJson(sidecar)["shapes"].toArray() ==
                               QJsonArray{selected, kept, locked} &&
                       statusLabel->text().contains("Select at least one"),
               "No selected OCR regions leaves all annotations untouched"))
        return 1;
    objects->item(0)->setSelected(true);
    objects->item(2)->setSelected(true);
    if (!check(runAndWait(window, &status, &elapsed) &&
                       status.contains("text region"),
               "ordinary Run recognizes existing OCR regions"))
        return 1;
    const auto updated = readJson(sidecar);
    const auto updatedShapes = updated["shapes"].toArray();
    const QJsonObject recognized = updatedShapes.first().toObject();
    const QJsonObject recognizedUnselected = updatedShapes[1].toObject();
    const auto description = recognized.value("description");
    bool preserved = recognized.keys() == selected.keys();
    for (auto it = selected.constBegin(); it != selected.constEnd(); ++it)
        if (it.key() != "description")
            preserved &= recognized.value(it.key()) == it.value();
    if (!check(!description.toString().isEmpty() &&
                       description != "before recognition" && preserved &&
                       recognizedUnselected == kept &&
                       updatedShapes[2].toObject() == locked &&
                       !updated["checked"].toBool(),
               "skip detection recognizes selected regions, preserves "
               "unselected shapes and metadata, and protects locked shapes"))
        return 1;
    QAction* undo = nullptr;
    QAction* redo = nullptr;
    for (auto* action : window->findChildren<QAction*>()) {
        if (action->text() == "Undo") undo = action;
        if (action->text() == "Redo") redo = action;
    }
    if (!check(undo && redo && undo->isEnabled(),
               "OCR recognition has one undo checkpoint"))
        return 1;
    undo->trigger();
    if (!check(readJson(sidecar)["shapes"].toArray().first().toObject() ==
                       selected,
               "undo OCR transcription"))
        return 1;
    redo->trigger();
    if (!check(readJson(sidecar)["shapes"].toArray() ==
                       updated["shapes"].toArray(),
               "redo OCR transcription")) {
        std::fprintf(stderr, "redo enabled=%d expected=%s actual=%s\n",
                     redo->isEnabled(),
                     QJsonDocument(updated["shapes"].toArray())
                             .toJson(QJsonDocument::Compact)
                             .constData(),
                     QJsonDocument(readJson(sidecar)["shapes"].toArray())
                             .toJson(QJsonDocument::Compact)
                             .constData());
        return 1;
    }
    // The source replacement path prepends locked annotations to the new
    // results; only the old unlocked objects are removed.
    QJsonArray replaced{locked};
    for (const auto& shape : detected) replaced.append(shape);
    statusLabel->setText(QStringLiteral("toggle-only marker"));
    skip->click();
    QApplication::processEvents();
    if (!check(!skip->isChecked() && skip->text() == "Skip Det (Off)" &&
                       statusLabel->text() == "toggle-only marker" &&
                       readJson(sidecar)["shapes"].toArray() ==
                               updated["shapes"].toArray(),
               "turning skip detection off does not run OCR"))
        return 1;
    if (!check(runAndWait(window, &status, &elapsed) &&
                       readJson(sidecar)["shapes"].toArray() == replaced,
               "ordinary Run after toggling off restores detection and "
               "preserves the locked object"))
        return 1;
    const int layoutIndex = layout->findData("pplcnet-layout-q8_0.gguf");
    if (!check(layoutIndex >= 0, "layout model comes from catalog")) return 1;
    layout->setCurrentIndex(layoutIndex);
    if (!check(runAndWait(window, &status, &elapsed), "explicit layout run"))
        return 1;
    int regions = 0;
    for (const auto& value : readJson(sidecar)["shapes"].toArray()) {
        const auto shape = value.toObject();
        if (!shape.contains("reading_order")) continue;
        if (!check(shape["label"] != "layout" &&
                           !shape["label"].toString().isEmpty(),
                   "layout annotation displays its actual class name"))
            return 1;
        ++regions;
    }
    if (!check(regions > 0, "explicit layout stage produces regions")) return 1;
    layout->setCurrentIndex(0);
    if (!check(runAndWait(window, &status, &elapsed) &&
                       readJson(sidecar)["shapes"].toArray() == replaced,
               "turning layout off invalidates the resident OCR session"))
        return 1;
    std::fprintf(stdout,
                 "OCR %s: %d text shapes; "
                 "skip/save/metadata/undo/redo/default/explicit-layout PASS "
                 "(%d layout regions)\n",
                 device.toUtf8().constData(), detected.size(), regions);
    return 0;
}

int runTagged(QMainWindow* window,
              const QTemporaryDir& work,
              const QString& root,
              const QString& device,
              bool v5) {
    const QString path = work.filePath(QStringLiteral("horse.jpg"));
    if (!check(QFile::copy(
                       root + (v5 ? QStringLiteral("objects_detection_data/"
                                                   "images/bus.jpg")
                                  : QStringLiteral("relate_datasets/"
                                                   "demo_images/horse.jpg")),
                       path),
               "copy tagged detector fixture"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, path));
    if (!check(selectModel(window, v5 ? "yolov5m-source" : "yolov8s-world",
                           v5 ? "yolov5m-source-f32.gguf"
                              : "yolov8s-world-f16.gguf"),
               "select the existing detector catalog entry"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    int deviceIndex = -1;
    for (int i = 0; backend && i < backend->count(); ++i)
        if (backend->itemData(i).toString().contains(device,
                                                     Qt::CaseInsensitive)) {
            deviceIndex = i;
            break;
        }
    if (!check(deviceIndex >= 0, "composite requested backend is enumerated"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    auto* tagger = window->findChild<QComboBox*>("AnnotationObjectTagger");
    if (!check(tagger && !tagger->isHidden(), "object descriptions selector"))
        return 1;
    const int tagIndex = tagger->findData(
            v5 ? QStringLiteral("ram_swin_large_14m-f32.gguf")
               : QStringLiteral("ram_plus_swin_large_14m-q8_0.gguf"));
    if (!check(tagIndex > 0, "RAM catalog dependency")) return 1;
    tagger->setCurrentIndex(tagIndex);
    if (v5) {
        auto* confidence =
                window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
        auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
        auto* filter =
                window->findChild<QPushButton*>("AnnotationClassesFilter");
        if (!check(confidence && iou && filter && !filter->isHidden(),
                   "YOLOv5-RAM source threshold and class controls"))
            return 1;
        confidence->setValue(.25);
        iou->setValue(.45);
        if (!check(selectClassFilter(window, {"person", "car"}),
                   "Apply original person/car filter"))
            return 1;
    } else {
        auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
        if (!check(text, "world vocabulary field")) return 1;
        text->setText(QStringLiteral("person, horse"));
        auto* encoder = window->findChild<QComboBox*>("AnnotationTextEncoder");
        if (!check(encoder && encoder->findData(QStringLiteral(
                                      "clip-ViT-B-32-f16.gguf")) >= 0,
                   "World text encoder"))
            return 1;
        encoder->setCurrentIndex(
                encoder->findData(QStringLiteral("clip-ViT-B-32-f16.gguf")));
    }
    QString status;
    qint64 elapsed = 0;
    QTimer::singleShot(5, window, [tagger]() { tagger->setCurrentIndex(0); });
    if (!check(runAndWait(window, &status, &elapsed) &&
                       status.contains(QStringLiteral("changed")),
               "tagger change rejects in-flight result"))
        return 1;
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(objects && objects->count() == 0,
               "stale tagged result preserves canvas"))
        return 1;
    tagger->setCurrentIndex(tagIndex);
    if (!check(runAndWait(window, &status, &elapsed),
               "tagged detection completed"))
        return 1;
    if (!check(status.contains(device, Qt::CaseInsensitive),
               "composite ran on the requested backend"))
        return 1;
    std::fprintf(stdout, "tagged status: %s (%lld ms)\n", qPrintable(status),
                 static_cast<long long>(elapsed));
    const QString sidecar = work.filePath(QStringLiteral("horse.json"));
    const auto document = readJson(sidecar);
    const auto shapes = document["shapes"].toArray();
    if (!check(!shapes.isEmpty() && (!v5 || shapes.size() == 4) &&
                       document["tags"].toArray().isEmpty(),
               "object tags stay out of image-level tags"))
        return 1;
    for (const auto& value : shapes) {
        const auto shape = value.toObject();
        if (!check(!shape["description"].toString().isEmpty() &&
                           (!v5 || shape["label"] == "person" ||
                            shape["label"] == "car") &&
                           shape["shape_type"] == QStringLiteral("rectangle"),
                   "object description saved"))
            return 1;
        for (const auto& point : shape["points"].toArray()) {
            const auto p = point.toArray();
            if (!check(p[0].toDouble() == p[0].toInt() &&
                               p[1].toDouble() == p[1].toInt(),
                       "upstream integer crop endpoints"))
                return 1;
        }
    }
    QAction *undo = nullptr, *redo = nullptr;
    for (auto* action : window->findChildren<QAction*>()) {
        if (action->text() == QStringLiteral("Undo")) undo = action;
        if (action->text() == QStringLiteral("Redo")) redo = action;
    }
    if (!check(undo && redo && undo->isEnabled(), "tagged result undo"))
        return 1;
    undo->trigger();
    if (!check(readJson(sidecar)["shapes"].toArray().isEmpty(),
               "undo tagged objects"))
        return 1;
    redo->trigger();
    if (!check(readJson(sidecar)["shapes"].toArray() == shapes,
               "redo tagged objects"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, path));
    if (!check(objects->count() == shapes.size(), "reload tagged objects"))
        return 1;
    objects->setCurrentRow(0);
    auto* description =
            window->findChild<QPlainTextEdit*>("AnnotationDescription");
    if (!check(description &&
                       description->toPlainText() ==
                               shapes[0].toObject()["description"].toString(),
               "reload object description"))
        return 1;
    auto* options = window->findChild<QPushButton*>("AnnotationRamOptions");
    if (!check(options && !options->isHidden() &&
                       setRamOptions(window, "zh", {}, {}) &&
                       runAndWait(window, &status, &elapsed),
               "object RAM exposes and applies the shared tag options"))
        return 1;
    const auto translated = readJson(sidecar)["shapes"].toArray();
    if (!check(translated.size() == shapes.size(),
               "tag options preserve detected objects"))
        return 1;
    for (int i = 0; i < shapes.size(); ++i) {
        const auto original = shapes[i].toObject();
        QStringList expected;
        for (const auto& name : original["description"].toString().split(" | "))
            expected.append(annotationRamTag(name, "zh"));
        auto actual = translated[i].toObject();
        if (!check(actual.take("description").toString() ==
                           expected.join(" | "),
                   "object descriptions translate after source-order tag "
                   "selection"))
            return 1;
        auto geometry = original;
        geometry.remove("description");
        if (!check(actual == geometry,
                   "RAM presentation options preserve object geometry and "
                   "metadata"))
            return 1;
    }
    if (!check(setRamOptions(window, "en", {}, {"not a model label"}) &&
                       runAndWait(window, &status, &elapsed),
               "object RAM accepts source keep-only filtering"))
        return 1;
    for (const auto& shape : readJson(sidecar)["shapes"].toArray())
        if (!check(shape.toObject()["description"].toString().isEmpty(),
                   "empty object tagging output clears the old description"))
            return 1;
    if (!check(setRamOptions(window, "en", {}, {}) &&
                       runAndWait(window, &status, &elapsed) &&
                       readJson(sidecar)["shapes"].toArray() == shapes,
               "clearing object RAM options restores the original complete "
               "result"))
        return 1;
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    if (!check(confidence, "Detector confidence is exposed")) return 1;
    const double originalConfidence = confidence->value();
    confidence->setValue(1.0);
    if (!check(runAndWait(window, &status, &elapsed) &&
                       readJson(sidecar)["shapes"].toArray().isEmpty(),
               "successful zero-object composite result replaces old "
               "annotations"))
        return 1;
    undo->trigger();
    if (!check(readJson(sidecar)["shapes"].toArray() == shapes,
               "empty composite result has a working undo checkpoint"))
        return 1;
    confidence->setValue(originalConfidence);
    return 0;
}

int runClassifier(QMainWindow* window,
                  const QTemporaryDir& work,
                  const QString& root,
                  const QString& family,
                  const QString& model,
                  const QString& capture) {
    const QString image = work.filePath(QStringLiteral("bus.jpg"));
    const QString sidecar = work.filePath(QStringLiteral("bus.json"));
    if (!check(QFile::copy(root + "objects_detection_data/images/bus.jpg",
                           image),
               "copy classifier fixture"))
        return 1;
    const QJsonObject shape{
            {"label", "manual"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{10, 10}, QJsonArray{100, 100}}},
            {"flags", QJsonObject{}},
            {"fixture_extra", 17}};
    for (const QString& name :
         {QStringLiteral("bus"), QStringLiteral("bus2")}) {
        if (name != "bus" && !QFile::copy(image, work.filePath(name + ".jpg")))
            return 1;
        QFile file(work.filePath(name + ".json"));
        if (!file.open(QIODevice::WriteOnly)) return 1;
        file.write(QJsonDocument(
                           QJsonObject{{"version", "4.1.3"},
                                       {"imagePath", QString(name + ".jpg")},
                                       {"imageData", QJsonValue::Null},
                                       {"flags",
                                        QJsonObject{{"old_manual_flag", true}}},
                                       {"shapes", QJsonArray{shape}},
                                       {"fixture_extra", "preserved"}})
                           .toJson());
    }
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    if (!check(selectModel(window, family, model), "select classifier model"))
        return 1;
    if (family == QStringLiteral("yolo11s-cls-source")) {
        auto* quant = window->findChild<QComboBox*>("AnnotationQuantization");
        if (!check(quant && quant->findData(QStringLiteral(
                                    "yolo11s-cls-source-attention-f16-q8_0."
                                    "gguf")) >= 0,
                   "Mixed precision remains a quantization of the source "
                   "classifier"))
            return 1;
    }
    auto* action =
            window->findChild<QAction*>("AnnotationImageClassifierAction");
    if (!check(action && action->isEnabled(), "classifier action available"))
        return 1;
    bool valid = false;
    bool closedInFlight = false;
    QJsonObject savedFlags;
    QTimer::singleShot(0, window, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if (!check(dialog &&
                           dialog->objectName() == "AnnotationImageClassifier",
                   "classifier dialog opened"))
            return;
        auto* ai = dialog->findChild<QPushButton*>("ClassifierAI");
        auto* page = dialog->findChild<QLineEdit*>("ClassifierPage");
        if (!check(ai && page, "classifier controls available")) {
            dialog->reject();
            return;
        }
        auto launch = [&](bool batch = false) {
            bool selected = false;
            QTimer choose;
            choose.setInterval(10);
            QObject::connect(&choose, &QTimer::timeout, [&]() {
                auto* input = qobject_cast<QInputDialog*>(
                        QApplication::activeModalWidget());
                if (!input) {
                    auto* range = qobject_cast<QDialog*>(
                            QApplication::activeModalWidget());
                    if (range &&
                        range->objectName() == "AnnotationBatchRangeDialog") {
                        range->findChild<QSpinBox*>("AnnotationBatchFrom")
                                ->setValue(1);
                        range->findChild<QSpinBox*>("AnnotationBatchTo")
                                ->setValue(2);
                        range->accept();
                    }
                    return;
                }
                auto* combo = input->findChild<QComboBox*>();
                const int index = combo ? combo->findText(family) : -1;
                if (index < 0) {
                    input->reject();
                    return;
                }
                combo->setCurrentIndex(index);
                selected = true;
                input->accept();
            });
            choose.start();
            auto* action = dialog->findChild<QAction*>(
                    batch ? "ClassifierLocalAutoRun" : "ClassifierLocalAI");
            if (!action) return false;
            action->trigger();
            return selected;
        };
        if (!check(launch() && !ai->isEnabled() && !page->isEnabled(),
                   "classification disables conflicting controls")) {
            dialog->reject();
            return;
        }
        if (!check(waitFor(
                           [&]() {
                               return ai->isEnabled() &&
                                      dialog->findChildren<QCheckBox*>(
                                                    "ClassifierCategory")
                                                      .size() == 1000;
                           },
                           600000),
                   "classification returns all 1000 categories")) {
            dialog->reject();
            return;
        }
        const auto saved = readJson(sidecar);
        const auto flags = saved["flags"].toObject();
        savedFlags = flags;
        int selected = 0;
        for (auto it = flags.begin(); it != flags.end(); ++it)
            selected += it.value().toBool();
        valid = check(flags.size() == 1000 && selected == 1 &&
                              !flags.contains("old_manual_flag"),
                      "classification replaces flags with one trained class") &&
                check(saved["fixture_extra"] == "preserved" &&
                              saved["shapes"].toArray().size() == 1 &&
                              saved["shapes"].toArray()[0]
                                              .toObject()["fixture_extra"] ==
                                      17,
                      "classification auto-save preserves manual geometry and "
                      "metadata");
        if (valid) {
            valid = check(
                    launch(true) &&
                            waitFor(
                                    [&]() {
                                        return ai->isEnabled() &&
                                               window->findChild<QLabel*>(
                                                             "AnnotationStatus")
                                                       ->text()
                                                       .contains(
                                                               "Auto Run "
                                                               "completed");
                                    },
                                    600000),
                    "classifier batch completes and releases controls");
            for (const QString& name :
                 {QStringLiteral("bus"), QStringLiteral("bus2")}) {
                const auto batchDoc = readJson(work.filePath(name + ".json"));
                valid &= check(
                        batchDoc["flags"].toObject() == flags &&
                                batchDoc["shapes"].toArray().size() == 1 &&
                                batchDoc["shapes"]
                                                .toArray()[0]
                                                .toObject()["fixture_extra"] ==
                                        17,
                        "batch classification preserves each image's manual "
                        "geometry");
            }
        }
        if (valid) {
            closedInFlight = launch() && !ai->isEnabled();
            check(closedInFlight, "second classification starts before close");
        }
        dialog->reject();
    });
    action->trigger();
    auto* run = window->findChild<QPushButton*>("AnnotationRunModel");
    auto* status = window->findChild<QLabel*>("AnnotationStatus");
    if (!check(valid && closedInFlight && run && status &&
                       waitFor(
                               [&]() {
                                   return status->text().contains("changed");
                               },
                               600000),
               "closed classifier releases worker"))
        return 1;
    if (!check(readJson(sidecar)["flags"].toObject() == savedFlags,
               "closed classifier rejects in-flight result without rewriting "
               "flags"))
        return 1;
    const QString customPath = work.filePath("renamed-classifier.gguf");
    if (!check(QFile::copy(root + "yolo_models/" + model, customPath),
               "copy custom classifier outside the model cache"))
        return 1;
    const bool imported = importCustomModel(window, model, customPath);
    QString customStatus;
    if (!check(imported && runAndWait(window, &customStatus, nullptr) &&
                       readJson(sidecar)["flags"].toObject() == savedFlags &&
                       readJson(sidecar)["shapes"].toArray().size() == 1,
               "renamed user GGUF executes the original task and matches the "
               "catalog classifier")) {
        std::fprintf(stderr, "%s\n", customStatus.toUtf8().constData());
        return 1;
    }
    if (!capture.isEmpty()) {
        QFile output(capture);
        const auto bytes = QJsonDocument(readJson(sidecar)).toJson();
        if (!check(output.open(QIODevice::WriteOnly) &&
                           output.write(bytes) == bytes.size(),
                   "Retain classification flags for source numeric readback"))
            return 1;
    }
    std::fprintf(
            stdout,
            "Classifier real-model workflow: 1000 categories, one selected; "
            "two-image batch preserves geometry; close rejects stale result\n");
    return 0;
}
int runGrounding(QMainWindow* window,
                 const QTemporaryDir& work,
                 const QStringList& inputs) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary grounding data root")) return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString image = work.filePath("grounding.jpg");
    const QString sidecar = work.filePath("grounding.json");
    if (!check(QFile::copy(inputs[3], image), "Copy the real grounding input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    const QString detector = "groundingdino-swint-source-q8-f32.gguf";
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, "GroundingDINO (SwinT-QInt8)", detector),
               "GroundingDINO catalog preset and CPU backend are selectable"))
        return 1;
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* keywords =
            window->findChild<QLineEdit*>("AnnotationGroundingKeywords");
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* threshold = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(text && keywords && output && confidence && threshold &&
                       objects && confidence->value() == .3 &&
                       threshold->value() == .25,
               "GroundingDINO controls use upstream threshold defaults"))
        return 1;
    QString status;
    text->clear();
    if (!check(runAndWait(window, &status, nullptr) &&
                       !status.contains("Downloading") && objects->count() == 0,
               "Empty GroundingDINO text is rejected before model preparation"))
        return 1;
    const QString directory = localRoot.filePath("extract/grounding_models");
    QDir().mkpath(directory);
    QDir().mkpath(localRoot.filePath("extract/sam3_models"));
    if (!check(stageModel(inputs[0], directory + "/" + detector) &&
                       stageModel(inputs[1],
                                  directory + "/openvision-countgd-f32.gguf") &&
                       stageModel(inputs[2],
                                  localRoot.filePath(
                                          "extract/sam3_models/"
                                          "sam2.1_hiera_large_f16.gguf")),
               "Stage catalog weights in an isolated shared cache"))
        return 1;
    text->setText("person . bus . car");
    if (!check(runAndWait(window, &status, nullptr) && objects->count() == 5,
               "GroundingDINO Run saves the five upstream demo targets"))
        return 1;
    const QJsonArray detected = readJson(sidecar)["shapes"].toArray();
    for (const auto& value : detected)
        if (!check(value.toObject()["shape_type"] == "rectangle",
                   "GroundingDINO saves typed rectangles"))
            return 1;
    objects->clearSelection();
    if (!check(selectModel(window, "Open Vision",
                           "openvision-countgd-f32.gguf") &&
                       keywords->isVisible() && output->isVisible() &&
                       output->currentData() == "rectangle",
               "OpenVision exposes keyword controls and defaults to rectangle"))
        return 1;
    output->setCurrentIndex(output->findData("polygon"));
    keywords->setText("bus");
    if (!check(runAndWait(window, &status, nullptr) &&
                       objects->count() == detected.size() + 1,
               "OpenVision keyword filtering appends one SAM2 bus polygon"))
        return 1;
    if (!check(readJson(sidecar)["shapes"].toArray() == detected &&
                       finishPendingObject(window),
               "OpenVision saves its pending mask only after confirmation"))
        return 1;
    const auto segmented = readJson(sidecar)["shapes"].toArray();
    const auto polygon = segmented.last().toObject();
    if (!check(polygon["shape_type"] == "polygon" &&
                       polygon["label"] != "AUTOLABEL_OBJECT" &&
                       polygon["points"].toArray().size() >= 4,
               "OpenVision keeps upstream segmentation label and geometry"))
        return 1;
    for (int i = 0; i < detected.size(); ++i)
        if (!check(segmented[i] == detected[i],
                   "OpenVision preserves existing annotations"))
            return 1;
    objects->clearSelection();
    auto* fineness = window->findChild<QSlider*>("AnnotationMaskFineness");
    auto* crop = window->findChild<QPushButton*>("AnnotationGroundingCrop");
    if (!check(selectModel(window, "GroundingSAM2", detector) &&
                       output->isVisible() && !keywords->isVisible() &&
                       output->currentData() == "polygon" &&
                       confidence->value() == .3 && threshold->value() == .25 &&
                       fineness && fineness->isVisible() &&
                       fineness->value() == 10 && crop && crop->isVisible() &&
                       !crop->isChecked(),
               "GroundingSAM2 uses its catalog geometry and source defaults"))
        return 1;
    text->setText("bus");
    if (!check(runAndWait(window, &status, nullptr) &&
                       objects->count() == segmented.size() + 1,
               "GroundingSAM2 reuses the detector weights and appends a mask"))
        return 1;
    const auto grounded = readJson(sidecar)["shapes"].toArray();
    const auto bus = grounded.last().toObject();
    if (!check(bus["shape_type"] == "polygon" && bus["label"] == "bus" &&
                       bus["score"].toDouble() > .3 &&
                       bus["points"].toArray().size() >= 4,
               "GroundingSAM2 retains the detected label and score"))
        return 1;
    for (int i = 0; i < segmented.size(); ++i)
        if (!check(grounded[i] == segmented[i],
                   "GroundingSAM2 preserves existing annotations"))
            return 1;
    text->clear();
    output->setCurrentIndex(output->findData("rectangle"));
    auto* canvas = findCanvas(window);
    if (!check(canvas, "GroundingSAM2 prompt canvas")) return 1;
    bool boxTool = false;
    for (auto* action : window->findChildren<QAction*>())
        if (action->data() == "sam_box") {
            action->trigger();
            boxTool = action->isChecked();
            break;
        }
    if (!check(boxTool, "GroundingSAM2 box prompt tool")) return 1;
    const QPointF center = canvas->rect().center();
    const QPointF start = center - QPointF(40, 40);
    const QPointF end = center + QPointF(40, 40);
    const auto mouse = [&](QEvent::Type type, const QPointF& point,
                           Qt::MouseButton button, Qt::MouseButtons buttons) {
        QMouseEvent event(type, point, canvas->mapToGlobal(point.toPoint()),
                          button, buttons, Qt::NoModifier);
        QApplication::sendEvent(canvas, &event);
    };
    mouse(QEvent::MouseButtonPress, start, Qt::LeftButton, Qt::LeftButton);
    mouse(QEvent::MouseMove, end, Qt::NoButton, Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, end, Qt::LeftButton, Qt::NoButton);
    if (!check(runAndWait(window, &status, nullptr) &&
                       objects->count() == grounded.size() + 1,
               "An empty text with a drawn box prompts SAM2 directly"))
        return 1;
    if (!check(readJson(sidecar)["shapes"].toArray() == grounded &&
                       finishPendingObject(window),
               "SAM2 box preview is not saved before confirmation"))
        return 1;
    const auto promptedShapes = readJson(sidecar)["shapes"].toArray();
    const auto prompted = promptedShapes.last().toObject();
    if (!check(prompted["shape_type"] == "rectangle" &&
                       prompted["label"] != "AUTOLABEL_OBJECT" &&
                       !prompted["score"].isDouble(),
               "Confirming direct SAM2 preserves its unscored geometry"))
        return 1;
    output->setCurrentIndex(output->findData("rotation"));
    if (!check(output->currentData() == "rotation",
               "GroundingSAM2 exposes the upstream rotation output"))
        return 1;
    crop->setChecked(true);
    mouse(QEvent::MouseButtonPress, start, Qt::LeftButton, Qt::LeftButton);
    mouse(QEvent::MouseMove, end, Qt::NoButton, Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, end, Qt::LeftButton, Qt::NoButton);
    if (!check(waitForInference(window, &status, nullptr) &&
                       objects->count() == promptedShapes.size() + 1,
               "Cropping the drawn box appends a restored SAM2 mask"))
        return 1;
    if (!check(readJson(sidecar)["shapes"].toArray() == promptedShapes &&
                       finishPendingObject(window),
               "Cropped SAM2 preview requires confirmation before saving"))
        return 1;
    const auto cropped = readJson(sidecar)["shapes"].toArray();
    const auto restored = cropped.last().toObject();
    const auto corners = restored["points"].toArray();
    if (!check(restored["shape_type"] == "rotation" &&
                       restored["label"] != "AUTOLABEL_OBJECT" &&
                       !restored["score"].isDouble() && corners.size() == 4 &&
                       restored["direction"].isDouble() &&
                       restored["direction"].toDouble(-1) >= 0 &&
                       restored["direction"].toDouble(7) < 6.283185307179586,
               "Cropped prompting saves four rotation corners and direction"))
        return 1;
    for (const auto& corner : corners)
        for (const auto& coordinate : corner.toArray())
            if (!check(coordinate.toDouble() == coordinate.toInt(),
                       "Rotation corners retain source integer truncation"))
                return 1;
    for (int i = 0; i < promptedShapes.size(); ++i)
        if (!check(cropped[i] == promptedShapes[i],
                   "Cropped prompting preserves existing annotations"))
            return 1;
    std::fprintf(
            stdout,
            "Grounding real Run: five detections, OpenVision polygon, "
            "GroundingSAM2 text, box and cropped rotation, existing objects "
            "preserved\n");
    return 0;
}

int runSamAutomatic(QMainWindow* window,
                    const QTemporaryDir& work,
                    const QStringList& inputs) {
    if (!check(selectModel(window, "sam2.1_hiera_tiny",
                           "sam2.1_hiera_tiny_q8_0.gguf"),
               "Select the SAM2 automatic-mask model"))
        return 1;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    const QString image = work.filePath("automatic.jpg");
    if (!QFile::copy(inputs[1], image)) return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    auto* button =
            window->findChild<QPushButton*>("AnnotationSegmentEverything");
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(button && button->isVisible() && output && objects &&
                       output->currentData() == "polygon" &&
                       output->findData("contour") >= 0,
               "SAM2 exposes AMG and the official output modes"))
        return 1;
    int confirmations = 0;
    QTimer responder;
    QObject::connect(&responder, &QTimer::timeout, window, [&] {
        auto* dialog =
                qobject_cast<QMessageBox*>(QApplication::activeModalWidget());
        if (!dialog) return;
        ++confirmations;
        dialog->button(confirmations == 1 ? QMessageBox::No : QMessageBox::Yes)
                ->click();
    });
    responder.start(10);
    button->click();
    if (!check(confirmations == 1 && button->text() == "AMG" &&
                       objects->count() == 0,
               "Declining the first-run warning starts no inference"))
        return 1;
    button->click();
    if (!check(confirmations == 2 && button->text() == "Cancel AMG",
               "Accepting the warning starts cancellable grid inference"))
        return 1;
    button->click();
    if (!check(waitFor([&] { return button->text() == "AMG"; }, 120000) &&
                       objects->count() == 0,
               "Cancelling AMG publishes no partial objects"))
        return 1;
    output->setCurrentIndex(output->findData("contour"));
    button->click();
    if (!check(confirmations == 2 && button->text() == "Cancel AMG",
               "The warning is confirmed only once per session"))
        return 1;
    window->close();
    if (!check(!window->isVisible() &&
                       waitFor([&] { return button->text() == "AMG"; },
                               120000) &&
                       objects->count() == 0,
               "Closing the workspace cancels and discards pending AMG"))
        return 1;
    window->show();
    if (!check(button->isEnabled() && objects->count() == 0,
               "Reopening restores the automatic-mask action"))
        return 1;
    // AMG deliberately returns polygons for the rectangle/rotation selectors,
    // exactly like the source adapter; contour is its only linestrip mode.
    output->setCurrentIndex(output->findData("rectangle"));
    QString status;
    if (!check(runAndWait(window, &status, nullptr,
                          QStringLiteral("AnnotationSegmentEverything")) &&
                       objects->count() > 0 && button->text() == "AMG",
               "The default grid finishes and publishes automatic objects"))
        return 1;
    const QString sidecar = work.filePath("automatic.json");
    const QJsonArray saved = readJson(sidecar)["shapes"].toArray();
    if (!check(saved.size() == objects->count(),
               "Automatic masks are saved through the normal document owner"))
        return 1;
    for (int i = 0; i < saved.size(); ++i) {
        const QJsonObject shape = saved[i].toObject();
        if (!check(shape["shape_type"] == "polygon" &&
                           shape["label"].toString() ==
                                   QStringLiteral("object%1").arg(i + 1) &&
                           shape["points"].toArray().size() >= 3 &&
                           !shape.contains("source_roi"),
                   "AMG preserves source polygon types, names and geometry"))
            return 1;
    }
    window->close();
    window->show();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    if (!check(objects->count() == saved.size() &&
                       readJson(sidecar)["shapes"].toArray() == saved,
               "Reopening retains every saved automatic annotation"))
        return 1;
    std::fprintf(stderr, "SAM2 automatic-mask interaction PASS\n");
    return 0;
}

int runSamPCS(QMainWindow* window,
              const QTemporaryDir& work,
              const QJsonObject& fixture) {
    if (!check(importCustomModel(window, "sam3-f16.gguf",
                                 fixture["recipe"].toString()),
               "Import the source-pinned SAM3 PCS F32 recipe"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* preserve = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    auto* canvas = static_cast<AnnotationCanvas*>(findCanvas(window));
    if (!check(backend && backend->findData("cuda") >= 0 && text && output &&
                       confidence && preserve && canvas &&
                       fixture["cases"].toArray().size() >= 6,
               "SAM3 PCS controls and independent fixtures are available"))
        return 1;
    backend->setCurrentIndex(backend->findData("cuda"));
    for (const auto& value : fixture["cases"].toArray()) {
        const auto item = value.toObject();
        const QString image = work.filePath(item["name"].toString() + ".png");
        if (!check(QFile::copy(item["image"].toString(), image),
                   "Copy the frozen SAM3 PCS image"))
            return 1;
        QImage rgba(image);
        if (!rgba.convertToFormat(QImage::Format_RGBA8888).save(image))
            return 1;
        QFile sidecar(work.filePath(item["name"].toString() + ".json"));
        const QJsonObject manual{{"label", "manual"},
                                 {"shape_type", "point"},
                                 {"points", QJsonArray{QJsonArray{1, 1}}}};
        if (!sidecar.open(QIODevice::WriteOnly) ||
            sidecar.write(
                    QJsonDocument(QJsonObject{{"imagePath",
                                               QFileInfo(image).fileName()},
                                              {"shapes", QJsonArray{manual}}})
                            .toJson()) <= 0)
            return 1;
        sidecar.close();
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        QApplication::processEvents();
        canvas->repaint();
        preserve->setChecked(item["preserve"].toBool());
        text->setText(item["text"].toString());
        confidence->setValue(item["threshold"].toDouble());
        const int mode = output->findData(item["mode"].toString());
        if (!check(mode >= 0, "Select the official SAM3 output mode")) return 1;
        output->setCurrentIndex(mode);
        {
            // Assemble all marks before the single explicit Run request.
            const QSignalBlocker blocked(canvas);
            auto* clear = window->findChild<QPushButton*>(
                    "AnnotationRemote_button_clear");
            if (!check(clear, "Find the actual prompt-clear control")) return 1;
            clear->click();
            for (const auto& mark : item["prompts"].toArray()) {
                const auto prompt = mark.toObject();
                const auto data = prompt["data"].toArray();
                const bool rectangle = prompt["type"] == "rectangle";
                auto* tool = window->findChild<QPushButton*>(
                        rectangle ? "AnnotationRemote_button_add_rect"
                        : prompt["negative"].toBool()
                                ? "AnnotationRemote_button_remove_point"
                                : "AnnotationRemote_button_add_point");
                if (!check(tool && tool->isEnabled(),
                           "Select the actual SAM3 prompt control"))
                    return 1;
                tool->click();
                const auto screen = [&](double x, double y) {
                    return QPointF(canvas->width() / 2.,
                                   canvas->height() / 2.) +
                           QPointF(x - rgba.width() / 2.,
                                   y - rgba.height() / 2.) *
                                   canvas->zoomFactor();
                };
                const QPointF first =
                        screen(data[0].toDouble(), data[1].toDouble());
                const QPointF last = rectangle ? screen(data[2].toDouble(),
                                                        data[3].toDouble())
                                               : first;
                QMouseEvent press(QEvent::MouseButtonPress, first,
                                  canvas->mapToGlobal(first.toPoint()),
                                  Qt::LeftButton, Qt::LeftButton,
                                  Qt::NoModifier);
                QApplication::sendEvent(canvas, &press);
                if (rectangle) {
                    QMouseEvent move(QEvent::MouseMove, last,
                                     canvas->mapToGlobal(last.toPoint()),
                                     Qt::NoButton, Qt::LeftButton,
                                     Qt::NoModifier);
                    QApplication::sendEvent(canvas, &move);
                }
                QMouseEvent release(QEvent::MouseButtonRelease, last,
                                    canvas->mapToGlobal(last.toPoint()),
                                    Qt::LeftButton, Qt::NoButton,
                                    Qt::NoModifier);
                QApplication::sendEvent(canvas, &release);
            }
        }
        QString status;
        if (!check(runAndWait(window, &status, nullptr),
                   "SAM3 PCS finishes through the real plugin Run path"))
            return 1;
        const auto expected = item["shapes"].toArray();
        const auto& actual = canvas->shapes();
        const int offset = item["preserve"].toBool() ? 1 : 0;
        if (!check(actual.size() == expected.size() + offset &&
                           (!offset || actual.first().label == "manual"),
                   "SAM3 PCS preserves the official replacement policy"))
            return 1;
        for (int i = 0; i < expected.size(); ++i) {
            const auto& shape = actual[i + offset];
            QJsonObject got = shape.extra;
            got.insert("label", shape.label);
            got.insert("shape_type", shape.type);
            QJsonArray points;
            for (const auto& point : shape.points)
                points.append(QJsonArray{point.x(), point.y()});
            got.insert("points", points);
            const auto want = expected[i].toObject();
            if (!check(got["label"] == want["label"] &&
                               got["shape_type"] == want["shape_type"] &&
                               got["points"] == want["points"] &&
                               std::abs(got["score"].toDouble() -
                                        want["score"].toDouble()) <= 1e-4,
                       "Frozen SAM3 labels, contours and scores match")) {
                std::fprintf(stderr, "Case: %s\nActual: %s\nReference: %s\n",
                             item["name"].toString().toUtf8().constData(),
                             QJsonDocument(got).toJson().constData(),
                             QJsonDocument(want).toJson().constData());
                return 1;
            }
        }
    }
    std::fprintf(stderr, "SAM3 PCS source-pinned plugin workflow PASS\n");
    return 0;
}

int runSamSource(QMainWindow* window,
                 const QTemporaryDir& work,
                 const QJsonObject& fixture,
                 const QString& family) {
    const bool clip = fixture.contains("clip_recipe");
    if (!check(clip ? importCustomModel(window, family + "-f32.gguf",
                                        fixture["clip_recipe"].toString())
                    : selectModel(window, family, family + "-f32.gguf"),
               "Select the source-pinned Source SAM F32 catalog entry"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    if (!check(backend && backend->findData("cuda") >= 0,
               "Source SAM plugin acceptance requires CUDA"))
        return 1;
    backend->setCurrentIndex(backend->findData("cuda"));
    if (clip) {
        const auto recipes =
                QSettings().value("qAnyLabeling/customModels").toList();
        bool persisted = false;
        for (const auto& recipe : recipes) {
            const auto fields = recipe.toMap();
            persisted |= !fields["clipImagePath"].toString().isEmpty() &&
                         !fields["clipTextPath"].toString().isEmpty() &&
                         QJsonArray::fromStringList(
                                 fields["classes"].toStringList()) ==
                                 fixture["classes"].toArray();
        }
        if (!check(persisted,
                   "Persist both CLIP towers and ordered recipe classes"))
            return 1;
    }
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    auto* canvas = static_cast<AnnotationCanvas*>(findCanvas(window));
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(canvas && objects &&
                       fixture["cases"].toArray().size() == (clip ? 6 : 2),
               "Source SAM canvas and independent point/box fixtures"))
        return 1;
    for (const auto& value : fixture["cases"].toArray()) {
        const QJsonObject item = value.toObject();
        const QString name = item["name"].toString();
        const QString image = work.filePath(name + ".png");
        if (!check(QFile::copy(item["image"].toString(), image),
                   "Copy the independent reference image"))
            return 1;
        if (clip) {
            QImage rgba(image);
            if (!rgba.convertToFormat(QImage::Format_RGBA8888).save(image))
                return 1;
            QFile sidecar(work.filePath(name + ".json"));
            if (!sidecar.open(QIODevice::WriteOnly)) return 1;
            const QJsonObject manual{
                    {"label", "manual"},
                    {"shape_type", "polygon"},
                    {"points",
                     QJsonArray{QJsonArray{330, 10}, QJsonArray{350, 10},
                                QJsonArray{350, 30}, QJsonArray{330, 30}}},
                    {"flags", QJsonObject{}}};
            const QByteArray bytes =
                    QJsonDocument(QJsonObject{{"version", "4.1.3"},
                                              {"imagePath",
                                               QFileInfo(image).fileName()},
                                              {"imageData", QJsonValue::Null},
                                              {"flags", QJsonObject{}},
                                              {"shapes", QJsonArray{manual}}})
                            .toJson();
            if (sidecar.write(bytes) != bytes.size()) return 1;
        }
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        QApplication::processEvents();
        canvas->repaint();
        if (clip) {
            auto* output =
                    window->findChild<QComboBox*>("AnnotationGroundingOutput");
            const int index =
                    output ? output->findData(item["mode"].toString()) : -1;
            if (!check(index >= 0, "Select the frozen EdgeSAM output mode"))
                return 1;
            output->setCurrentIndex(index);
        }
        bool selected = false;
        for (auto* action : window->findChildren<QAction*>())
            if (action->data() ==
                (clip || name == "point" ? "sam_point" : "sam_box")) {
                action->trigger();
                selected = action->isChecked();
                break;
            }
        if (!check(selected, "Activate the embedded SAM prompt tool")) return 1;
        const QImage source(image);
        const auto widgetPoint = [&](const QJsonValue& coordinate) {
            const auto xy = coordinate.toArray();
            return QPointF(canvas->width() / 2.0, canvas->height() / 2.0) +
                   QPointF(xy[0].toDouble() - source.width() / 2.0,
                           xy[1].toDouble() - source.height() / 2.0) *
                           canvas->zoomFactor();
        };
        const auto prompts =
                clip ? item["prompts"].toArray()
                     : QJsonArray{QJsonObject{{"points", item["prompt"]}}};
        for (const auto& prompt : prompts) {
            const auto event = prompt.toObject();
            if (clip) {
                const QString shortcut = event["negative"].toBool()
                                                 ? "auto_labeling_remove_point"
                                                 : "auto_labeling_add_point";
                bool activated = false;
                for (auto* action : window->findChildren<QAction*>())
                    if (action->property("qAnyShortcutId").toString() ==
                        shortcut) {
                        action->trigger();
                        activated = true;
                        break;
                    }
                if (!check(activated,
                           "Activate the existing SAM prompt action"))
                    return 1;
            }
            const auto points = event["points"].toArray();
            const QPointF first = widgetPoint(points.first());
            const QPointF last = widgetPoint(points.last());
            QMouseEvent press(QEvent::MouseButtonPress, first,
                              canvas->mapToGlobal(first.toPoint()),
                              Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
            QApplication::sendEvent(canvas, &press);
            if (!clip && name == "box") {
                QMouseEvent move(QEvent::MouseMove, last,
                                 canvas->mapToGlobal(last.toPoint()),
                                 Qt::NoButton, Qt::LeftButton, Qt::NoModifier);
                QApplication::sendEvent(canvas, &move);
            }
            QMouseEvent release(QEvent::MouseButtonRelease, last,
                                canvas->mapToGlobal(last.toPoint()),
                                Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
            QApplication::sendEvent(canvas, &release);
            if (clip) {
                const auto& marks = canvas->promptMarks();
                const auto xy = points.first().toArray();
                if (!check(!marks.isEmpty() &&
                                   marks.last().label ==
                                           (event["negative"].toBool()
                                                    ? "AUTOLABEL_REMOVE"
                                                    : "AUTOLABEL_ADD") &&
                                   marks.last().points.size() == 1 &&
                                   std::abs(marks.last().points[0].x() -
                                            xy[0].toDouble()) < 1e-4 &&
                                   std::abs(marks.last().points[0].y() -
                                            xy[1].toDouble()) < 1e-4,
                           "Canvas preserves the exact reference prompt")) {
                    for (const auto& mark : marks)
                        std::fprintf(stderr, "Prompt: %s (%g, %g)\n",
                                     mark.label.toUtf8().constData(),
                                     mark.points[0].x(), mark.points[0].y());
                    return 1;
                }
            }
            QString status;
            if (!check(waitForInference(window, &status, nullptr) &&
                               objects->count() > 0,
                       "Real Source SAM prompts produce pending objects"))
                return 1;
        }
        if (clip) {
            QJsonArray pending;
            bool manual = false;
            for (const auto& shape : canvas->shapes()) {
                if (shape.label == "manual") manual = true;
                if (shape.label == "AUTOLABEL_OBJECT") {
                    QJsonObject object = shape.extra;
                    QJsonArray points;
                    for (const auto& point : shape.points)
                        points.append(QJsonArray{point.x(), point.y()});
                    object["shape_type"] = shape.type;
                    object["points"] = points;
                    pending.append(object);
                }
            }
            const auto expected = item["shapes"].toArray();
            if (!check(manual && pending.size() == expected.size(),
                       "replace=false retains manual annotations"))
                return 1;
            for (int i = 0; i < expected.size(); ++i) {
                const auto actual = pending[i].toObject();
                const auto reference = expected[i].toObject();
                const bool cacheMatches =
                        reference["cache_label"].isString()
                                ? actual["cache_label"] ==
                                          reference["cache_label"]
                                : actual["cache_label"].isNull() ||
                                          actual["cache_label"].isUndefined();
                if (!check(actual["shape_type"] == reference["shape_type"] &&
                                   actual["points"] == reference["points"] &&
                                   cacheMatches,
                           "Frozen EdgeSAM geometry and CLIP cache_label "
                           "match")) {
                    std::fprintf(stderr, "Actual: %s\nReference: %s\n",
                                 QJsonDocument(actual).toJson().constData(),
                                 QJsonDocument(reference).toJson().constData());
                    return 1;
                }
            }
            for (auto* action : window->findChildren<QAction*>())
                if (action->property("qAnyShortcutId").toString() ==
                    "toggle_auto_use_last_label")
                    action->setChecked(false);
            QTimer::singleShot(0, window, [] {
                auto* dialog = qobject_cast<QDialog*>(
                        QApplication::activeModalWidget());
                if (!dialog || dialog->objectName() != "LabelDialog") return;
                if (auto* label = dialog->findChild<QLineEdit*>()) {
                    label->setText("object");
                    dialog->accept();
                }
            });
            bool finished = false;
            for (auto* action : window->findChildren<QAction*>())
                if (action->property("qAnyShortcutId").toString() ==
                    "auto_labeling_finish_object") {
                    action->trigger();
                    finished = true;
                }
            const auto saved =
                    readJson(work.filePath(name + ".json"))["shapes"].toArray();
            if (!check(finished && saved.size() == expected.size() + 1,
                       "Confirmed CLIP annotations reach the sidecar"))
                return 1;
            for (const auto& shape : saved) {
                const auto object = shape.toObject();
                if (object["label"] == "manual") continue;
                const QString label =
                        item["mode"] == "polygon"
                                ? "object"
                                : expected.first()
                                          .toObject()["cache_label"]
                                          .toString();
                if (!check(object["label"] == label,
                           "Finish object uses the cached Chinese-CLIP label"))
                    return 1;
            }
            continue;
        }
        if (name == "point")
            QTimer::singleShot(0, window, [] {
                auto* dialog = qobject_cast<QDialog*>(
                        QApplication::activeModalWidget());
                if (!dialog || dialog->objectName() != "LabelDialog") return;
                if (auto* label = dialog->findChild<QLineEdit*>()) {
                    label->setText(QStringLiteral("object"));
                    dialog->accept();
                }
            });
        if (!check(finishPendingObject(window),
                   "Real Source SAM prompts produce confirmed polygons"))
            return 1;
        const auto shapes =
                readJson(work.filePath(name + ".json"))["shapes"].toArray();
        if (!check(!shapes.isEmpty(), "Source SAM polygons reach the sidecar"))
            return 1;
        const auto rasterize = [&](const QJsonArray& polygons) {
            QImage mask(source.size(), QImage::Format_RGB32);
            mask.fill(Qt::black);
            QPainter painter(&mask);
            painter.setPen(Qt::NoPen);
            painter.setBrush(Qt::white);
            for (const auto& polygon : polygons) {
                QPolygonF vertices;
                for (const auto& point : polygon.toArray()) {
                    const auto xy = point.toArray();
                    vertices << QPointF(xy[0].toDouble(), xy[1].toDouble());
                }
                painter.drawPolygon(vertices);
            }
            return mask;
        };
        QJsonArray actual;
        for (const auto& shape : shapes) {
            if (!check(shape.toObject()["shape_type"] == "polygon",
                       "The embedded SAM output stays polygonal"))
                return 1;
            actual.append(shape.toObject()["points"]);
        }
        const QImage native = rasterize(actual);
        const QImage reference = rasterize(item["polygons"].toArray());
        int intersection = 0, united = 0;
        for (int y = 0; y < native.height(); ++y)
            for (int x = 0; x < native.width(); ++x) {
                const bool a = qRed(native.pixel(x, y)) != 0;
                const bool b = qRed(reference.pixel(x, y)) != 0;
                intersection += a && b;
                united += a || b;
            }
        const double iou = united ? double(intersection) / united : 0;
        std::fprintf(stderr, "Source SAM plugin %s polygon IoU=%.9f\n",
                     name.toUtf8().constData(), iou);
        if (!check(iou >= .99,
                   "Loaded plugin geometry matches independent ONNX contours"))
            return 1;
    }
    return 0;
}

int runSamNegative(QMainWindow* window,
                   const QTemporaryDir& work,
                   const QStringList& inputs,
                   const QString& family,
                   bool customModel) {
    const bool original = family.startsWith(QStringLiteral("sam-"));
    const QString filename = family + (original ? QStringLiteral("-f32.gguf")
                                                : QStringLiteral("_q8_0.gguf"));
    if (!check(selectModel(window, family.toUtf8().constData(), filename),
               "Select the existing SAM catalog entry"))
        return 1;
    if (customModel &&
        !check(importCustomModel(window, filename, inputs[0]),
               "Import the explicit SAM2 candidate through the model dialog"))
        return 1;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    auto* canvas = findCanvas(window);
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(canvas && objects, "SAM prompt canvas and object list"))
        return 1;
    int requests = 0;
    QAction requestObserver(window);
    QObject::connect(&requestObserver, &QAction::triggered,
                     [&] { ++requests; });
    if (!check(QObject::connect(window,
                                SIGNAL(inferenceRequested(
                                        QString, QString, QString, QString,
                                        QString, QImage, quint64, double,
                                        quint64, AnnotationPrompt)),
                                &requestObserver, SLOT(trigger())),
               "Observe real inference submissions"))
        return 1;
    const QJsonObject manual{
            {"label", "manual"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{10, 10}, QJsonArray{100, 100}}},
            {"flags", QJsonObject{}}};
    QJsonArray originalMasks;
    QVector<QPointF> originalPrompts;
    for (int selected = 0; selected < 2; ++selected) {
        const QString name = QStringLiteral("negative-%1").arg(selected);
        const QString image = work.filePath(name + ".jpg");
        const QString sidecar = work.filePath(name + ".json");
        if (!check(QFile::copy(inputs[1], image), "Copy the SAM input"))
            return 1;
        QFile file(sidecar);
        if (!file.open(QIODevice::WriteOnly)) return 1;
        const QByteArray bytes =
                QJsonDocument(
                        QJsonObject{{"version", "4.1.3"},
                                    {"imagePath", QFileInfo(image).fileName()},
                                    {"imageData", QJsonValue::Null},
                                    {"flags", QJsonObject{}},
                                    {"shapes", QJsonArray{manual}}})
                        .toJson();
        if (file.write(bytes) != bytes.size()) return 1;
        file.close();
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        QApplication::processEvents();
        canvas->repaint();
        objects->clearSelection();
        QString status;
        if (!selected &&
            !check(runAndWait(window, &status, nullptr) &&
                           status.contains("Add a SAM point or box") &&
                           objects->count() == 1,
                   "An empty SAM prompt is still refused"))
            return 1;
        bool pointTool = false;
        for (auto* action : window->findChildren<QAction*>())
            if (action->data() == "sam_point") {
                action->trigger();
                pointTool = action->isChecked();
                break;
            }
        if (!check(pointTool, "Activate SAM points")) return 1;
        if (selected) objects->setCurrentRow(0);
        const int beforeRequests = requests;
        for (int mark = 0; mark < 3; ++mark) {
            const auto* annotationCanvas =
                    static_cast<AnnotationCanvas*>(canvas);
            const QPointF point =
                    QPointF(canvas->width() / 2.0, canvas->height() / 2.0) +
                    QPointF(mark * 10, mark * 5) *
                            annotationCanvas->zoomFactor();
            QMouseEvent press(QEvent::MouseButtonPress, point,
                              canvas->mapToGlobal(point.toPoint()),
                              Qt::RightButton, Qt::RightButton, Qt::NoModifier);
            QApplication::sendEvent(canvas, &press);
            QMouseEvent release(QEvent::MouseButtonRelease, point,
                                canvas->mapToGlobal(point.toPoint()),
                                Qt::RightButton, Qt::NoButton, Qt::NoModifier);
            QApplication::sendEvent(canvas, &release);
            const auto& actualMark = annotationCanvas->promptMarks().last();
            if (!check(actualMark.label == "AUTOLABEL_REMOVE" &&
                               annotationCanvas->promptMarks().size() ==
                                       mark + 1,
                       "Every right click creates one negative prompt"))
                return 1;
            if (!selected)
                originalPrompts.append(actualMark.points[0]);
            else if (!check(std::abs(actualMark.points[0].x() -
                                     originalPrompts[mark].x()) < 1e-9 &&
                                    std::abs(actualMark.points[0].y() -
                                             originalPrompts[mark].y()) < 1e-9,
                            "Both selection states use identical image "
                            "prompts"))
                return 1;
            if (!mark && requests == beforeRequests &&
                !check(waitFor([&] { return requests == beforeRequests + 1; },
                               120000),
                       "Shared preparation starts the first prompt request"))
                return 1;
        }
        if (!check(requests == beforeRequests + 1,
                   "The first mark starts inference without Run; later marks "
                   "do not queue worker jobs"))
            return 1;
        if (!check(objects->selectedItems().size() == selected,
                   "SAM prompting preserves the requested box selection"))
            return 1;
        if (!check(waitForInference(window, &status, nullptr) &&
                           objects->count() > 1 &&
                           requests == beforeRequests + 2,
                   "One latest preview follows the stale running request"))
            return 1;
        if (!check(readJson(sidecar)["shapes"].toArray().size() == 1 &&
                           finishPendingObject(window),
                   "Negative-point previews require confirmation to save"))
            return 1;
        const QJsonArray saved = readJson(sidecar)["shapes"].toArray();
        if (!check(saved.size() == objects->count() &&
                           saved.first().toObject()["label"] == "manual",
                   "SAM prompting preserves the manual rectangle"))
            return 1;
        QJsonArray masks;
        for (int i = 1; i < saved.size(); ++i) {
            const QJsonObject shape = saved.at(i).toObject();
            if (!check(shape["shape_type"] == "polygon" &&
                               shape["points"].toArray().size() >= 3 &&
                               !shape.contains("source_roi"),
                       "Negative points are not replaced by selected boxes"))
                return 1;
            masks.append(QJsonObject{{"points", shape["points"]},
                                     {"score", shape["score"]}});
        }
        if (!selected)
            originalMasks = masks;
        else if (!check(masks == originalMasks,
                        "Box selection cannot change a negative-point mask"))
            return 1;
    }
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* crop = window->findChild<QPushButton*>("AnnotationGroundingCrop");
    if (!check(output && crop && crop->isVisible() == !original &&
                       !crop->isChecked(),
               "Only SAM2 exposes the official crop toggle"))
        return 1;
    crop->setChecked(!original);
    QStringList modes{QStringLiteral("rectangle"), QStringLiteral("rotation")};
    if (!original) modes.append(QStringLiteral("contour"));
    for (const QString& mode : modes) {
        output->setCurrentIndex(output->findData(mode));
        objects->clearSelection();
        const QPointF point = canvas->rect().center();
        QMouseEvent press(QEvent::MouseButtonPress, point,
                          canvas->mapToGlobal(point.toPoint()), Qt::RightButton,
                          Qt::RightButton, Qt::NoModifier);
        QApplication::sendEvent(canvas, &press);
        QMouseEvent release(QEvent::MouseButtonRelease, point,
                            canvas->mapToGlobal(point.toPoint()),
                            Qt::RightButton, Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(canvas, &release);
        const int before = objects->count();
        QString status;
        if (!check(waitForInference(window, &status, nullptr) &&
                           objects->count() > before,
                   "SAM2 output mode runs through the shared worker"))
            return 1;
        if (!check(readJson(work.filePath("negative-1.json"))["shapes"]
                                           .toArray()
                                           .size() == before &&
                           finishPendingObject(window),
                   "SAM2 output modes preserve the committed sidecar until "
                   "confirmation"))
            return 1;
        const QJsonArray shapes =
                readJson(work.filePath("negative-1.json"))["shapes"].toArray();
        const QJsonObject shape = shapes.at(before).toObject();
        const QString expected = mode == "contour" ? "linestrip" : mode;
        if (!check(shape["shape_type"] == expected &&
                           shape["points"].toArray().size() >=
                                   (mode == "contour" ? 2 : 4),
                   "SAM2 preserves rectangle, rotation and contour types"))
            return 1;
        if (mode == "rotation") {
            const QJsonArray points = shape["points"].toArray();
            const auto first = points[0].toArray();
            const auto second = points[1].toArray();
            double direction =
                    std::atan2(second[1].toDouble() - first[1].toDouble(),
                               second[0].toDouble() - first[0].toDouble());
            if (direction < 0) direction += 2 * std::acos(-1.0);
            if (!check(std::abs(shape["direction"].toDouble() - direction) <
                               1e-6,
                       "Rotation direction follows its saved ordered edge"))
                return 1;
        }
    }
    output->setCurrentIndex(output->findData("rectangle"));
    for (auto* action : window->findChildren<QAction*>())
        if (action->data() == "sam_box") action->trigger();
    const QPointF center = canvas->rect().center();
    const auto mouse = [&](QEvent::Type type, const QPointF& point,
                           Qt::MouseButton button, Qt::MouseButtons buttons) {
        QMouseEvent event(type, point, canvas->mapToGlobal(point.toPoint()),
                          button, buttons, Qt::NoModifier);
        QApplication::sendEvent(canvas, &event);
    };
    mouse(QEvent::MouseButtonPress, center - QPointF(40, 40), Qt::LeftButton,
          Qt::LeftButton);
    mouse(QEvent::MouseMove, center + QPointF(40, 40), Qt::NoButton,
          Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, center + QPointF(40, 40), Qt::LeftButton,
          Qt::NoButton);
    const int before = objects->count();
    QString status;
    if (!check(waitForInference(window, &status, nullptr) &&
                       objects->count() == before + 1,
               "Plain SAM2 crops a drawn box and restores one rectangle"))
        return 1;
    if (!check(finishPendingObject(window), "Confirm cropped SAM2 result"))
        return 1;
    const QString sidecar = work.filePath("negative-1.json");
    const auto cropped = readJson(sidecar)["shapes"].toArray();
    const auto rectangle = cropped.last().toObject();
    const auto points = rectangle["points"].toArray();
    if (!check(rectangle["shape_type"] == "rectangle" && points.size() == 4 &&
                       points[0].toArray()[0].toDouble() > 0 &&
                       points[0].toArray()[1].toDouble() > 0,
               "Cropped geometry remains in the original image coordinates"))
        return 1;
    window->close();
    window->show();
    QMetaObject::invokeMethod(window, "openImage",
                              Q_ARG(QString, work.filePath("negative-1.jpg")));
    if (!check(readJson(sidecar)["shapes"].toArray() == cropped &&
                       objects->count() == cropped.size(),
               "Reopening retains cropped SAM2 annotations"))
        return 1;
    QAction* clearMarks = nullptr;
    for (auto* action : window->findChildren<QAction*>()) {
        if (action->data() == "sam_point") action->trigger();
        if (action->property("qAnyShortcutId").toString() ==
            "auto_labeling_clear")
            clearMarks = action;
    }
    if (!check(clearMarks, "Find the source clear-marks action")) return 1;
    for (const bool hide : {false, true}) {
        const int beforeRequests = requests;
        for (int mark = 0; mark < 3; ++mark) {
            const QPointF point = center + QPointF(mark * 10, mark * 5);
            mouse(QEvent::MouseButtonPress, point, Qt::RightButton,
                  Qt::RightButton);
            mouse(QEvent::MouseButtonRelease, point, Qt::RightButton,
                  Qt::NoButton);
        }
        if (!check(requests == beforeRequests + 1,
                   "Start one request before invalidating queued marks"))
            return 1;
        if (hide)
            window->hide();
        else
            clearMarks->trigger();
        if (!check(waitForInference(window, &status, nullptr) &&
                           requests == beforeRequests + 1 &&
                           objects->count() == cropped.size() &&
                           readJson(sidecar)["shapes"].toArray() == cropped,
                   "Clear or hide discards both the running preview and "
                   "latest pending intent"))
            return 1;
        if (hide) {
            window->show();
            QMetaObject::invokeMethod(
                    window, "openImage",
                    Q_ARG(QString, work.filePath("negative-1.jpg")));
        }
    }
    if (family.startsWith(QStringLiteral("sam2"))) {
        crop->setChecked(false);
        output->setCurrentIndex(output->findData("polygon"));
        clearMarks->trigger();
        auto* amd = window->findChild<QPushButton*>("AnnotationAutoDecode");
        if (!check(amd && amd->isVisible() && !amd->isChecked(),
                   "Real SAM2 exposes idle AMD"))
            return 1;
        const int committed = objects->count();
        const int initialRequests = requests;
        amd->click();
        mouse(QEvent::MouseButtonPress, center, Qt::LeftButton, Qt::LeftButton);
        mouse(QEvent::MouseButtonRelease, center, Qt::LeftButton, Qt::NoButton);
        if (!check(waitForInference(window, &status, nullptr) &&
                           status.contains("annotations on") &&
                           requests == initialRequests + 1 &&
                           objects->count() > committed,
                   "Initial AMD point produces a real SAM2 preview"))
            return 1;
        const int beforeMove = requests;
        for (int i = 1; i <= 8; ++i)
            mouse(QEvent::MouseMove, center + QPointF(i * 4, 8), Qt::NoButton,
                  Qt::NoButton);
        if (!check(requests == beforeMove &&
                           waitFor([&] { return requests == beforeMove + 1; },
                                   10000) &&
                           waitForInference(window, &status, nullptr),
                   "Pointer moves coalesce into one throttled decode"))
            return 1;
        const auto* annotationCanvas = static_cast<AnnotationCanvas*>(canvas);
        bool geometry = false;
        for (const auto& shape : annotationCanvas->shapes())
            geometry |= shape.label != "manual" && shape.type == "polygon" &&
                        shape.points.size() >= 3;
        if (!check(geometry && objects->count() > committed &&
                           status.contains("annotations on") &&
                           requests == beforeMove + 1 &&
                           window->property("samEncodeMilliseconds")
                                   .isValid() &&
                           window->property("samEncodeMilliseconds")
                                           .toDouble() == 0,
                   "AMD produces nonempty geometry using the cached embedding"))
            return 1;
        amd->click();
        const int stopped = requests;
        mouse(QEvent::MouseMove, center + QPointF(60, 20), Qt::NoButton,
              Qt::NoButton);
        waitFor([] { return false; }, 250);
        if (!check(!amd->isChecked() && requests == stopped,
                   "AMD toggle-off stops further decoding"))
            return 1;
        amd->click();
        QKeyEvent escape(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
        QApplication::sendEvent(canvas, &escape);
        mouse(QEvent::MouseMove, center + QPointF(80, 20), Qt::NoButton,
              Qt::NoButton);
        waitFor([] { return false; }, 250);
        if (!check(!amd->isChecked() && requests == stopped &&
                           annotationCanvas->promptMarks().isEmpty(),
                   "Escape resets real-model AMD and pending marks"))
            return 1;
        std::fprintf(stderr,
                     "SAM2 real-model AMD cache/coalescing/reset PASS\n");
    }
    std::fprintf(stderr, "SAM negative-point Run path PASS\n");
    return 0;
}

int runGroundingHQ(QMainWindow* window,
                   const QTemporaryDir& work,
                   const QStringList& inputs,
                   const QString& capture = {}) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary GroundingSAM data root"))
        return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString image = work.filePath("grounding-hq.jpg");
    const QString sidecar = work.filePath("grounding-hq.json");
    if (!check(QFile::copy(inputs[2], image), "Copy GroundingSAM input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    const QString detector = "groundingdino-fused-f32.gguf";
    if (!check(selectModel(window, "GroundingSAM", detector),
               "Original GroundingSAM recipe is selectable"))
        return 1;
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    auto* crop = window->findChild<QPushButton*>("AnnotationGroundingCrop");
    if (!check(text && output && objects && crop && crop->isVisible() &&
                       output->currentData() == "polygon",
               "GroundingSAM uses source polygon and cropping controls"))
        return 1;
    const QString directory = localRoot.filePath("extract/grounding_models");
    const QString sam = localRoot.filePath(
            "extract/sam3_models/sam-hq-vit-l-source-q8-f32.gguf");
    QDir().mkpath(directory);
    QDir().mkpath(QFileInfo(sam).absolutePath());
    if (!check(stageModel(inputs[0], directory + "/" + detector) &&
                       stageModel(inputs[1], sam),
               "Stage original catalog detector and SAM-HQ weights"))
        return 1;
    text->setText("bus");
    QString status;
    if (!check(runAndWait(window, &status, nullptr) && objects->count() == 1,
               "Original GroundingSAM Run appends its bus mask"))
        return 1;
    const auto detected = readJson(sidecar)["shapes"].toArray();
    const auto mask = detected.last().toObject();
    if (!check(mask["shape_type"] == "polygon" && mask["label"] == "bus" &&
                       !mask["score"].isDouble() &&
                       mask["points"].toArray().size() >= 4,
               "Original GroundingSAM retains source geometry without score"))
        return 1;
    text->clear();
    output->setCurrentIndex(output->findData("rotation"));
    crop->setChecked(true);
    auto* canvas = findCanvas(window);
    if (!check(canvas, "SAM-HQ prompt canvas")) return 1;
    bool boxTool = false;
    for (auto* action : window->findChildren<QAction*>())
        if (action->data() == "sam_box") {
            action->trigger();
            boxTool = action->isChecked();
            break;
        }
    if (!check(boxTool, "SAM-HQ box prompt tool")) return 1;
    const QPointF center = canvas->rect().center();
    const auto mouse = [&](QEvent::Type type, const QPointF& point,
                           Qt::MouseButton button, Qt::MouseButtons buttons) {
        QMouseEvent event(type, point, canvas->mapToGlobal(point.toPoint()),
                          button, buttons, Qt::NoModifier);
        QApplication::sendEvent(canvas, &event);
    };
    mouse(QEvent::MouseButtonPress, center - QPointF(40, 40), Qt::LeftButton,
          Qt::LeftButton);
    mouse(QEvent::MouseMove, center + QPointF(40, 40), Qt::NoButton,
          Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, center + QPointF(40, 40), Qt::LeftButton,
          Qt::NoButton);
    if (!check(waitForInference(window, &status, nullptr) &&
                       objects->count() == 2,
               "Cropped box prompting runs SAM-HQ directly"))
        return 1;
    if (!check(readJson(sidecar)["shapes"].toArray() == detected &&
                       finishPendingObject(window),
               "SAM-HQ crop preview requires confirmation before saving"))
        return 1;
    const auto prompted = readJson(sidecar)["shapes"].toArray();
    if (!check(prompted[0] == detected[0] &&
                       prompted.last().toObject()["shape_type"] == "rotation" &&
                       prompted.last().toObject()["points"].toArray().size() ==
                               4,
               "SAM-HQ crop restoration preserves existing annotations"))
        return 1;
    if (!check(selectModel(window, "sam-hq-vit-l-source-q8",
                           "sam-hq-vit-l-source-q8-f32.gguf"),
               "Select the standalone original SAM-HQ model"))
        return 1;
    if (!check(output->isVisible() && output->currentData() == "polygon" &&
                       !crop->isVisible(),
               "SAM-HQ exposes its source output modes without cropping"))
        return 1;
    if (!capture.isEmpty() && !QDir().mkpath(capture)) return 1;
    for (const QString& mode :
         {QStringLiteral("polygon"), QStringLiteral("rectangle"),
          QStringLiteral("rotation")}) {
        output->setCurrentIndex(output->findData(mode));
        objects->clearSelection();
        for (auto* action : window->findChildren<QAction*>())
            if (action->data() == "sam_box") action->trigger();
        mouse(QEvent::MouseButtonPress, center - QPointF(40, 40),
              Qt::LeftButton, Qt::LeftButton);
        mouse(QEvent::MouseMove, center + QPointF(40, 40), Qt::NoButton,
              Qt::LeftButton);
        mouse(QEvent::MouseButtonRelease, center + QPointF(40, 40),
              Qt::LeftButton, Qt::NoButton);
        const int before = objects->count();
        if (!check(waitForInference(window, &status, nullptr) &&
                           objects->count() > before,
                   "Standalone SAM-HQ runs the selected output mode"))
            return 1;
        const int previewCount = objects->count();
        if (!check(readJson(sidecar)["shapes"].toArray().size() == before &&
                           runAndWait(window, &status, nullptr) &&
                           objects->count() == previewCount,
                   "Refining SAM-HQ replaces only pending shapes and retains "
                   "prompts"))
            return 1;
        if (!check(finishPendingObject(window), "Confirm SAM-HQ preview"))
            return 1;
        const auto saved = readJson(sidecar);
        const auto committed = saved["shapes"].toArray();
        if (!check(committed.size() == previewCount &&
                           window->findChild<QPushButton*>("AnnotationRunModel")
                                   ->isEnabled(),
                   "Finish commits SAM-HQ without running inference"))
            return 1;
        for (int index = before; index < committed.size(); ++index)
            if (!check(committed[index].toObject()["label"] == "bus" &&
                               committed[index].toObject()["shape_type"] ==
                                       mode &&
                               !committed[index]
                                        .toObject()["score"]
                                        .isDouble() &&
                               committed[index].toObject()["points"]
                                               .toArray()
                                               .size() >= 3,
                       "Confirmed SAM-HQ retains its source geometry and "
                       "chosen label"))
                return 1;
        if (!capture.isEmpty()) {
            QFile file(QDir(capture).filePath(mode + ".json"));
            QJsonObject receipt = saved;
            receipt["first_generated_shape"] = before;
            if (!file.open(QIODevice::WriteOnly) ||
                file.write(QJsonDocument(receipt).toJson()) < 0)
                return 1;
        }
    }
    return 0;
}

int runScrfd(QMainWindow* window,
             const QTemporaryDir& work,
             const QStringList& inputs) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary SCRFD data root")) return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString filename = "scrfd_10g_bnkps-f32.gguf";
    const QString weights = catalogWeight(filename.toUtf8().constData(),
                                          aicore_facedetect_model_cache_dir,
                                          aicore_facedetect_free_buffer);
    QDir().mkpath(QFileInfo(weights).absolutePath());
    const QString image = work.filePath("scrfd.jpg");
    const QString sidecar = work.filePath("scrfd.json");
    if (!check(stageModel(inputs[0], weights) && QFile::copy(inputs[1], image),
               "Stage exact SCRFD weights and the real six-face image"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, "scrfd_10g_bnkps-f32", filename),
               "Select the existing standalone SCRFD catalog entry"))
        return 1;
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(confidence && confidence->value() == .5 && iou &&
                       !iou->isHidden() && iou->value() == .4 && replace &&
                       !replace->isHidden() && !replace->isChecked(),
               "SCRFD exposes source confidence, IoU and Replace controls"))
        return 1;
    QString status;
    if (!check(runAndWait(window, &status, nullptr), "Run real SCRFD"))
        return 1;
    const auto shapes = readJson(sidecar)["shapes"].toArray();
    if (!check(shapes.size() == 36, "Six source faces and five points each"))
        return 1;
    const QStringList names = {
            "face", "left_eye",          "right_eye",
            "nose", "left_mouth_corner", "right_mouth_corner"};
    double previousScore = 0.;
    for (int group = 0; group < 6; ++group) {
        const double score = shapes[group * 6].toObject()["score"].toDouble();
        if (!check(score >= previousScore, "Source reversed detection order"))
            return 1;
        previousScore = score;
        for (int k = 0; k < names.size(); ++k) {
            const auto shape = shapes[group * 6 + k].toObject();
            if (!check(shape["label"] == names[k] &&
                               shape["group_id"].toInt(-1) == group &&
                               shape["shape_type"] ==
                                       (k ? "point" : "rectangle"),
                       "Source labels, point types and group IDs"))
                return 1;
            for (const auto& point : shape["points"].toArray())
                for (const auto& value : point.toArray())
                    if (!check(value.toDouble() == double(value.toInt()),
                               "Source integer pixel coordinates"))
                        return 1;
        }
    }
    confidence->setValue(.99);
    if (!check(runAndWait(window, &status, nullptr) &&
                       readJson(sidecar)["shapes"].toArray().isEmpty(),
               "Live threshold update and empty Replace clear annotations"))
        return 1;
    confidence->setValue(.01);
    iou->setValue(.2);
    if (!check(runAndWait(window, &status, nullptr) &&
                       readJson(sidecar)["shapes"].toArray().size() > 36,
               "Low confidence reaches the detector before source NMS"))
        return 1;
    return 0;
}

int runYoloResnet(ccStdPluginInterface* plugin,
                  QMainWindow* window,
                  const QTemporaryDir& work,
                  const QStringList& inputs,
                  const aicore_yolo_detect_classify_pipeline_entry& pipeline,
                  const QString& capture) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(),
               "Temporary detection/classification data root"))
        return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString detector =
            catalogWeight(pipeline.detector_filename,
                          aicore_yolo_model_cache_dir, aicore_yolo_free_buffer);
    const QString classifier =
            catalogWeight(pipeline.classifier_filename,
                          aicore_yolo_model_cache_dir, aicore_yolo_free_buffer);
    QDir().mkpath(QFileInfo(detector).absolutePath());
    const QString image = work.filePath("composed.png");
    const QString sidecar = work.filePath("composed.json");
    const QImage decoded(inputs[2]);
    if (!check(stageModel(inputs[0], detector) &&
                       stageModel(inputs[1], classifier) &&
                       decoded.save(image, "PNG"),
               "Stage original detector, classifier and pixels"))
        return 1;
    QFile seed(sidecar);
    const auto bytes = QJsonDocument(QJsonObject{{"fixture_extra", "preserved"},
                                                 {"shapes", QJsonArray()}})
                               .toJson();
    if (!check(seed.open(QIODevice::WriteOnly) &&
                       seed.write(bytes) == bytes.size(),
               "Seed unknown annotation fields"))
        return 1;
    seed.close();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, QString::fromUtf8(pipeline.display_name),
                           QString::fromUtf8(pipeline.detector_filename)),
               "Select the public detector/classifier recipe"))
        return 1;
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(confidence && confidence->isHidden() && iou && iou->isHidden() &&
                       replace && replace->isHidden(),
               "Source Meta.widgets exposes Run only"))
        return 1;
    QString status;
    QJsonArray retained;
    QJsonArray first;
    for (int run = 0; run < 2; ++run) {
        if (!check(runAndWait(window, &status, nullptr),
                   "Run actual composed plugin"))
            return 1;
        const auto saved = readJson(sidecar);
        const auto shapes = saved["shapes"].toArray();
        const QStringList labels{"suit", "race car", "fur coat", "trolleybus",
                                 "stretcher"};
        if (!check(shapes.size() == labels.size() &&
                           saved["fixture_extra"] == "preserved",
                   "Replacement preserves unknown fields and all source "
                   "objects"))
            return 1;
        for (int i = 0; i < shapes.size(); ++i) {
            const auto shape = shapes[i].toObject();
            if (!check(shape["label"] == labels[i] &&
                               shape["shape_type"] == "rectangle" &&
                               shape["points"].toArray().size() == 4,
                       "Source classified labels and order"))
                return 1;
        }
        if (run && !check(shapes == first,
                          "Repeated Run replaces rather than duplicates"))
            return 1;
        first = shapes;
        retained.append(saved);
    }
    const QString emptyImage = work.filePath("empty.png");
    const QString emptySidecar = work.filePath("empty.json");
    QImage black(decoded.size(), QImage::Format_RGB888);
    black.fill(Qt::black);
    QFile emptySeed(emptySidecar);
    const auto emptyBytes =
            QJsonDocument(QJsonObject{{"fixture_extra", "preserved"},
                                      {"shapes", QJsonArray{first[0]}}})
                    .toJson();
    if (!check(black.save(emptyImage, "PNG") &&
                       emptySeed.open(QIODevice::WriteOnly) &&
                       emptySeed.write(emptyBytes) == emptyBytes.size(),
               "Stage an empty-result image with a previous annotation"))
        return 1;
    emptySeed.close();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, emptyImage));
    QJsonArray emptyDocuments;
    for (int run = 0; run < 2; ++run) {
        if (!check(runAndWait(window, &status, nullptr),
                   "Run the original composition on an empty image"))
            return 1;
        const auto doc = readJson(emptySidecar);
        if (!check(doc["shapes"].toArray().isEmpty() &&
                           doc["fixture_extra"] == "preserved",
                   "An empty replacement clears old shapes and keeps metadata"))
            return 1;
        emptyDocuments.append(doc);
    }
    QFile emptyOutput(capture + ".negative.json");
    const auto emptyResult = QJsonDocument(emptyDocuments).toJson();
    if (!check(emptyOutput.open(QIODevice::WriteOnly) &&
                       emptyOutput.write(emptyResult) == emptyResult.size() &&
                       black.save(capture + ".negative.input.png", "PNG"),
               "Retain empty replacement documents and exact input"))
        return 1;
    window->close();
    window->show();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    if (!check(readJson(sidecar)["shapes"].toArray() == first &&
                       runAndWait(window, &status, nullptr) &&
                       readJson(sidecar)["shapes"].toArray() == first,
               "Close/reopen restores source shapes and worker inference"))
        return 1;
    retained.append(readJson(sidecar));
    BatchCommandHost host;
    plugin->registerCommands(&host);
    const QString schemaPath = work.filePath("schema.json");
    if (!check(host.command && host.run({"HELP", "RESULT_JSON", schemaPath}),
               "Query the actual native batch schema"))
        return 1;
    bool taskChoice = false;
    for (const auto option : readJson(schemaPath)["options"].toArray()) {
        const auto row = option.toObject();
        if (row["key"] == "TASK")
            taskChoice = row["type"].toString().split('|').contains(
                    QString::fromUtf8(pipeline.id));
    }
    const QString listPath = work.filePath("models.json");
    const QString task = QString::fromUtf8(pipeline.id);
    if (!check(taskChoice && host.run({"TASK", task, "LIST_MODELS", "1",
                                       "RESULT_JSON", listPath}),
               "Native schema exposes the public composition recipe"))
        return 1;
    const auto models = readJson(listPath)["models"].toArray();
    if (!check(models.size() == 1 &&
                       models[0].toObject()["filename"] ==
                               QString::fromUtf8(pipeline.detector_filename),
               "Native list resolves the owning detector recipe"))
        return 1;
    QJsonArray batchDocuments;
    for (int run = 0; run < 2; ++run) {
        const QString out = work.filePath("batch");
        if (!check(host.run({"TASK", task, "DEVICE", "cpu", "THREADS", "4",
                             "IMAGE", image, "OUT_DIR", out}),
                   "Run the actual native composition with catalog defaults")) {
            std::fprintf(stderr, "%s\n",
                         host.errors.join('\n').toUtf8().constData());
            return 1;
        }
        const auto manifest = readJson(out + "/_anylabel_result.json");
        const auto doc = readJson(out + "/composed.json");
        const auto shapes = doc["shapes"].toArray();
        if (!check(manifest["ok"] == 1 && manifest["failed"] == 0 &&
                           manifest["dependency_model"] == classifier &&
                           shapes.size() == first.size(),
                   "Native batch retains dependency identity and output count"))
            return 1;
        for (int i = 0; i < shapes.size(); ++i) {
            const auto shape = shapes[i].toObject();
            const auto gui = first[i].toObject();
            if (!check(shape["label"] == gui["label"] &&
                               shape["shape_type"] == gui["shape_type"] &&
                               shape["points"] == gui["points"],
                       "Native and GUI composition share exact ordered shapes"))
                return 1;
        }
        batchDocuments.append(doc);
    }
    QFile batchOutput(capture + ".batch.json");
    const auto batchBytes = QJsonDocument(batchDocuments).toJson();
    if (!check(batchOutput.open(QIODevice::WriteOnly) &&
                       batchOutput.write(batchBytes) == batchBytes.size(),
               "Retain native composition exports"))
        return 1;
    QFile output(capture);
    const auto result = QJsonDocument(retained).toJson();
    if (!check(output.open(QIODevice::WriteOnly) &&
                       output.write(result) == result.size() &&
                       decoded.save(capture + ".input.png", "PNG"),
               "Retain actual GUI documents and input"))
        return 1;
    return 0;
}

int runYoloSam2(QMainWindow* window,
                const QTemporaryDir& work,
                const QStringList& inputs,
                const aicore_yolo_sam2_pipeline_entry& pipeline,
                const QString& capture) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary YOLO/SAM2 data root")) return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString detector =
            catalogWeight(pipeline.detector_filename,
                          aicore_yolo_model_cache_dir, aicore_yolo_free_buffer);
    const QString segmenter =
            catalogWeight(pipeline.segmenter_filename,
                          aicore_sam3_model_cache_dir, aicore_sam3_free_buffer);
    QDir().mkpath(QFileInfo(detector).absolutePath());
    QDir().mkpath(QFileInfo(segmenter).absolutePath());
    const QString image = work.filePath("composed.png");
    const QString sidecar = work.filePath("composed.json");
    const QImage decoded(inputs[2]);
    if (!check(stageModel(inputs[0], detector) &&
                       stageModel(inputs[1], segmenter) &&
                       decoded.save(image, "PNG"),
               "Stage original published composition and lossless input"))
        return 1;
    QFile seed(sidecar);
    const QJsonObject extra{{"fixture_extra", "preserved"},
                            {"shapes", QJsonArray()}};
    const auto bytes = QJsonDocument(extra).toJson();
    if (!check(seed.open(QIODevice::WriteOnly) &&
                       seed.write(bytes) == bytes.size(),
               "Seed unknown annotation fields"))
        return 1;
    seed.close();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, QString::fromUtf8(pipeline.display_name),
                           QString::fromUtf8(pipeline.detector_filename)),
               "Select the public composed catalog recipe on CPU"))
        return 1;
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(output && output->isVisible() &&
                       output->currentData() == "polygon" &&
                       output->count() == 3 && confidence &&
                       confidence->value() == .25 && iou &&
                       iou->value() == .45 && replace && replace->isVisible() &&
                       !replace->isChecked(),
               "Use the source composition controls and defaults"))
        return 1;
    QJsonArray captures;
    QString status;
    for (const QString& mode :
         {QStringLiteral("polygon"), QStringLiteral("rectangle"),
          QStringLiteral("rotation")}) {
        output->setCurrentIndex(output->findData(mode));
        if (!check(runAndWait(window, &status, nullptr),
                   "Run the actual composed plugin workflow"))
            return 1;
        const auto saved = readJson(sidecar);
        const auto shapes = saved["shapes"].toArray();
        QStringList labels;
        for (const auto& value : shapes) {
            const auto shape = value.toObject();
            const auto points = shape["points"].toArray();
            if (!check(shape["shape_type"] == mode &&
                               (mode == "polygon"
                                        ? points.size() >= 4 &&
                                                  points.first() ==
                                                          points.last()
                                        : points.size() == 4),
                       "Save the selected source shape representation"))
                return 1;
            labels.append(shape["label"].toString());
        }
        if (!check(labels.count("bus") == 1 && labels.count("person") == 4 &&
                           labels.size() == 5 &&
                           saved["fixture_extra"] == "preserved",
                   "Replacement retains all five instances and unknown fields"))
            return 1;
        captures.append(QJsonObject{{"mode", mode}, {"document", saved}});
    }
    replace->click();
    if (!check(runAndWait(window, &status, nullptr) &&
                       readJson(sidecar)["shapes"].toArray().size() == 10,
               "Preserve appends the next composed result"))
        return 1;
    QFile retained(capture);
    const auto result = QJsonDocument(captures).toJson();
    if (!check(retained.open(QIODevice::WriteOnly) &&
                       retained.write(result) == result.size() &&
                       decoded.save(capture + ".input.png", "PNG"),
               "Retain saved annotations and exact decoded input for truth"))
        return 1;
    return 0;
}

int runYoloMobileSam(ccStdPluginInterface* plugin,
                     QMainWindow* window,
                     const QTemporaryDir& work,
                     const QStringList& inputs,
                     const QString& capture) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary YOLO/MobileSAM data root"))
        return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString detector =
            catalogWeight("yolov5s-source-f32.gguf",
                          aicore_yolo_model_cache_dir, aicore_yolo_free_buffer);
    const QString segmenter =
            catalogWeight("sam-mobile-source-f32.gguf",
                          aicore_sam3_model_cache_dir, aicore_sam3_free_buffer);
    QDir().mkpath(QFileInfo(detector).absolutePath());
    QDir().mkpath(QFileInfo(segmenter).absolutePath());
    const QString image = work.filePath("mobile-sam.jpg");
    const QString sidecar = work.filePath("mobile-sam.json");
    const QImage decoded(inputs.at(2));
    BatchCommandHost host;
    plugin->registerCommands(&host);
    const QString schemaPath = work.filePath("mobile-sam-schema.json");
    const QString listPath = work.filePath("mobile-sam-models.json");
    if (!check(host.command && host.run({"HELP", "RESULT_JSON", schemaPath}),
               "Expose the native MobileSAM batch schema"))
        return 1;
    bool mobileTask = false;
    for (const auto option : readJson(schemaPath)["options"].toArray()) {
        const auto row = option.toObject();
        if (row["key"] == "TASK")
            mobileTask = row["type"].toString().split('|').contains(
                    QStringLiteral("yolov5-sam-mobile"));
    }
    if (!check(mobileTask &&
                       host.run({"TASK", "yolov5-sam-mobile", "LIST_MODELS",
                                 "1", "RESULT_JSON", listPath}),
               "List the owning YOLOv5 detector for MobileSAM"))
        return 1;
    const auto mobileModels = readJson(listPath)["models"].toArray();
    if (!check(mobileModels.size() == 1 &&
                       mobileModels[0].toObject()["filename"] ==
                               "yolov5s-source-f32.gguf",
               "Keep the MobileSAM detector in the YOLO catalog"))
        return 1;
    if (!check(stageModel(inputs.at(0), detector) &&
                       stageModel(inputs.at(1), segmenter) &&
                       decoded.save(image, "JPG"),
               "Stage the original YOLOv5s/MobileSAM recipe and input"))
        return 1;
    const QJsonObject retainedShape{
            {"label", "manual"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{2, 2}, QJsonArray{8, 8}}},
            {"flags", QJsonObject{}}};
    QFile seed(sidecar);
    const QByteArray seedDocument =
            QJsonDocument(
                    QJsonObject{{"version", "4.1.3"},
                                {"imagePath", QStringLiteral("mobile-sam.jpg")},
                                {"imageData", QJsonValue::Null},
                                {"flags", QJsonObject{}},
                                {"shapes", QJsonArray{retainedShape}}})
                    .toJson();
    if (!check(seed.open(QIODevice::WriteOnly) &&
                       seed.write(seedDocument) == seedDocument.size(),
               "Seed the existing manual annotation for replacement"))
        return 1;
    seed.close();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    if (!check(objects && objects->count() == 1,
               "Load the retained manual annotation before auto labeling"))
        return 1;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, "YOLOv5s-MobileSAM (ViT-Huge)",
                           "yolov5s-source-f32.gguf"),
               "Select the upstream YOLOv5s-MobileSAM configuration"))
        return 1;
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(output && output->isVisible() && output->count() == 2 &&
                       output->currentData() == "polygon" && confidence &&
                       confidence->value() == .25 && iou &&
                       iou->value() == .45 && replace && replace->isVisible(),
               "Expose the source polygon/rectangle controls and defaults"))
        return 1;
    QString status;
    if (!check(runAndWait(window, &status, nullptr),
               "Run YOLO detections through MobileSAM"))
        return 1;
    auto document = readJson(sidecar);
    auto shapes = document["shapes"].toArray();
    QStringList labels;
    for (const auto& value : shapes) {
        const auto shape = value.toObject();
        const auto points = shape["points"].toArray();
        if (!check(shape["shape_type"] == "polygon" && points.size() >= 4 &&
                           points.first() == points.last(),
                   "Save a closed MobileSAM polygon for each detector row"))
            return 1;
        labels.append(shape["label"].toString());
    }
    if (!check(labels.count("bus") == 1 && labels.count("person") == 4 &&
                       shapes.size() == 5 && !labels.contains("manual"),
               "Replace existing annotations with five detector results"))
        return 1;

    const QJsonArray automaticShapes = shapes;
    QJsonObject automaticDocument = document;
    automaticDocument.insert("shapes", automaticShapes);
    const auto automaticPath = capture + ".automatic.json";
    const auto inputPath = capture + ".input.jpg";
    QFile::remove(automaticPath);
    QFile::remove(inputPath);
    QFile automaticCapture(automaticPath);
    const QByteArray automaticResult =
            QJsonDocument(automaticDocument).toJson();
    if (!check(automaticCapture.open(QIODevice::WriteOnly) &&
                       automaticCapture.write(automaticResult) ==
                               automaticResult.size() &&
                       QFile::copy(image, inputPath),
               "Retain exact YOLO/MobileSAM model input and automatic output"))
        return 1;

    auto* canvas = findCanvas(window);
    if (!check(canvas && objects, "MobileSAM prompt canvas and object list"))
        return 1;
    bool pointTool = false;
    for (auto* action : window->findChildren<QAction*>()) {
        if (action->data() == "sam_point") {
            action->trigger();
            pointTool = action->isChecked();
            break;
        }
    }
    if (!check(pointTool, "Activate upstream MobileSAM point prompting"))
        return 1;
    const QPointF point =
            QPointF(canvas->width() / 2.0, canvas->height() / 2.0);
    QMouseEvent press(QEvent::MouseButtonPress, point,
                      canvas->mapToGlobal(point.toPoint()), Qt::LeftButton,
                      Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(canvas, &press);
    QMouseEvent release(QEvent::MouseButtonRelease, point,
                        canvas->mapToGlobal(point.toPoint()), Qt::LeftButton,
                        Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(canvas, &release);
    if (!check(waitForInference(window, &status, nullptr) &&
                       objects->count() > shapes.size(),
               "Refine the same image with a cached MobileSAM point prompt"))
        return 1;
    if (!check(finishPendingObject(window),
               "Confirm the manual MobileSAM object"))
        return 1;
    document = readJson(sidecar);
    shapes = document["shapes"].toArray();
    bool detectionsPreserved = shapes.size() > automaticShapes.size();
    for (int index = 0; detectionsPreserved && index < automaticShapes.size();
         ++index)
        detectionsPreserved = shapes[index] == automaticShapes[index];
    if (!check(detectionsPreserved,
               "Manual refinement appends without changing detector results"))
        return 1;
    QFile retained(capture);
    const QByteArray result = QJsonDocument(document).toJson();
    if (!check(retained.open(QIODevice::WriteOnly) &&
                       retained.write(result) == result.size() &&
                       decoded.save(capture + ".input.png", "PNG"),
               "Retain the automatic and interactive source annotations"))
        return 1;
    return 0;
}

int runYoloAnnotation(ccStdPluginInterface* plugin,
                      QMainWindow* window,
                      const QTemporaryDir& work,
                      const QStringList& inputs,
                      const QString& capture,
                      const QString& family) {
    const auto* tracking =
            aicore_yolo_tracking_pipeline_by_id(family.toUtf8().constData());
    QTemporaryDir localRoot;
    if (!tracking) {
        if (!check(localRoot.isValid(), "Temporary YOLO annotations data root"))
            return 1;
        qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    }
    const bool pose = family.contains("-pose");
    const bool obb = tracking || family.contains("-obb");
    const bool carBus = tracking || family.contains("-car-bus-obb-source");
    const bool world = family.contains("-worldv2-source");
    const bool frozenWorld = family == "yolov8l-worldv2-cc3m-source";
    const bool v9 = family.startsWith("yolov9") || family.startsWith("gelan-");
    const bool v5 = family.startsWith("yolov5");
    const bool csl = v5 && obb;
    const bool v6 = family.startsWith("yolov6");
    const bool v7 = family == "yolov7-source";
    const bool gold = family.startsWith("gold_yolo_");
    const bool doclayout = family == "doclayout_yolo-source";
    const bool v12 = family.startsWith("yolo12");
    const bool hyperYolo = family.startsWith("hyper-yolos");
    const bool detection = doclayout || gold || v5 || v6 || v7 || v12 ||
                           world || family.contains("-oiv7-source") ||
                           family.startsWith("yolov10") || v9 ||
                           family == "hyper-yolos-source" || frozenWorld;
    const bool yolov8 = family.startsWith("yolov8");
    const bool yolo11 = family == "yolo11s-seg-source";
    const QString filename =
            tracking ? QString::fromUtf8(tracking->detector_filename)
                     : family + "-f32.gguf";
    QStringList expectedLabels{"bus", "person", "person", "person"};
    if (yolov8 || yolo11 || hyperYolo) expectedLabels.append("person");
    if (family == "yolov8n-seg") expectedLabels.append("skateboard");
    if (family == "yolov8s-seg" || family == "yolov8m-seg")
        expectedLabels.append("tie");
    if (family == "yolov8s-worldv2-source")
        expectedLabels = QStringList{"person", "person",      "person", "bus",
                                     "person", "stop sign",   "tie",    "tie",
                                     "person", "potted plant"};
    if (frozenWorld)
        expectedLabels = QStringList{
                "bus",           "person",      "person", "person",
                "person",        "stop sign",   "tie",    "fire hydrant",
                "traffic light", "fire hydrant"};
    if (family == "yolov8m-worldv2-source")
        expectedLabels =
                QStringList{"bus",    "person",    "person", "person",
                            "person", "stop sign", "tie",    "traffic light"};
    if (family == "yolov8l-worldv2-source")
        expectedLabels = QStringList{"bus",    "person",       "person",
                                     "person", "person",       "tie",
                                     "tie",    "fire hydrant", "stop sign"};
    if (family == "yolov8x-worldv2-source")
        expectedLabels = QStringList{"bus",          "person", "person",
                                     "person",       "person", "fire hydrant",
                                     "fire hydrant", "tie",    "stop sign"};
    if (family == "yolov8n-oiv7-source")
        expectedLabels = QStringList{"Man",      "Footwear", "Footwear",
                                     "Footwear", "Footwear", "Man",
                                     "Wheel",    "Woman",    "Footwear"};
    if (family == "yolov8s-oiv7-source")
        expectedLabels = QStringList{
                "Man",      "Man",   "Bus", "Footwear", "Footwear", "Footwear",
                "Footwear", "Jeans", "Man", "Wheel",    "Footwear", "Footwear"};
    if (family == "yolov8m-oiv7-source")
        expectedLabels = QStringList{
                "Bus",      "Man", "Footwear", "Footwear", "Footwear",
                "Footwear", "Man", "Jeans",    "Man",      "Jeans",
                "Footwear", "Man", "Wheel"};
    if (family == "yolov8l-oiv7-source")
        expectedLabels =
                QStringList{"Man",      "Footwear", "Footwear", "Bus",
                            "Footwear", "Footwear", "Jeans",    "Woman",
                            "Man",      "Jeans",    "Footwear", "Jeans"};
    if (family == "yolov8x-oiv7-source")
        expectedLabels = QStringList{"Man",      "Bus", "Footwear", "Footwear",
                                     "Footwear", "Man", "Footwear", "Jeans",
                                     "Jeans",    "Man", "Footwear", "Jeans"};
    if (family == "yolov8x6-oiv7-source")
        expectedLabels = QStringList{
                "Bus",      "Footwear", "Man",   "Man", "Footwear", "Footwear",
                "Footwear", "Jeans",    "Jeans", "Man", "Jeans",    "Footwear"};
    if (family == "yolov10n-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov10s-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov10m-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov10b-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov10l-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov10x-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov9c-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolov9e-source")
        expectedLabels =
                QStringList{"person", "person", "person", "bus", "person"};
    if (family == "gelan-c-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "gelan-e-source")
        expectedLabels = QStringList{"bus",    "person", "person",
                                     "person", "person", "tie"};
    if (family == "yolo12n-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolo12s-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolo12m-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "yolo12l-source")
        expectedLabels = QStringList{"bus",    "person", "person",
                                     "person", "person", "tie"};
    if (family == "yolo12x-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (v7)
        expectedLabels =
                QStringList{"person", "person", "bus", "person", "person"};
    if (family == "yolov5n-source")
        expectedLabels = QStringList{"person", "person", "person", "bus"};
    if (family == "yolov5s-source")
        expectedLabels =
                QStringList{"person", "person", "person", "bus", "person"};
    if (family == "yolov5m-source")
        expectedLabels =
                QStringList{"person", "person", "person", "person", "bus"};
    if (family == "yolov5l-source")
        expectedLabels =
                QStringList{"person", "person", "person", "bus", "person"};
    if (family == "yolov5x-source")
        expectedLabels =
                QStringList{"person", "person", "person", "bus", "person"};
    if (family == "yolov6s-source")
        expectedLabels = QStringList{"bus",    "person",    "person", "person",
                                     "person", "stop sign", "tie"};
    if (family == "yolov6s6-source")
        expectedLabels = QStringList{"bus",    "person", "person", "person",
                                     "person", "tie",    "bicycle"};
    if (family == "yolov6s_mbla-source")
        expectedLabels = QStringList{"bus",    "person", "person",
                                     "person", "person", "tie"};
    if (family == "yolov6m_mbla-source")
        expectedLabels = QStringList{"bus",    "person", "person",
                                     "person", "person", "tie"};
    if (family == "yolov6l_mbla-source")
        expectedLabels = QStringList{"bus",    "person", "person",
                                     "person", "person", "tie"};
    if (family == "yolov6x_mbla-source")
        expectedLabels =
                QStringList{"bus", "person", "person", "person", "person"};
    if (family == "gold_yolo_n-source")
        expectedLabels =
                QStringList{"bus",    "person",       "person", "person",
                            "person", "fire hydrant", "car",    "person"};
    if (family == "gold_yolo_s-source")
        expectedLabels =
                QStringList{"person", "bus", "person", "person", "person"};
    if (family == "gold_yolo_m-source")
        expectedLabels = QStringList{"bus",    "person", "person",
                                     "person", "person", "traffic light"};
    if (family == "gold_yolo_l-source")
        expectedLabels =
                QStringList{"bus", "person",  "person", "person", "person",
                            "tie", "handbag", "person", "tie",    "bicycle"};
    if (doclayout)
        expectedLabels =
                QStringList{"plain text",     "plain text", "figure",
                            "figure",         "plain text", "table",
                            "plain text",     "table",      "figure_caption",
                            "figure_caption", "abandon",    "abandon",
                            "title",          "abandon",    "table_footnote",
                            "abandon"};
    const bool p6Pose = family == "yolov8x-pose-p6-source";
    const bool v8Pose = family == "yolov8n-pose-source";
    const int expectedPeople = p6Pose ? 4 : v8Pose ? 3 : 4;
    const int expected = pose  ? (p6Pose                        ? 52
                                  : v8Pose                      ? 49
                                  : family.startsWith("yolo11") ? 54
                                                                : 53)
                         : csl ? (family.contains("dotav15")         ? 648
                                  : family.contains("dotav20")       ? 628
                                  : family.contains("drone-vehicle") ? 247
                                                                     : 513)
                         : obb ? 300
                               : expectedLabels.size();
    const double threshold = carBus ? .1
                             : family.startsWith("yolov10") || v9 || v12 ||
                                             v5 || v6 || v7 || gold || doclayout
                                     ? .25
                             : world || frozenWorld                 ? .1
                             : pose                                 ? .5
                             : yolov8 || yolo11 || obb || hyperYolo ? .25
                                                                    : .5;
    const QString weights =
            catalogWeight(filename.toUtf8().constData(),
                          aicore_yolo_model_cache_dir, aicore_yolo_free_buffer);
    QDir().mkpath(QFileInfo(weights).absolutePath());
    const QString image = work.filePath("yolo-seg.jpg");
    const QString sidecar = work.filePath("yolo-seg.json");
    if (!check(stageModel(inputs[0], weights) && QFile::copy(inputs[1], image),
               "Stage catalog YOLO annotations and real input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window,
                           tracking ? QString::fromUtf8(tracking->display_name)
                                    : family,
                           filename),
               "Select existing YOLO catalog entry on CPU"))
        return 1;
    if (world) {
        auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
        auto* tagger = window->findChild<QComboBox*>("AnnotationObjectTagger");
        if (!check(text && tagger, "World prompt and optional tagger controls"))
            return 1;
        text->clear();
        tagger->setCurrentIndex(0);
        if (!check(tagger->currentData().toString().isEmpty(),
                   "Use only the checkpoint vocabulary"))
            return 1;
    }
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    if (!check(confidence && iou, "YOLO threshold controls")) return 1;
    const auto* entry =
            aicore_yolo_model_by_filename(filename.toUtf8().constData());
    if (!check(entry && iou->isHidden() ==
                                bool(entry->end2end && !entry->text_input),
               "Show source IoU only for adapters declaring that control"))
        return 1;

    if ((carBus || frozenWorld) &&
        !check(confidence->value() == .1 && iou->value() == (carBus ? .5 : .3),
               "Original thresholds come from the public catalog"))
        return 1;
    if (csl && !check(confidence->value() == .25 && iou->value() == .2,
                      "Original CSL thresholds come from the public catalog"))
        return 1;
    if (csl) {
        auto* classes =
                window->findChild<QPushButton*>("AnnotationClassesFilter");
        if (!check(classes && classes->isHidden(),
                   "Original CSL adapter does not expose class filtering"))
            return 1;
    }

    if (!carBus &&
        (yolov8 || yolo11 || obb || family.startsWith("yolov10") || v9 || v12 ||
         v5 || v6 || v7 || gold || doclayout || hyperYolo)) {
        confidence->setValue(threshold);
        iou->setValue(csl                    ? .2
                      : world || frozenWorld ? .3
                      : pose                 ? .6
                      : obb                  ? .7
                                             : .45);
    }
    QString status;
    if (!check(runAndWait(window, &status, nullptr),
               "Run YOLO annotations through the real plugin worker"))
        return 1;
    const auto first = readJson(sidecar);
    if (tracking) {
        if (!check(status.contains(QStringLiteral(" on cpu"),
                                   Qt::CaseInsensitive),
                   "Auto backend resolves this CPU-only registry to CPU"))
            return 1;
        auto* reset = window->findChild<QPushButton*>("AnnotationResetTracker");
        auto* classes =
                window->findChild<QPushButton*>("AnnotationClassesFilter");
        auto* replace =
                window->findChild<QPushButton*>("AnnotationReplaceToggle");
        if (!check(reset && !reset->isHidden() && classes &&
                           !classes->isHidden() && replace &&
                           !replace->isHidden() && !replace->isChecked() &&
                           !first["shapes"].toArray().isEmpty(),
                   "Original tracking widgets and first-frame annotations"))
            return 1;
        QJsonArray documents{first};
        const auto append = [&] { documents.append(readJson(sidecar)); };
        if (!check(runAndWait(window, &status, nullptr),
                   "Advance tracker on the second frame"))
            return 1;
        append();
        reset->click();
        if (!check(runAndWait(window, &status, nullptr),
                   "Reset tracker on its worker thread"))
            return 1;
        append();
        confidence->setValue(1);
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"].toArray().isEmpty(),
                   "Empty tracking result replaces previous annotations"))
            return 1;
        append();
        confidence->setValue(.1);
        if (!check(runAndWait(window, &status, nullptr),
                   "Resume after an empty detection frame"))
            return 1;
        append();
        window->close();
        window->show();
        if (!check(runAndWait(window, &status, nullptr),
                   "Resume tracking after close and reopen"))
            return 1;
        append();
        if (!check(selectClassFilter(window, {QStringLiteral("bus")}),
                   "Select the original tracker class filter"))
            return 1;
        reset->click();
        if (!check(runAndWait(window, &status, nullptr),
                   "Track only the selected OBB class"))
            return 1;
        append();
        for (const auto& value : readJson(sidecar)["shapes"].toArray())
            if (!check(value.toObject()["label"] == "bus",
                       "Exclude the unselected car class"))
                return 1;
        QFile output(capture);
        const auto bytes = QJsonDocument(documents).toJson();
        if (!check(output.open(QIODevice::WriteOnly) &&
                           output.write(bytes) == bytes.size() &&
                           QImage(image).save(capture + ".input.png", "PNG"),
                   "Retain tracking workflow documents and exact decoded "
                   "input"))
            return 1;
        BatchCommandHost host;
        plugin->registerCommands(&host);
        const QString schemaPath = work.filePath("schema.json");
        if (!check(host.command &&
                           host.run({"HELP", "RESULT_JSON", schemaPath}),
                   "Query the tracking command's actual native schema"))
            return 1;
        bool taskChoice = false;
        for (const auto option : readJson(schemaPath)["options"].toArray()) {
            const auto row = option.toObject();
            if (row["key"] == "TASK")
                taskChoice = row["type"].toString().split('|').contains(family);
        }
        const QString listPath = work.filePath("models.json");
        if (!check(taskChoice && host.run({"TASK", family, "LIST_MODELS", "1",
                                           "RESULT_JSON", listPath}),
                   "Native HELP exposes the original tracking recipe"))
            return 1;
        const auto models = readJson(listPath)["models"].toArray();
        if (!check(models.size() == 1 &&
                           models[0].toObject()["filename"] == filename,
                   "Native model listing retains the original detector"))
            return 1;
        const QString second = work.filePath("second.png");
        const QString empty = work.filePath("empty.png");
        QImage black(QImage(image).size(), QImage::Format_RGB888);
        black.fill(Qt::black);
        if (!check(QImage(image).save(second, "PNG") &&
                           black.save(empty, "PNG"),
                   "Stage ordered repeated and empty tracking inputs"))
            return 1;
        QJsonArray batchDocuments;
        for (int run = 0; run < 2; ++run) {
            const QString out = work.filePath("tracking-batch");
            if (!check(host.run({"TASK", family, "DEVICE", "cpu", "THREADS",
                                 "4", "IMAGE", image, "IMAGE", second, "IMAGE",
                                 empty, "OUT_DIR", out}),
                       "Run a fresh stateful native tracking batch")) {
                std::fprintf(stderr, "%s\n",
                             host.errors.join('\n').toUtf8().constData());
                return 1;
            }
            const auto manifest = readJson(out + "/_anylabel_result.json");
            if (!check(manifest["ok"] == 3 && manifest["failed"] == 0,
                       "Native tracking completes all three ordered frames"))
                return 1;
            for (int i = 0; i < 3; ++i) {
                const auto item = manifest["items"].toArray()[i].toObject();
                const auto doc = readJson(
                        item["outputs"].toObject()["annotation"].toString());
                const auto expected =
                        i == 2 ? QJsonArray()
                               : documents[i].toObject()["shapes"].toArray();
                if (!check(doc["shapes"].toArray() == expected,
                           "Native and GUI tracking retain identical ordered "
                           "shapes, IDs and empty-frame behavior"))
                    return 1;
                batchDocuments.append(doc);
            }
        }
        QFile batchOutput(capture + ".batch.json");
        const auto batchBytes = QJsonDocument(batchDocuments).toJson();
        if (!check(batchOutput.open(QIODevice::WriteOnly) &&
                           batchOutput.write(batchBytes) == batchBytes.size(),
                   "Retain fresh native tracking batches for independent "
                   "comparison"))
            return 1;
        std::fprintf(stdout, "PASS original OBB tracking plugin workflow\n");
        return 0;
    }
    const auto shapes = first["shapes"].toArray();
    if (!check(shapes.size() == expected, "Retain all official annotations"))
        return 1;
    QStringList labels;
    int people = 0;
    for (const auto& value : shapes) {
        const auto shape = value.toObject();
        const auto points = shape["points"].toArray();
        labels.append(shape["label"].toString());
        if (obb) {
            if (!check(shape["shape_type"] == "rotation" &&
                               points.size() == 4 &&
                               ((carBus && (shape["label"] == "car" ||
                                            shape["label"] == "bus")) ||
                                (csl && !shape["label"].toString().isEmpty()) ||
                                shape["label"] == "ship" ||
                                (family == "yolov8s-obb-source" &&
                                 shape["label"] == "harbor")) &&
                               shape["score"].toDouble() >= threshold &&
                               shape["direction"].isDouble() &&
                               shape["direction"].toDouble() >= 0 &&
                               shape["direction"].toDouble() < 6.2831853072,
                       "Save all source oriented boxes and rotation "
                       "directions"))
                return 1;
            continue;
        }
        if (pose) {
            const bool point = shape["shape_type"] == "point";
            if (!point) ++people;
            if (!check((point || shape["shape_type"] == "rectangle") &&
                               points.size() == (point ? 1 : 4) &&
                               shape["group_id"].toInt(-1) >= 0 &&
                               shape["group_id"].toInt() < expectedPeople &&
                               shape["score"].toDouble() >= (point ? .25 : .5),
                       "Retain source pose grouping and visibility"))
                return 1;
            if (point) {
                const auto xy = points.first().toArray();
                if (!check(xy[0].toDouble() == xy[0].toInt() &&
                                   xy[1].toDouble() == xy[1].toInt(),
                           "Save upstream integer keypoint coordinates"))
                    return 1;
            }
            continue;
        }
        if (detection) {
            if (!check(shape["shape_type"] == "rectangle" &&
                               points.size() == 4 &&
                               shape["score"].toDouble() >= threshold,
                       "Save pinned source detection rectangles"))
                return 1;
            continue;
        }
        if (!check(shape["shape_type"] == "polygon" && points.size() >= 4 &&
                           points.first() == points.last() &&
                           shape["score"].toDouble() >= threshold,
                   "Save scored, closed upstream-style source polygons"))
            return 1;
    }
    labels.sort();
    expectedLabels.sort();
    if (family == "yolov8s-obb-source" &&
        !check(labels.count("ship") == 297 && labels.count("harbor") == 3,
               "Retain both pinned source OBB classes"))
        return 1;
    if (!check(pose ? people == expectedPeople
                    : obb || labels == expectedLabels,
               "Retain source instance classes"))
        return 1;
    if (!capture.isEmpty()) {
        QFile output(capture);
        const auto bytes = QJsonDocument(first).toJson();
        if (!check(output.open(QIODevice::WriteOnly) &&
                           output.write(bytes) == bytes.size(),
                   "Retain real plugin sidecar for source numeric readback"))
            return 1;
        if (carBus &&
            !check(QImage(image).save(capture + ".input.png", "PNG"),
                   "Retain decoded car/bus GUI pixels for the original oracle"))
            return 1;
    }
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(replace && !replace->isHidden() && !replace->isChecked(),
               "Source replacement is the initial selection"))
        return 1;
    replace->click();
    if (!check(runAndWait(window, &status, nullptr) &&
                       readJson(sidecar)["shapes"].toArray().size() ==
                               2 * expected,
               "Preserve appends the next annotation shapes"))
        return 1;
    if (carBus || csl) {
        replace->click();
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"] == first["shapes"],
                   "Replacement restores exact ordered source shapes"))
            return 1;
        window->close();
        window->show();
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        if (!check(readJson(sidecar)["shapes"] == first["shapes"] &&
                           runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"] == first["shapes"],
                   "Close/reopen retains and replaces source annotations"))
            return 1;
    }
    if (doclayout || (!detection && !pose && !obb && !world)) {
        auto* classes =
                window->findChild<QPushButton*>("AnnotationClassesFilter");
        if (!check(classes && !classes->isHidden(),
                   "The source model exposes its class filter"))
            return 1;

        replace->click();
        const QString selectedClass = doclayout ? QStringLiteral("plain text")
                                                : QStringLiteral("person");
        if (!check(selectClassFilter(window, {selectedClass}) &&
                           runAndWait(window, &status, nullptr),
                   "Run source class filtering on the reused YOLO context"))
            return 1;
        const auto filtered = readJson(sidecar)["shapes"].toArray();
        if (!check(filtered.size() == expectedLabels.count(selectedClass),
                   "Retain every annotation of the selected source class"))
            return 1;
        for (const auto& shape : filtered)
            if (!check(shape.toObject()["label"] == selectedClass,
                       "Exclude unselected source classes"))
                return 1;
        auto* model = window->findChild<QComboBox*>("AnnotationModelFamily");
        if (!check(model && model->count() > 1,
                   "Select another model before restoring the original"))
            return 1;
        model->setCurrentIndex((model->currentIndex() + 1) % model->count());
        if (!check(selectModel(window, family, filename) &&
                           selectClassFilter(window, {selectedClass}),
                   "Reloading a model restores its default class selection"))
            return 1;
        if (!check(selectClassFilter(window, {}, {selectedClass}) &&
                           runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"].toArray().size() ==
                                   expected,
                   "Clearing the class selection restores all source boxes"))
            return 1;
    }
    if (csl) {
        const int highConfidenceCount = family.contains("dotav15")         ? 124
                                        : family.contains("dotav20")       ? 74
                                        : family.contains("drone-vehicle") ? 0
                                                                           : 9;
        confidence->setValue(.8);
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"].toArray().size() ==
                                   highConfidenceCount,
                   "CSL confidence changes retain the source threshold result"))
            return 1;
        confidence->setValue(.25);
        const QString negative = work.filePath("negative.png");
        QImage blank(QImage(image).size(), QImage::Format_RGB888);
        blank.fill(Qt::black);
        if (!check(blank.save(negative), "Save the CSL negative input"))
            return 1;
        QMetaObject::invokeMethod(window, "openImage",
                                  Q_ARG(QString, negative));
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(work.filePath("negative.json"))["shapes"]
                                   .isArray() &&
                           readJson(work.filePath("negative.json"))["shapes"]
                                   .toArray()
                                   .isEmpty(),
                   "A CSL empty result saves without retaining earlier boxes"))
            return 1;
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"] == first["shapes"],
                   "Returning to the CSL image restores exact source geometry"))
            return 1;
    }
    return 0;
}

int runUPN(QMainWindow* window,
           const QTemporaryDir& work,
           const QJsonObject& fixture) {
    const QString filename = "upn-large-source-f32.gguf";
    if (!check(selectModel(window, "UPN (Swin-L)", filename),
               "Select the pinned native UPN catalog entry"))
        return 1;
    if (!check(importCustomModel(window, filename,
                                 fixture["recipe"].toString()),
               "Import the frozen UPN YAML with native weights"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    auto* mode = window->findChild<QComboBox*>("UpnMode");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    auto* canvas = static_cast<AnnotationCanvas*>(findCanvas(window));
    if (!check(backend && backend->findData("cuda") >= 0 && mode &&
                       mode->count() == 2 && !mode->isHidden() &&
                       mode->currentData() == "coarse_grained_prompt" &&
                       confidence &&
                       std::abs(confidence->value() - .45) < 1e-6 && iou &&
                       std::abs(iou->value() - .25) < 1e-6 && text &&
                       text->isHidden() && replace && replace->isHidden() &&
                       canvas,
               "UPN exposes both modes and preserves frozen YAML thresholds"))
        return 1;
    backend->setCurrentIndex(backend->findData("cuda"));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    const auto cases = fixture["cases"].toArray();
    if (!check(cases.size() == 6, "Independent UPN cases cover both modes"))
        return 1;
    for (int index = 0; index <= cases.size(); ++index) {
        const auto test = cases[index % cases.size()].toObject();
        const QString name = test["name"].toString() +
                             (index == cases.size() ? "-repeat" : "");
        const QString image = work.filePath(name + ".png");
        const QString sidecar = work.filePath(name + ".json");
        QImage rgba(test["image_path"].toString());
        if (!check(!rgba.isNull() &&
                           rgba.convertToFormat(QImage::Format_RGBA8888)
                                   .save(image),
                   "Stage real RGBA UPN input without JPEG recompression"))
            return 1;
        const QJsonObject manual{{"label", "manual"},
                                 {"shape_type", "rectangle"},
                                 {"points", QJsonArray{QJsonArray{10, 10},
                                                       QJsonArray{100, 100}}},
                                 {"flags", QJsonObject{}}};
        QFile seed(sidecar);
        const auto bytes =
                QJsonDocument(
                        QJsonObject{{"version", "4.1.3"},
                                    {"imagePath", QFileInfo(image).fileName()},
                                    {"imageData", QJsonValue::Null},
                                    {"flags", QJsonObject{{"reviewed", true}}},
                                    {"shapes", QJsonArray{manual}}})
                        .toJson();
        if (!check(seed.open(QIODevice::WriteOnly) &&
                           seed.write(bytes) == bytes.size(),
                   "Seed manual annotations before UPN replacement"))
            return 1;
        seed.close();
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        const int selected = mode->findData(test["mode"].toString());
        if (!check(selected >= 0, "Resolve the frozen proposal mode")) return 1;
        mode->setCurrentIndex(selected);
        QString status;
        if (!check(runAndWait(window, &status, nullptr),
                   "Run loaded-plugin UPN on explicit CUDA0"))
            return 1;
        const auto saved = readJson(sidecar);
        const QString capture =
                fixture["capture_dir"].toString() + "/" + name + ".json";
        QFile::remove(capture);
        if (!check(QFile::copy(sidecar, capture), "Retain UPN plugin sidecar"))
            return 1;
        const auto shapes = saved["shapes"].toArray();
        const auto boxes = test["boxes"].toArray();
        const auto scores = test["scores"].toArray();
        if (!check(shapes.size() == boxes.size() &&
                           scores.size() == boxes.size() &&
                           saved["flags"].toObject()["reviewed"].toBool(),
                   "UPN replaces prior shapes, including empty results"))
            return 1;
        for (int i = 0; i < shapes.size(); ++i) {
            const auto shape = shapes[i].toObject();
            const auto points = shape["points"].toArray();
            const auto box = boxes[i].toArray();
            if (!check(shape["label"] == "OBJECT" &&
                               shape["shape_type"] == "rectangle" &&
                               points.size() == 4 &&
                               std::abs(shape["score"].toDouble() -
                                        scores[i].toDouble()) < 1e-6,
                       "UPN retains frozen object labels, scores and order"))
                return 1;
            for (int j = 0; j < 4; ++j) {
                const auto xy = points[j].toArray();
                const double x =
                        std::clamp(box[j == 0 || j == 3 ? 0 : 2].toDouble(), 0.,
                                   double(rgba.width() - 1));
                const double y = std::clamp(box[j < 2 ? 1 : 3].toDouble(), 0.,
                                            double(rgba.height() - 1));
                if (!check(xy.size() == 2 && xy[0].toDouble() == x &&
                                   xy[1].toDouble() == y,
                           "UPN final integer corners match the independent "
                           "oracle"))
                    return 1;
            }
        }
    }
    return 0;
}

int runGeCo(QMainWindow* window,
            const QTemporaryDir& work,
            const QJsonObject& fixture) {
    if (!check(selectModel(window, "GeCo SAM-HQ ViT-H",
                           "geco-sam-hq-vit-h-source-f32.gguf"),
               "Select the pinned native GeCo catalog entry"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    if (!check(backend && backend->findData("cuda") >= 0,
               "GeCo plugin acceptance requires CUDA"))
        return 1;
    backend->setCurrentIndex(backend->findData("cuda"));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    auto* canvas = static_cast<AnnotationCanvas*>(findCanvas(window));
    const auto button = [window](const char* name) {
        return window->findChild<QPushButton*>(
                QStringLiteral("AnnotationRemote_") + QLatin1String(name));
    };
    if (!check(canvas && button("button_add_rect") &&
                       !button("button_add_rect")->isHidden() &&
                       !button("button_clear")->isHidden() &&
                       !button("button_finish_object")->isHidden() &&
                       button("button_add_point")->isHidden() &&
                       button("button_remove_point")->isHidden(),
               "GeCo exposes exemplar, clear and finish controls"))
        return 1;
    const QString image = work.filePath("geco.png");
    QImage rgba(fixture["image"].toString());
    if (!check(!rgba.isNull() && rgba.convertToFormat(QImage::Format_RGBA8888)
                                         .save(image),
               "Stage a real RGBA image for GeCo"))
        return 1;
    const QJsonObject manual{
            {"label", "manual"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{10, 10}, QJsonArray{100, 100}}},
            {"flags", QJsonObject{{"reviewed", true}}}};
    QFile sidecar(work.filePath("geco.json"));
    if (!sidecar.open(QIODevice::WriteOnly)) return 1;
    const auto bytes =
            QJsonDocument(
                    QJsonObject{{"version", "4.1.3"},
                                {"imagePath", "geco.png"},
                                {"imageData", QJsonValue::Null},
                                {"flags", QJsonObject{{"reviewed", true}}},
                                {"shapes", QJsonArray{manual}}})
                    .toJson();
    if (sidecar.write(bytes) != bytes.size()) return 1;
    sidecar.close();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    QApplication::processEvents();
    canvas->repaint();
    const auto widgetPoint = [&](double x, double y) {
        return QPointF(canvas->width() / 2.0, canvas->height() / 2.0) +
               QPointF(x - rgba.width() / 2.0, y - rgba.height() / 2.0) *
                       canvas->zoomFactor();
    };
    const auto prompts = fixture["prompts"].toArray();
    if (!check(prompts.size() == 3, "Independent three-exemplar fixture"))
        return 1;
    for (int i = -1; i < prompts.size(); ++i) {
        const int promptIndex = std::max(0, i);
        button("button_add_rect")->click();
        auto* status = window->findChild<QLabel*>("AnnotationStatus");
        if (!status) return 1;
        status->setText("<running>");
        const auto box = prompts[promptIndex].toArray();
        const auto first = widgetPoint(box[0].toDouble(), box[1].toDouble());
        const auto last = widgetPoint(box[2].toDouble(), box[3].toDouble());
        QMouseEvent press(QEvent::MouseButtonPress, first,
                          canvas->mapToGlobal(first.toPoint()), Qt::LeftButton,
                          Qt::LeftButton, Qt::NoModifier);
        QMouseEvent move(QEvent::MouseMove, last,
                         canvas->mapToGlobal(last.toPoint()), Qt::NoButton,
                         Qt::LeftButton, Qt::NoModifier);
        QMouseEvent release(QEvent::MouseButtonRelease, last,
                            canvas->mapToGlobal(last.toPoint()), Qt::LeftButton,
                            Qt::NoButton, Qt::NoModifier);
        QApplication::sendEvent(canvas, &press);
        QApplication::sendEvent(canvas, &move);
        QApplication::sendEvent(canvas, &release);
        QString text;
        if (!check(waitForInference(window, &text, nullptr) &&
                           canvas->promptMarks().size() == promptIndex + 1,
                   "Every drag appends an exemplar and runs native counting"))
            return 1;
        const auto& mark = canvas->promptMarks().last();
        const auto actual = QRectF(mark.points[0], mark.points[2]).normalized();
        if (!check(std::abs(actual.left() - box[0].toDouble()) < 1e-4 &&
                           std::abs(actual.top() - box[1].toDouble()) < 1e-4 &&
                           std::abs(actual.right() - box[2].toDouble()) <
                                   1e-4 &&
                           std::abs(actual.bottom() - box[3].toDouble()) < 1e-4,
                   "Canvas retains exact source-pixel exemplar coordinates"))
            return 1;
        if (i < 0) {
            button("button_clear")->click();
            QApplication::processEvents();
            if (!check(canvas->promptMarks().isEmpty() &&
                               canvas->shapes().size() == 1 &&
                               canvas->shapes().first().label == "manual",
                       "Clear discards pending counts and exemplars while "
                       "retaining manual annotations"))
                return 1;
        }
    }
    const auto expected = fixture["boxes"].toArray();
    int count = 0;
    bool manualRetained = false;
    for (const auto& shape : canvas->shapes()) {
        if (shape.label == "manual") manualRetained = true;
        if (shape.label != "AUTOLABEL_OBJECT") continue;
        if (!check(count < expected.size() && shape.type == "rectangle" &&
                           shape.points.size() == 4,
                   "GeCo returns typed pending rectangles"))
            return 1;
        const auto box = expected[count++].toArray();
        for (int j = 0; j < 4; ++j) {
            const double x = std::max(
                    0., std::min(double(rgba.width() - 1),
                                 box[j == 0 || j == 3 ? 0 : 2].toDouble()));
            const double y =
                    std::max(0., std::min(double(rgba.height() - 1),
                                          box[j < 2 ? 1 : 3].toDouble()));
            if (!check(std::abs(shape.points[j].x() - x) <= .01 &&
                               std::abs(shape.points[j].y() - y) <= .01,
                       "Frozen GeCo NMS order and final geometry match"))
                return 1;
        }
    }
    if (!check(manualRetained && count == expected.size() && count > 0,
               "GeCo preserves manual annotations and exact count"))
        return 1;
    const QString capture = fixture["capture"].toString();
    if (!capture.isEmpty() &&
        !check(window->grab().save(capture),
               "Capture GeCo annotations to the fixture path"))
        return 1;
    if (!check(finishPendingObject(window),
               "Finish pending GeCo counting object"))
        return 1;
    const auto saved = readJson(work.filePath("geco.json"));
    if (!check(saved["flags"].toObject()["reviewed"].toBool() &&
                       saved["shapes"].toArray().size() == count + 1 &&
                       canvas->promptMarks().isEmpty(),
               "Finish persists counting rectangles, metadata and clears "
               "prompts"))
        return 1;
    button("button_clear")->click();
    if (!check(canvas->promptMarks().isEmpty() &&
                       canvas->shapes().size() == count + 1,
               "Clear retains committed manual and counting annotations"))
        return 1;
    return 0;
}

int runInternImage(QMainWindow* window,
                   const QTemporaryDir& work,
                   const QJsonObject& manifest) {
    const char* filename = "internimage_l_22kto1k_384-source-f32.gguf";
    const auto* entry = aicore_dfine_model_by_filename(filename);
    if (!check(entry && !entry->download_url &&
                       aicore_dfine_model_is_classification(filename),
               "Exact local InternImage classification catalog"))
        return 1;
    const QString weights = catalogWeight(
            filename, aicore_dfine_model_cache_dir, aicore_dfine_free_buffer);
    if (!check(QFileInfo(weights).isReadable() &&
                       QFileInfo(weights).canonicalFilePath() ==
                               QFileInfo(manifest["weights"]
                                                 .toObject()[filename]
                                                 .toString())
                                       .canonicalFilePath(),
               "Exact InternImage weights in the shared cache"))
        return 1;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, QString::fromUtf8(entry->display_name),
                           QString::fromUtf8(filename)),
               "Select catalog-driven InternImage classification"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    const int cuda = backend ? backend->findData("cuda") : -1;
    if (!check(cuda >= 0, "Explicit CUDA0 is available")) return 1;
    backend->setCurrentIndex(cuda);
    bool exact = true;
    for (const auto& value : manifest["cases"].toArray()) {
        const auto test = value.toObject();
        const QString name = test["name"].toString();
        const QString image = work.filePath(name + ".png");
        const QString sidecar = work.filePath(name + ".json");
        QImage rgba(test["image_path"].toString());
        rgba = rgba.convertToFormat(QImage::Format_RGBA8888);
        if (!check(!rgba.isNull() && rgba.save(image),
                   "Stage lossless RGBA independent reference"))
            return 1;
        QJsonObject manual;
        manual.insert(QStringLiteral("label"), QStringLiteral("manual"));
        manual.insert(QStringLiteral("shape_type"),
                      QStringLiteral("rectangle"));
        manual.insert(QStringLiteral("points"),
                      QJsonArray{QJsonArray{10, 10}, QJsonArray{100, 100}});
        manual.insert(QStringLiteral("flags"), QJsonObject{});
        manual.insert(QStringLiteral("fixture_extra"), 17);
        QFile seed(sidecar);
        if (!seed.open(QIODevice::WriteOnly)) return 1;
        QJsonObject seedRoot;
        seedRoot.insert(QStringLiteral("version"), QStringLiteral("4.1.3"));
        seedRoot.insert(QStringLiteral("imagePath"),
                        QJsonValue(name + QStringLiteral(".png")));
        seedRoot.insert(QStringLiteral("imageData"), QJsonValue::Null);
        QJsonObject originalFlags;
        originalFlags.insert(QStringLiteral("old_manual_flag"), true);
        seedRoot.insert(QStringLiteral("flags"), originalFlags);
        seedRoot.insert(QStringLiteral("shapes"), QJsonArray{manual});
        seedRoot.insert(QStringLiteral("fixture_extra"),
                        QStringLiteral("preserved"));
        seed.write(QJsonDocument(seedRoot).toJson());
        seed.close();
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        QString status;
        if (!check(runAndWait(window, &status, nullptr),
                   "Run loaded-plugin InternImage on CUDA0"))
            return 1;
        const auto saved = readJson(sidecar);
        const auto shapes = saved["shapes"].toArray();
        const auto flags = saved["flags"].toObject();
        exact &=
                check(flags == test["flags"].toObject() && flags.size() == 1000,
                      "Exact frozen one-hot image flags");
        exact &= check(shapes.size() == 1 &&
                               shapes[0].toObject()["label"] == "manual" &&
                               shapes[0].toObject()["fixture_extra"] == 17 &&
                               saved["fixture_extra"] == "preserved",
                       "replace=false preserves manual shape and metadata");
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(sidecar).value("flags") ==
                                   QJsonValue(flags) &&
                           readJson(sidecar).value("shapes") ==
                                   QJsonValue(shapes),
                   "Repeat classification is deterministic without new shapes"))
            return 1;
        const QString capture =
                manifest["capture_dir"].toString() + "/" + name + ".json";
        QFile::remove(capture);
        if (!check(QFile::copy(sidecar, capture), "Retain plugin sidecar"))
            return 1;
    }
    return exact ? 0 : 1;
}

int runDwpose(QMainWindow* window,
              const QTemporaryDir& work,
              const QJsonObject& manifest,
              bool rtmo = false,
              bool lane = false) {
    const QString filename = lane   ? "clrnet_tusimple_r18-source-f32.gguf"
                             : rtmo ? "rtmdet_m_coco_person-source-f32.gguf"
                                    : "yolox_l-source-f32.gguf";
    const auto* entry =
            aicore_dfine_model_by_filename(filename.toUtf8().constData());
    const auto* pipeline = aicore_dfine_pose_pipeline_by_detector(
            filename.toUtf8().constData());
    if (!check(entry && (lane || pipeline) && !entry->download_url,
               "Exact unpublished whole-body pipeline catalog"))
        return 1;
    const auto weights = manifest["weights"].toObject();
    const std::vector<const char*> stages =
            lane ? std::vector<const char*>{entry->filename}
                 : std::vector<const char*>{pipeline->detector_filename,
                                            pipeline->pose_filename};
    for (const char* model : stages) {
        const QString path = catalogWeight(model, aicore_dfine_model_cache_dir,
                                           aicore_dfine_free_buffer);
        if (!check(QFileInfo(path).isReadable() &&
                           QFileInfo(path).canonicalFilePath() ==
                                   QFileInfo(weights[QString::fromUtf8(model)]
                                                     .toString())
                                           .canonicalFilePath(),
                   "Both exact pose weights are present in the shared cache"))
            return 1;
    }
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, QString::fromUtf8(entry->display_name),
                           filename),
               "Select the catalog-driven YOLOX-L + DWPose family"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    // The shared registry names device zero "cuda", subsequent devices
    // "cuda:1", etc. This is an explicit first-device selection, not auto.
    const int cuda = backend ? backend->findData("cuda") : -1;
    if (!check(cuda >= 0, "Explicit CUDA0 is available in the loaded plugin"))
        return 1;
    backend->setCurrentIndex(cuda);
    bool exact = true;
    for (const auto& value : manifest["cases"].toArray()) {
        const auto test = value.toObject();
        const QString image = work.filePath(test["name"].toString() + ".png");
        if (!check(QFile::copy(test["image_path"].toString(), image),
                   "Stage lossless independent ORT image"))
            return 1;
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        QString status;
        if (!check(runAndWait(window, &status, nullptr),
                   "Run real whole-body plugin inference"))
            return 1;
        const QString sidecar = QFileInfo(image).absolutePath() + "/" +
                                QFileInfo(image).completeBaseName() + ".json";
        const QString capture = manifest["capture_dir"].toString() + "/" +
                                test["name"].toString() + ".json";
        QFile::remove(capture);
        if (!check(QFile::copy(sidecar, capture),
                   "Retain loaded-plugin annotation receipt"))
            return 1;
        const auto shapes = readJson(sidecar)["shapes"].toArray();
        const auto expected = test["shapes"].toArray();
        exact &= check(
                shapes.size() == expected.size(),
                "Exact visible point count, including zero-person negative");
        for (int i = 0; i < std::min(shapes.size(), expected.size()); ++i) {
            const auto a = shapes[i].toObject(), b = expected[i].toObject();
            const auto ap = a["points"].toArray(), bp = b["points"].toArray();
            if (lane)
                exact &= check(a["flags"] == b["flags"] && !a.contains("score"),
                               "Frozen lane flags and absent shape score");
            exact &= check(
                    a["shape_type"] == b["shape_type"] &&
                            a["label"] == b["label"] &&
                            a["group_id"] == b["group_id"] &&
                            ap.size() == bp.size() &&
                            (!b.contains("score") ||
                             std::abs(a["score"].toDouble() -
                                      b["score"].toDouble()) <= 1e-3),
                    "Numeric label, ordered person group and source score");
            for (int p = 0; p < std::min(ap.size(), bp.size()); ++p)
                for (int axis = 0; axis < 2; ++axis)
                    exact &= check(
                            std::abs(ap[p].toArray()[axis].toDouble() -
                                     bp[p].toArray()[axis].toDouble()) <= .01,
                            "Whole-body source point geometry");
        }
        if (!check(runAndWait(window, &status, nullptr) &&
                           readJson(sidecar)["shapes"].toArray() == shapes,
                   "Repeated plugin run is deterministic"))
            return 1;
    }
    return exact ? 0 : 1;
}

int runClassSelection(QMainWindow* window,
                      const QTemporaryDir& work,
                      const QStringList& inputs,
                      const QString& filename,
                      const QString& capture) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary class-filter data root"))
        return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const bool rfdetr = filename.startsWith("rfdetr-");
    const auto* rf = rfdetr ? aicore_rfdetr_model_by_filename(
                                      filename.toUtf8().constData())
                            : nullptr;
    const auto* df = rfdetr ? nullptr
                            : aicore_dfine_model_by_filename(
                                      filename.toUtf8().constData());
    if (!check(rf || df, "Class-filter model belongs to the public catalog"))
        return 1;
    const QString weights =
            rfdetr ? catalogWeight(filename.toUtf8().constData(),
                                   aicore_rfdetr_model_cache_dir,
                                   aicore_rfdetr_free_buffer)
                   : catalogWeight(filename.toUtf8().constData(),
                                   aicore_dfine_model_cache_dir,
                                   aicore_dfine_free_buffer);
    QDir().mkpath(QFileInfo(weights).absolutePath());
    const QString image = work.filePath("classes.png");
    const QString sidecar = work.filePath("classes.json");
    const QImage decoded(inputs[1]);
    if (!check(stageModel(inputs[0], weights) && decoded.save(image),
               "Stage exact weights and lossless input for class selection"))
        return 1;
    if (!capture.isEmpty() &&
        !check(decoded.save(capture + ".png"), "Retain the exact GUI input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window,
                           rfdetr ? filename.left(filename.lastIndexOf('-'))
                                  : QString::fromUtf8(df->display_name),
                           filename),
               "Select the exact class-filter model"))
        return 1;
    auto* classes = window->findChild<QPushButton*>("AnnotationClassesFilter");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(classes && !classes->isHidden() && replace &&
                       !replace->isHidden() && !replace->isChecked(),
               "Source detector exposes Classes and defaults to replacement"))
        return 1;
    QString status;
    if (!check(runAndWait(window, &status, nullptr),
               "Run the unfiltered source detector"))
        return 1;
    const auto baseline = readJson(sidecar)["shapes"].toArray();
    if (!check(!baseline.isEmpty(), "The real detector returns source objects"))
        return 1;
    if (filename.contains("seg")) {
        for (const auto& value : baseline) {
            const auto shape = value.toObject();
            const auto points = shape["points"].toArray();
            if (!check(shape["shape_type"] == "polygon" && points.size() >= 3 &&
                               points.first() == points.last(),
                       "Segmentation retains masks2segments contour closure"))
                return 1;
        }
    }
    const auto geometry = [](QJsonObject shape) {
        return QJsonObject{{"label", shape["label"]},
                           {"score", shape["score"]},
                           {"shape_type", shape["shape_type"]},
                           {"points", shape["points"]}};
    };
    QStringList previous;
    for (const QString& name :
         {QString("bus"), QString("person"), QString("airplane"), QString()}) {
        const QStringList selected =
                name.isEmpty() ? QStringList{} : QStringList{name};
        if (!check(selectClassFilter(window, selected, previous) &&
                           runAndWait(window, &status, nullptr),
                   "Change and clear source classes on the reused context"))
            return 1;
        QJsonArray expected, actual;
        for (const auto& value : baseline)
            if (name.isEmpty() || value.toObject()["label"] == name)
                expected.append(geometry(value.toObject()));
        const auto document = readJson(sidecar);
        for (const auto& value : document["shapes"].toArray())
            actual.append(geometry(value.toObject()));
        if (!check(actual == expected,
                   "Class selection preserves exact ordered source geometry "
                   "and scores, including empty results"))
            return 1;
        if (!capture.isEmpty()) {
            QFile file(capture + "." +
                       (name.isEmpty() ? QString("all") : name) + ".json");
            const auto bytes = QJsonDocument(document).toJson();
            if (!check(file.open(QIODevice::WriteOnly) &&
                               file.write(bytes) == bytes.size(),
                       "Retain selected-class results for original readback"))
                return 1;
        }
        previous = selected;
    }
    return 0;
}

int runDfineAnnotation(QMainWindow* window,
                       const QTemporaryDir& work,
                       const QStringList& inputs,
                       const QString& family = "dfine_seg_n_coco",
                       const QString& capture = {}) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary D-FINE data root")) return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const bool damo = family.startsWith("damo_yolo_");
    const bool yolox = family == "yolox_s";
    const bool nas = family.startsWith("yolo_nas_");
    const bool rio = family.startsWith("rio_detr_");
    const bool paddle = family == "rtdetr_r50";
    const bool ultralytics = family.startsWith("rtdetr_") && !paddle;
    const bool rtdetr = damo || yolox || nas || rio || ultralytics || paddle ||
                        family.startsWith("rtdetrv2") ||
                        family.startsWith("deimv2");
    const QString filename = family + (rtdetr ? "-source-f32.gguf" : ".gguf");
    const auto* entry =
            aicore_dfine_model_by_filename(filename.toUtf8().constData());
    if (!check(entry, "D-FINE executor catalog entry exists")) return 1;
    const QString weights = catalogWeight(filename.toUtf8().constData(),
                                          aicore_dfine_model_cache_dir,
                                          aicore_dfine_free_buffer);
    QDir().mkpath(QFileInfo(weights).absolutePath());
    const QString image = work.filePath("dfine-seg.jpg");
    const QString sidecar = work.filePath("dfine-seg.json");
    if (!check(stageModel(inputs[0], weights) && QFile::copy(inputs[1], image),
               "Stage the exact D-FINE-seg model and real image"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (!check(selectModel(window, QString::fromUtf8(entry->display_name),
                           filename),
               "D-FINE segmentation has its own catalog family"))
        return 1;
    auto* output = window->findChild<QComboBox*>("AnnotationGroundingOutput");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* fineness = window->findChild<QSlider*>("AnnotationMaskFineness");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (rtdetr) {
        auto* confidence =
                window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
        if (!check(output && output->isHidden() && iou &&
                           ((damo || yolox || nas || ultralytics)
                                    ? !iou->isHidden() &&
                                              qAbs(iou->value() - .45) < 1e-6
                                    : iou->isHidden()) &&
                           fineness && fineness->isHidden() && replace &&
                           !replace->isHidden() && !replace->isChecked() &&
                           confidence &&
                           qAbs(confidence->value() -
                                entry->confidence_threshold) < 1e-6,
                   "Native detector controls retain the source confidence, IoU "
                   "and replace membership"))
            return 1;
        QString status;
        if (!check(runAndWait(window, &status, nullptr) &&
                           status.contains("annotations on"),
                   "Run native RT-DETRv2 from its catalog selection"))
            return 1;
        const auto document = readJson(sidecar);
        const auto boxes = document["shapes"].toArray();
        const QStringList variants{"rtdetrv2s",
                                   "rtdetrv2m",
                                   "rtdetrv2m7x",
                                   "rtdetrv2l",
                                   "rtdetrv2x",
                                   "deimv2_hgnetv2_n_coco",
                                   "deimv2_dinov3_s_coco",
                                   "deimv2_dinov3_m_coco",
                                   "damo_yolo_t",
                                   "damo_yolo_s",
                                   "damo_yolo_m",
                                   "damo_yolo_l",
                                   "rtdetr_l",
                                   "rtdetr_x",
                                   "rtdetr_r50",
                                   "yolox_s",
                                   "yolo_nas_s",
                                   "yolo_nas_m",
                                   "yolo_nas_l",
                                   "rio_detr_n_dota_1_ss",
                                   "rio_detr_l_diorr"};
        const int counts[] = {8, 9, 6, 5, 5, 5, 6, 5, 9,   7,  6,
                              9, 5, 7, 5, 5, 6, 6, 6, 300, 299};
        const int variant = variants.indexOf(family);
        if (!check(variant >= 0 && boxes.size() == counts[variant],
                   "RT-DETRv2 retains the pinned source count"))
            return 1;
        for (const auto& value : boxes) {
            const auto shape = value.toObject();
            if (!check(shape["shape_type"] ==
                                       (rio ? "rotation" : "rectangle") &&
                               shape["points"].toArray().size() == 4 &&
                               !shape["label"].toString().isEmpty() &&
                               (!rio || (shape["direction"].isDouble() &&
                                         shape["direction"].toDouble() >= 0 &&
                                         shape["direction"].toDouble() <
                                                 6.2831853072)) &&
                               shape["score"].toDouble() >=
                                       entry->confidence_threshold,
                       "RT-DETRv2 saves scored source rectangles"))
                return 1;
        }
        QFile saved(capture);
        const auto bytes = QJsonDocument(document).toJson();
        if (!check(saved.open(QIODevice::WriteOnly) &&
                           saved.write(bytes) == bytes.size(),
                   "Retain native detector sidecar for source numeric "
                   "readback"))
            return 1;
        saved.close();
        {
            if (damo || yolox || nas) {
                confidence->setValue(.01);
                if (!check(runAndWait(window, &status, nullptr),
                           "Run the source low-threshold detector workflow"))
                    return 1;
                const auto low = readJson(sidecar);
                const int expected[] = {547, 588, 524, 493};
                const int nasExpected[] = {396, 375, 303};
                if (!check(low["shapes"].toArray().size() ==
                                   (yolox ? 19
                                    : nas ? nasExpected[variant - 16]
                                          : expected[variant - 8]),
                           "The detector retains the complete source "
                           "low-threshold count"))
                    return 1;
                QFile lowSaved(capture + ".low.json");
                const auto lowBytes = QJsonDocument(low).toJson();
                if (!check(lowSaved.open(QIODevice::WriteOnly) &&
                                   lowSaved.write(lowBytes) == lowBytes.size(),
                           "Retain the uncapped detector low-threshold "
                           "sidecar"))
                    return 1;
            }
            auto* classes =
                    window->findChild<QPushButton*>("AnnotationClassesFilter");
            if (!check(classes && !classes->isHidden(),
                       "The detector exposes the source class filter"))
                return 1;

            confidence->setValue(entry->confidence_threshold);
            const QString selectedClass =
                    rio ? boxes.first().toObject()["label"].toString()
                        : QStringLiteral("bus");
            if (!check(selectClassFilter(window, {selectedClass}) &&
                               runAndWait(window, &status, nullptr),
                       "Run the detector with the source class filter"))
                return 1;
            const auto filtered = readJson(sidecar)["shapes"].toArray();
            if (!check(!filtered.isEmpty(),
                       "The selected source bus class is detected"))
                return 1;
            for (const auto& shape : filtered)
                if (!check(shape.toObject()["label"] == selectedClass,
                           "The detector excludes other classes"))
                    return 1;
            replace->click();
            if (!check(runAndWait(window, &status, nullptr) &&
                               readJson(sidecar)["shapes"].toArray().size() ==
                                       2 * filtered.size(),
                       "Preserve appends the source filtered detections"))
                return 1;
            replace->click();
            if (!check(selectClassFilter(window, {}, {selectedClass}) &&
                               runAndWait(window, &status, nullptr) &&
                               readJson(sidecar)["shapes"].toArray().size() ==
                                       counts[variant],
                       "Clearing class selection restores all source "
                       "classes"))
                return 1;
        }
        return 0;
    }
    if (!check(output && !output->isHidden() && output->count() == 2 &&
                       output->currentData() == "polygon" && iou &&
                       !iou->isHidden() && iou->value() == 0.7 && fineness &&
                       !fineness->isHidden() && fineness->value() == 10 &&
                       replace && !replace->isHidden() && !replace->isChecked(),
               "Source polygon/rectangle, IoU, fineness and Replace controls"))
        return 1;
    QString status;
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains("annotations on"),
               "Run real D-FINE segmentation"))
        return 1;
    const auto polygons = readJson(sidecar)["shapes"].toArray();
    if (!check(polygons.size() == 5, "D-FINE source count is retained"))
        return 1;
    for (const auto& value : polygons) {
        const auto shape = value.toObject();
        const auto points = shape["points"].toArray();
        if (!check(shape["shape_type"] == "polygon" && points.size() >= 3 &&
                           points.first() == points.last() &&
                           shape["score"].toDouble() >= 0.5,
                   "D-FINE saves scored polygons closed by masks2segments"))
            return 1;
    }
    replace->click();
    output->setCurrentIndex(output->findData("rectangle"));
    iou->setValue(0.6);
    fineness->setValue(100);
    if (!check(runAndWait(window, &status, nullptr),
               "Run rectangle output while preserving polygons"))
        return 1;
    const auto combined = readJson(sidecar)["shapes"].toArray();
    if (!check(combined.size() == 10, "Preserve mode appends five rectangles"))
        return 1;
    for (int i = 0; i < 5; ++i)
        if (!check(combined[i] == polygons[i] &&
                           combined[i + 5].toObject()["shape_type"] ==
                                   "rectangle",
                   "Existing polygons remain unchanged"))
            return 1;
    if (!check(selectModel(window, "D-FINE-S (COCO-80)",
                           "dfine_s_obj2coco.gguf") &&
                       output->isHidden() && iou->isHidden() &&
                       fineness->isHidden() && !replace->isHidden() &&
                       replace->isChecked() &&
                       replace->text() == "Replace (Off)",
               "Detection retains NMS-free controls and the user's source "
               "preserve selection"))
        return 1;
    return 0;
}

int runFlorence(QMainWindow* window,
                const QTemporaryDir& work,
                const QString& weights,
                const QString& imageSource) {
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary Florence data root")) return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString image = work.filePath("bus.jpg");
    const QString sidecar = work.filePath("bus.json");
    if (!check(QFile::copy(imageSource, image), "Copy the real Florence input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    const QString filename = "florence2-large-ft-f16.gguf";
    if (!check(selectModel(window, "Florence-2-large-ft", filename),
               "Florence local preset and CPU backend are selectable"))
        return 1;
    auto* tasks = window->findChild<QComboBox*>("Florence2Task");
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* objects = window->findChild<QListWidget*>("AnnotationObjects");
    auto* run = window->findChild<QPushButton*>("AnnotationRunModel");
    auto* statusLabel = window->findChild<QLabel*>("AnnotationStatus");
    if (!check(tasks && text && objects && run && statusLabel &&
                       tasks->count() == aicore_vision_language_task_count(),
               "The workspace consumes the public task catalog"))
        return 1;
    const auto selectTask = [&](const QString& id) {
        const int index = tasks->findData(id);
        if (index < 0) return false;
        tasks->setCurrentIndex(index);
        return true;
    };
    QString status;
    const QString directory = localRoot.filePath("extract/florence2_models");
    QDir().mkpath(directory);
    if (!check(stageModel(weights, directory + "/" + filename),
               "Stage converted Florence weights without changing the cache"))
        return 1;
    if (!check(selectTask("od") && !text->isEnabled() &&
                       runAndWait(window, &status, nullptr) &&
                       status.contains("regions") && run->isEnabled(),
               "Florence detection finishes through the real Run button"))
        return 1;
    const QJsonArray detected = readJson(sidecar)["shapes"].toArray();
    if (!check(!detected.isEmpty() && objects->count() == detected.size(),
               "Detected objects reach the canvas and the saved sidecar"))
        return 1;
    for (const auto& value : detected)
        if (!check(value.toObject()["shape_type"] == "rectangle" &&
                           value.toObject()["group_id"].isNull(),
                   "Detection keeps upstream rectangle and null group "
                   "semantics"))
            return 1;
    objects->setCurrentRow(0);
    const QJsonValue originalPoints = detected[0].toObject()["points"];
    if (!check(selectTask("region_to_cat") &&
                       runAndWait(window, &status, nullptr) &&
                       status.contains("regions"),
               "A selected rectangle supplies region conditioning"))
        return 1;
    const auto classified = readJson(sidecar)["shapes"].toArray();
    if (!check(classified.size() == 1 &&
                       !classified[0].toObject()["label"].toString().isEmpty(),
               "Region classification replaces the generated object set"))
        return 1;
    // Upstream converts region coordinates to integer pixels before saving.
    const auto classifiedPoints = classified[0].toObject()["points"].toArray();
    const auto detectedPoints = originalPoints.toArray();
    if (!check(classifiedPoints.size() == detectedPoints.size(),
               "Region classification retains the selected rectangle"))
        return 1;
    for (int i = 0; i < detectedPoints.size(); ++i)
        for (int axis = 0; axis < 2; ++axis)
            if (!check(classifiedPoints[i].toArray()[axis].toDouble() ==
                               int(detectedPoints[i]
                                           .toArray()[axis]
                                           .toDouble()),
                       "Region classification preserves integer input pixels"))
                return 1;
    if (!check(selectTask("caption") && runAndWait(window, &status, nullptr),
               "Caption inference completes without object outputs"))
        return 1;
    const auto captioned = readJson(sidecar);
    if (!check(!captioned["description"].toString().isEmpty() &&
                       captioned["shapes"].toArray().isEmpty() &&
                       objects->count() == 0,
               "Caption replaces objects and saves the image description"))
        return 1;
    if (!check(selectTask("ovd") && text->isEnabled(),
               "Only text-conditioned tasks enable the prompt editor"))
        return 1;
    text->clear();
    if (!check(runAndWait(window, &status, nullptr) &&
                       !status.contains("regions") &&
                       readJson(sidecar) == captioned,
               "An empty required prompt cannot change annotations"))
        return 1;
    text->setText("bus");
    run->click();
    if (!check(statusLabel->text().startsWith("Running"),
               "Inference is submitted before changing the task"))
        return 1;
    selectTask("caption");
    if (!check(waitFor(
                       [&]() {
                           return statusLabel->text().contains("changed");
                       },
                       600000) &&
                       readJson(sidecar) == captioned,
               "Changing the task discards the pending result before saving"))
        return 1;
    std::fprintf(stderr,
                 "Florence Run: catalog/detection/region/caption/"
                 "replace/save/required-prompt/stale-result PASS\n");
    return 0;
}

int runAttribute(QMainWindow* window,
                 const QTemporaryDir& work,
                 const QString& device,
                 const QString& personWeights,
                 const QString& vehicleWeights,
                 const QString& imageSource) {
    // Stage the catalog models only inside a temporary data root; the shared
    // model cache must not be modified. All inputs (converted PULC weights,
    // the ObjectsDetection bus.jpg image) were resolved from the AICore
    // catalog cache and the shared test-data repository by the caller
    // BEFORE this temporary data root takes over, and are passed in
    // explicitly (no environment injection).
    QTemporaryDir localRoot;
    if (!check(localRoot.isValid(), "Temporary attribute data root")) return 1;
    qputenv("CLOUDVIEWER_DATA_ROOT", localRoot.path().toUtf8());
    const QString image = work.filePath("bus.jpg");
    const QString sidecar = work.filePath("bus.json");
    const QString other = work.filePath("other.jpg");
    if (!check(QFile::copy(imageSource, image) && QFile::copy(image, other),
               "Copy the real attribute input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    const auto* person = aicore_attribute_preset_at(0);
    const auto* vehicle = aicore_attribute_preset_at(1);
    if (!check(person && vehicle &&
                       QByteArray(person->filename) == "pulc-person-f32.gguf" &&
                       QByteArray(vehicle->filename) ==
                               "pulc-vehicle-f32.gguf" &&
                       person->download_url && vehicle->download_url,
               "Published person and vehicle models own their presets"))
        return 1;
    const QString personFamily = QString::fromUtf8(person->display_name);
    const QString vehicleFamily = QString::fromUtf8(vehicle->display_name);
    if (!check(selectModel(window, personFamily, "pulc-person-f32.gguf"),
               "The public person preset must appear in the picker"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    int deviceIndex = -1;
    for (int i = 0; backend && i < backend->count(); ++i)
        if (backend->itemData(i).toString().contains(device,
                                                     Qt::CaseInsensitive)) {
            deviceIndex = i;
            break;
        }
    if (!check(deviceIndex >= 0, "Real attribute backend enumeration"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    QString status;
    const QString directory = localRoot.path() + "/extract/attribute_models";
    QDir().mkpath(directory);
    if (!check(stageModel(personWeights, directory + "/pulc-person-f32.gguf") &&
                       stageModel(vehicleWeights,
                                  directory + "/pulc-vehicle-f32.gguf"),
               "Stage the real local weights from the AICore catalog cache"))
        return 1;
    auto* run = window->findChild<QPushButton*>("AnnotationRunModel");
    bool ignoresConfidence = false;
    for (auto* spin : window->findChildren<QDoubleSpinBox*>())
        ignoresConfidence |= !spin->isEnabled() &&
                             spin->toolTip().contains("built-in thresholds");
    if (!check(run && ignoresConfidence,
               "Attributes use the task thresholds and must not misuse "
               "detection confidence"))
        return 1;
    for (const QString& family :
         {QStringLiteral("person"), QStringLiteral("vehicle"),
          QStringLiteral("person")}) {
        if (!check(selectModel(
                           window,
                           family == "person" ? personFamily : vehicleFamily,
                           "pulc-" + family + "-f32.gguf"),
                   "Switch the attribute model"))
            return 1;
        backend->setCurrentIndex(deviceIndex);
        if (!check(runAndWait(window, &status, nullptr) && run->isEnabled() &&
                           status.contains(device, Qt::CaseInsensitive),
                   "The attribute run completes and releases the UI"))
            return 1;
        const auto document = readJson(sidecar);
        const auto shapes = document["shapes"].toArray();
        const auto shape =
                shapes.isEmpty() ? QJsonObject{} : shapes[0].toObject();
        const auto attributes = shape["attributes"].toObject();
        if (!check(shapes.size() == 1 && shape["label"] == family &&
                           shape["shape_type"] == "rectangle" &&
                           attributes.size() == (family == "person" ? 21 : 2) &&
                           (family == "person"
                                    ? attributes["Gender"] == "Male" &&
                                              attributes["Direction"] == "Back"
                                    : attributes["Color"] == "white" &&
                                              attributes["Type"] == "truck") &&
                           document["tags"].toArray().isEmpty() &&
                           document["flags"].toObject().isEmpty(),
                   "Full-image attributes are saved and replace, and must not "
                   "become flags/tags or append boxes"))
            return 1;
    }
    const auto before = readJson(sidecar);
    QTimer::singleShot(0, window, [=]() {
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, other));
    });
    auto* statusLabel = window->findChild<QLabel*>("AnnotationStatus");
    // openImage updates the status first; wait for the real worker's stale
    // completion notice instead of treating load progress as completion.
    if (!check(runAndWait(window, &status, nullptr) && statusLabel &&
                       waitFor(
                               [&]() {
                                   return statusLabel->text().contains(
                                           "changed");
                               },
                               120000) &&
                       readJson(sidecar) == before &&
                       !QFileInfo::exists(work.filePath("other.json")),
               "A stale attribute result must not be written to the original "
               "or the new image"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    const auto beforeModelSwitch = readJson(sidecar);
    run->click();
    if (!check(statusLabel->text().startsWith("Running"),
               "Real attribute inference must already be submitted before "
               "switching models"))
        return 1;
    if (!check(selectModel(window, vehicleFamily, "pulc-vehicle-f32.gguf"),
               "Switch the attribute model during inference"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    if (!check(waitFor(
                       [&]() {
                           return statusLabel->text().contains("changed");
                       },
                       120000) &&
                       readJson(sidecar) == beforeModelSwitch,
               "The old model's result must not overwrite the current "
               "document"))
        return 1;
    if (!check(selectModel(window, personFamily, "pulc-person-f32.gguf"),
               "Restore the person model"))
        return 1;
    backend->setCurrentIndex(deviceIndex);

    QAction* autoRun = nullptr;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_run")
            autoRun = action;
    if (!check(autoRun, "Real Auto Run entry point")) return 1;
    // Auto Run is only enabled while the AI panel is open, and Qt6
    // QAction::trigger() honors the enabled state (Qt5 fired disabled
    // actions too), so toggle the panel on the way the user does.
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    QApplication::processEvents();
    const auto launchBatch = [&]() {
        bool selected = false;
        QTimer::singleShot(0, window, [&]() {
            auto* range =
                    window->findChild<QDialog*>("AnnotationBatchRangeDialog");
            auto* from =
                    range ? range->findChild<QSpinBox*>("AnnotationBatchFrom")
                          : nullptr;
            auto* to = range ? range->findChild<QSpinBox*>("AnnotationBatchTo")
                             : nullptr;
            if (!from || !to) return;
            from->setValue(1);
            to->setValue(2);
            selected = to->value() == 2;
            range->accept();
        });
        autoRun->trigger();
        return selected;
    };
    const auto beforeCancel = readJson(sidecar);
    if (!check(launchBatch() && statusLabel->text().startsWith("Running"),
               "The first image's real batch inference is submitted before "
               "cancelling"))
        return 1;
    auto* progress =
            window->findChild<QProgressDialog*>("AnnotationBatchProgress");
    auto* cancel = progress ? progress->findChild<QPushButton*>() : nullptr;
    if (!check(cancel, "Real batch cancel button")) return 1;
    cancel->click();
    if (!check(waitFor(
                       [&]() {
                           return statusLabel->text().contains("cancelled");
                       },
                       120000) &&
                       readJson(sidecar) == beforeCancel &&
                       !QFileInfo::exists(work.filePath("other.json")),
               "Cancelling discards the in-flight result and does not schedule "
               "the second image"))
        return 1;
    if (!check(launchBatch() &&
                       waitFor(
                               [&]() {
                                   return statusLabel->text().contains(
                                           "Auto Run completed (2 images)");
                               },
                               120000),
               "The full two-image batch can run again after cancelling"))
        return 1;
    for (const QString& name :
         {QStringLiteral("bus"), QStringLiteral("other")}) {
        const auto document = readJson(work.filePath(name + ".json"));
        const auto shapes = document["shapes"].toArray();
        if (!check(shapes.size() == 1 &&
                           shapes[0].toObject()["label"] == "person" &&
                           shapes[0].toObject()["attributes"]
                                           .toObject()
                                           .size() == 21 &&
                           document["imagePath"].toString() == name + ".jpg",
                   "Each image saves its own attributes and source identity "
                   "and must not append boxes"))
            return 1;
    }

    // The model file exists but is invalid: this must go through the real
    // worker error path, not a cache-missing precondition check.
    if (!check(selectModel(window, vehicleFamily, "pulc-vehicle-f32.gguf"),
               "Switch the context before the error test"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    if (!check(runAndWait(window, &status, nullptr),
               "Create the real vehicle context"))
        return 1;
    const auto beforeError = readJson(work.filePath("other.json"));
    const QString personPath = work.filePath("custom-person.gguf");
    if (!check(QFile::copy(personWeights, personPath) &&
                       importCustomModel(window, "pulc-person-f32.gguf",
                                         personPath),
               "Import the real person GGUF before injecting a worker error"))
        return 1;
    {
        QFile corrupt(personPath);
        if (!check(corrupt.open(QIODevice::WriteOnly),
                   "Create the temporary invalid model"))
            return 1;
        QByteArray invalid(64 * 1024, '\0');
        invalid.replace(0, 4, "GGUF");
        if (!check(corrupt.write(invalid) == invalid.size(),
                   "Keep the unpinned custom-file transport checks valid"))
            return 1;
    }
    backend->setCurrentIndex(deviceIndex);
    run->click();
    if (!check(statusLabel->text().startsWith("Running") &&
                       waitFor(
                               [&]() {
                                   return !statusLabel->text().startsWith(
                                           "Running");
                               },
                               120000) &&
                       !statusLabel->text().isEmpty() &&
                       !statusLabel->text().contains("attributes:") &&
                       readJson(work.filePath("other.json")) == beforeError,
               "A real model load failure releases the in-flight state and "
               "writes no document"))
        return 1;
    if (!check(QFile::remove(personPath) &&
                       QFile::copy(personWeights, personPath) &&
                       runAndWait(window, &status, nullptr) &&
                       status.contains("attributes:"),
               "Real attribute inference can recover after a worker error"))
        return 1;

    const auto beforeClose = readJson(work.filePath("other.json"));
    QPointer<QMainWindow> lifetime(window);
    run->click();
    if (!check(statusLabel->text().startsWith("Running"),
               "Real inference is submitted before teardown"))
        return 1;
    // Closing hides the workspace for reuse; the in-flight teardown
    // contract belongs to destruction, which waits for the worker and
    // discards the late result.
    window->close();
    QCoreApplication::processEvents();
    if (!check(!lifetime.isNull() && !window->isVisible() &&
                       readJson(work.filePath("other.json")) == beforeClose,
               "Closing during a run hides the workspace without saving"))
        return 1;
    delete window;
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    if (!check(lifetime.isNull() &&
                       readJson(work.filePath("other.json")) == beforeClose,
               "In-flight teardown waits for the worker to exit and must not "
               "save the late result"))
        return 1;
    std::fprintf(stdout,
                 "attribute %s: "
                 "picker/replace/attributes/save/switch/"
                 "source-stale/model-stale/batch-cancel/restart/worker-error/"
                 "inflight-teardown PASS\n",
                 device.toUtf8().constData());
    return 0;
}
}  // namespace

// WeVisOne-VL through the real workspace: catalog family in the picker,
// upstream task selector and prompt rules, then real detection, OCR and
// matting with the published 2b q8_0 set. Missing inputs fail: the caller
// resolved them from the AICore catalog cache before any override.
int runWeVisOne(QMainWindow* window,
                const QTemporaryDir& work,
                const QString& root,
                const QString& vlmWeights,
                const QString& device) {
    const QString fixture = root + "wevisone_vl_test_data/";
    const QString livingroom = work.filePath("livingroom.jpg");
    const QString seabreeze = work.filePath("seabreeze.jpg");
    if (!check(QFile::copy(fixture + "livingroom.jpg", livingroom) &&
                       QFile::copy(fixture + "seabreeze.jpg", seabreeze),
               "copy WeVisOne-VL fixtures"))
        return 1;
    // A reviewed sidecar with one manual shape: the model result must
    // replace it and send the image back to unchecked, like upstream.
    const QString sidecar = work.filePath("livingroom.json");
    {
        QFile manual(sidecar);
        const QJsonObject shape{
                {"label", "manual"},
                {"shape_type", "rectangle"},
                {"points", QJsonArray{QJsonArray{1, 1}, QJsonArray{10, 10}}}};
        if (!check(manual.open(QIODevice::WriteOnly) &&
                           manual.write(
                                   QJsonDocument(
                                           {{"imagePath", "livingroom.jpg"},
                                            {"checked", true},
                                            {"shapes", QJsonArray{shape}}})
                                           .toJson()) > 0,
                   "write a pre-existing manual shape"))
            return 1;
    }
    // The worker loads mmproj and the mask decoder next to the selected VLM
    // file; both must already be the published catalog files.
    const QString directory = QFileInfo(vlmWeights).absolutePath();
    for (const char* partner : {"mmproj-wevisone-vlm-2b-f16.gguf",
                                "wevisone-mask-decoder-2b-f32.gguf"}) {
        const QString path = directory + "/" + partner;
        if (!check(QFileInfo(path).isFile() &&
                           path == wevisoneCatalogWeight(partner),
                   "WeVisOne-VL partner weights come from the catalog cache"))
            return 1;
    }
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, livingroom));
    if (!check(selectModel(window, "wevisone-vlm-2b",
                           "wevisone-vlm-2b-q8_0.gguf"),
               "The catalog WeVisOne-VL family must be selectable"))
        return 1;
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    int deviceIndex = -1;
    for (int i = 0; backend && i < backend->count(); ++i)
        if (backend->itemData(i).toString().contains(device,
                                                     Qt::CaseInsensitive)) {
            deviceIndex = i;
            break;
        }
    if (!check(deviceIndex >= 0, "WeVisOne-VL requested backend is enumerated"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    auto* tasks = window->findChild<QComboBox*>("WeVisOneTask");
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    if (!check(tasks && tasks->count() == 11 && !tasks->isHidden() &&
                       tasks->currentData().toString() == "detection" && text &&
                       !text->isHidden() && text->isEnabled() &&
                       text->placeholderText() == "Classes, comma separated",
               "The WeVisOne-VL panel exposes the upstream task selector and "
               "a class prompt"))
        return 1;
    if (!check(confidence && !confidence->isEnabled() && iou && iou->isHidden(),
               "WeVisOne-VL has no confidence or IoU control upstream"))
        return 1;
    // Upstream remote_server declares the mask fineness slider (default
    // 10 -> 0.001) and the Replace toggle (Replace (On) = overwrite).
    auto* fineness = window->findChild<QSlider*>("AnnotationMaskFineness");
    auto* finenessValue =
            window->findChild<QLabel*>("AnnotationMaskFinenessValue");
    auto* replace = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    if (!check(fineness && !fineness->isHidden() && fineness->minimum() == 1 &&
                       fineness->maximum() == 100 && fineness->value() == 10 &&
                       finenessValue && finenessValue->text() == "0.0010" &&
                       replace && !replace->isHidden() &&
                       replace->isCheckable() && !replace->isChecked() &&
                       replace->text() == "Replace (On)" &&
                       replace->toolTip().contains("overwritten"),
               "WeVisOne-VL shows the upstream fineness slider and Replace "
               "toggle in their default state"))
        return 1;
    fineness->setValue(100);
    const QString coarsestLabel = finenessValue->text();
    fineness->setValue(10);
    if (!check(coarsestLabel == "0.0100" && finenessValue->text() == "0.0010",
               "The fineness label follows the upstream epsilon mapping"))
        return 1;
    QString status;
    text->clear();
    if (!check(runAndWait(window, &status, nullptr) &&
                       status == "Enter a category or expression",
               "An empty detection prompt is refused before inference"))
        return 1;

    // Real detection: deterministic greedy output of the published set. A
    // pre-existing manual shape must be replaced (upstream replace=true).
    text->setText("sofa, pillow, lamp");
    qint64 elapsed = 0;
    if (!check(runAndWait(window, &status, &elapsed) &&
                       status.contains("annotations on"),
               "run real WeVisOne-VL detection")) {
        std::fprintf(stderr, "%s\n", status.toUtf8().constData());
        return 1;
    }
    if (!check(waitFor(
                       [&]() {
                           return !readJson(sidecar)["shapes"]
                                           .toArray()
                                           .isEmpty();
                       },
                       20000),
               "WeVisOne-VL detection saves its boxes"))
        return 1;
    const QJsonArray shapes = readJson(sidecar)["shapes"].toArray();
    bool onlyClasses = true;
    bool hasSofa = false;
    bool inBounds = true;
    const QSize source = QImage(livingroom).size();
    for (const auto& value : shapes) {
        const auto shape = value.toObject();
        const QString label = shape["label"].toString();
        onlyClasses &=
                shape["shape_type"] == "rectangle" &&
                (label == "sofa" || label == "pillow" || label == "lamp");
        hasSofa |= label == "sofa";
        const auto points = shape["points"].toArray();
        inBounds &= points.size() == 4 && !source.isEmpty();
        for (const auto& point : points) {
            const auto xy = point.toArray();
            inBounds &= xy.size() == 2 && xy[0].toDouble() >= 0 &&
                        xy[0].toDouble() <= source.width() &&
                        xy[1].toDouble() >= 0 &&
                        xy[1].toDouble() <= source.height();
        }
    }
    if (!check(onlyClasses && hasSofa && inBounds &&
                       !readJson(sidecar)["checked"].toBool(),
               "Detection boxes carry the queried labels in source pixels, "
               "replace the prior shapes and save unchecked"))
        return 1;

    const QString customPath = work.filePath("renamed-wevisone.gguf");
    if (!check(QFile::copy(vlmWeights, customPath) &&
                       importCustomModel(window, "wevisone-vlm-2b-q8_0.gguf",
                                         customPath),
               "import renamed VLM with catalog projector and mask decoder"))
        return 1;
    text->setText("sofa, pillow, lamp");

    // Replace (Off) (upstream preserve_existing_annotations): the rerun
    // appends its boxes to the existing shapes instead of clearing them.
    replace->click();
    if (!check(replace->isChecked() && replace->text() == "Replace (Off)" &&
                       replace->toolTip().contains("preserved"),
               "The Replace toggle advertises preserving when checked"))
        return 1;
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains("annotations on"),
               "rerun WeVisOne-VL detection with Replace (Off)")) {
        std::fprintf(stderr, "%s\n", status.toUtf8().constData());
        return 1;
    }
    if (!check(waitFor(
                       [&]() {
                           return readJson(sidecar)["shapes"]
                                          .toArray()
                                          .size() == 2 * shapes.size();
                       },
                       20000),
               "Replace (Off) appends the rerun boxes to the prior shapes"))
        return 1;
    replace->click();
    if (!check(!replace->isChecked() && replace->text() == "Replace (On)",
               "The Replace toggle returns to overwriting"))
        return 1;

    // OCR takes no prompt upstream: the editor is disabled, the run proceeds
    // with an empty query.
    tasks->setCurrentIndex(tasks->findData("ocr"));
    if (!check(!text->isEnabled() &&
                       text->placeholderText() == "Category or expression",
               "OCR disables the prompt editor"))
        return 1;
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains("annotations on"),
               "run real WeVisOne-VL OCR without a prompt")) {
        std::fprintf(stderr, "%s\n", status.toUtf8().constData());
        return 1;
    }

    // Matting: the first <OBJ> item becomes a polygon with its binary mask.
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, seabreeze));
    tasks->setCurrentIndex(tasks->findData("matting"));
    if (!check(text->isEnabled(), "Matting enables the prompt editor"))
        return 1;
    text->setText("person");
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains("annotations on"),
               "run real WeVisOne-VL matting")) {
        std::fprintf(stderr, "%s\n", status.toUtf8().constData());
        return 1;
    }
    const QJsonObject matteDocument = readJson(work.filePath("seabreeze.json"));
    const QJsonArray mattes = matteDocument["shapes"].toArray();
    const QJsonObject matte =
            mattes.isEmpty() ? QJsonObject{} : mattes[0].toObject();
    const QImage mask = QImage::fromData(
            QByteArray::fromBase64(
                    matte["acloudviewer_mask_png"].toString().toLatin1()),
            "PNG");
    if (!check(mattes.size() == 1 && matte["shape_type"] == "polygon" &&
                       matte["points"].toArray().size() >= 3 &&
                       !mask.isNull() && !matteDocument["checked"].toBool(),
               "Matting saves one polygon with its decoded mask"))
        return 1;
    // A coarser mask fineness (slider 100 -> 0.01) simplifies the polygon
    // further than the default 0.001.
    fineness->setValue(100);
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains("annotations on"),
               "rerun WeVisOne-VL matting at the coarsest fineness")) {
        std::fprintf(stderr, "%s\n", status.toUtf8().constData());
        return 1;
    }
    const QJsonArray coarseShapes =
            readJson(work.filePath("seabreeze.json"))["shapes"].toArray();
    if (!check(coarseShapes.size() == 1 &&
                       coarseShapes[0].toObject()["points"].toArray().size() <
                               matte["points"].toArray().size(),
               "A coarser mask fineness yields a simpler matting polygon"))
        return 1;
    fineness->setValue(10);

    // Visual prompting needs a reference rectangle; none is selected here.
    tasks->setCurrentIndex(tasks->findData("visual_prompt"));
    if (!check(!text->isEnabled() && runAndWait(window, &status, nullptr) &&
                       status == "Select a reference box for Visual Prompting",
               "Visual prompting is refused without a reference box"))
        return 1;
    std::fprintf(
            stderr,
            "wevisone run path: detection+ocr+matting %lld ms, backend %s\n",
            elapsed, device.toUtf8().constData());
    return 0;
}

int runRmbg(QMainWindow* window,
            QTemporaryDir& work,
            const QStringList& inputs) {
    qputenv("CLOUDVIEWER_DATA_ROOT", work.path().toUtf8());
    const QString filename = QFileInfo(inputs[0]).fileName();
    const QString weights =
            catalogWeight(filename.toUtf8().constData(),
                          aicore_rmbg_model_cache_dir, aicore_rmbg_free_buffer);
    QDir().mkpath(QFileInfo(weights).absolutePath());
    QDir().mkpath(work.filePath("frames"));
    if (!check(stageModel(inputs[0], weights), "Stage original RMBG weights"))
        return 1;
    const QJsonObject manual{
            {"label", "manual"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{10, 10}, QJsonArray{100, 100}}},
            {"flags", QJsonObject{}},
            {"fixture_extra", 17}};
    for (const QString& stem :
         {QStringLiteral("bus"), QStringLiteral("other")}) {
        if (!QFile::copy(inputs[1], work.filePath("frames/" + stem + ".jpg")))
            return 1;
        QFile file(work.filePath("frames/" + stem + ".json"));
        if (!file.open(QIODevice::WriteOnly)) return 1;
        file.write(
                QJsonDocument(
                        QJsonObject{{"version", "ACloudViewer"},
                                    {"checked", true},
                                    {"imagePath", QString(stem + ".jpg")},
                                    {"imageData", QJsonValue::Null},
                                    {"imageHeight", 1080},
                                    {"imageWidth", 810},
                                    {"flags", QJsonObject{{"reviewed", true}}},
                                    {"shapes", QJsonArray{manual}}})
                        .toJson());
    }
    const QString image = work.filePath("frames/bus.jpg");
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    const QString family = filename.startsWith("bria-rmbg-1.4-")
                                   ? QStringLiteral("bria-rmbg-1.4-source")
                                   : QStringLiteral("bria-rmbg-2.0-source");
    if (!check(selectModel(window, family, filename),
               "Select the existing RMBG executor's original-source variant"))
        return 1;
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    if (!check(confidence && confidence->isHidden(),
               "Source matting does not expose a confidence threshold"))
        return 1;
    const auto preservesAnnotations = [&](const QString& stem) {
        const auto doc = readJson(work.filePath("frames/" + stem + ".json"));
        const auto shapes = doc["shapes"].toArray();
        return shapes.size() == 1 &&
               shapes[0].toObject()["label"] == "manual" &&
               shapes[0].toObject()["fixture_extra"] == 17 &&
               doc["checked"].toBool() &&
               doc["flags"].toObject()["reviewed"].toBool();
    };
    QByteArray first;
    QString status;
    for (int run = 0; run < 2; ++run) {
        if (!check(runAndWait(window, &status, nullptr) &&
                           status.contains("0 annotations on"),
                   "RMBG returns an image without adding annotation shapes"))
            return 1;
        const QString output = work.filePath("x-anylabeling-matting/bus.png");
        const QImage matte(output);
        const QImage original(image);
        if (!check(!matte.isNull() && matte.size() == original.size() &&
                           matte.hasAlphaChannel() &&
                           preservesAnnotations("bus"),
                   "RMBG saves a transparent PNG and preserves reviewed "
                   "annotations"))
            return 1;
        bool transparent = false, foreground = false;
        for (int y = 0; y < matte.height(); ++y) {
            for (int x = 0; x < matte.width(); ++x) {
                const int alpha = qAlpha(matte.pixel(x, y));
                transparent |= alpha < 16;
                foreground |= alpha > 240;
            }
        }
        QFile file(output);
        if (!file.open(QIODevice::ReadOnly)) return 1;
        const QByteArray bytes = file.readAll();
        if (!check(transparent && foreground && (run == 0 || bytes == first),
                   "Transparent and foreground pixels survive a stable "
                   "repeated export"))
            return 1;
        first = bytes;
    }
    QAction* batch = nullptr;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_run")
            batch = action;
    if (!check(batch && batch->isEnabled(), "RMBG Auto Run entry point"))
        return 1;
    bool selected = false;
    QTimer::singleShot(0, window, [&]() {
        auto* range = window->findChild<QDialog*>("AnnotationBatchRangeDialog");
        auto* from = range ? range->findChild<QSpinBox*>("AnnotationBatchFrom")
                           : nullptr;
        auto* to = range ? range->findChild<QSpinBox*>("AnnotationBatchTo")
                         : nullptr;
        if (!from || !to) return;
        from->setValue(1);
        to->setValue(2);
        selected = to->value() == 2;
        range->accept();
    });
    batch->trigger();
    auto* label = window->findChild<QLabel*>("AnnotationStatus");
    if (!check(selected && label &&
                       waitFor(
                               [&]() {
                                   return label->text().contains(
                                           "Auto Run completed (2 images)");
                               },
                               600000) &&
                       preservesAnnotations("bus") &&
                       preservesAnnotations("other") &&
                       QFileInfo::exists(work.filePath(
                               "x-anylabeling-matting/other.png")),
               "Batch matting saves both images without replacing manual "
               "geometry"))
        return 1;
    const QString custom = work.filePath("user-model/renamed-matting.gguf");
    QDir().mkpath(QFileInfo(custom).absolutePath());
    if (!check(stageModel(inputs[0], custom) &&
                       importCustomModel(window, filename, custom) &&
                       QFile::remove(weights),
               "Import a real renamed GGUF and remove its catalog cache"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains("0 annotations on"),
               "The custom GGUF runs from the user's path"))
        return 1;
    QFile output(work.filePath("x-anylabeling-matting/bus.png"));
    if (!check(output.open(QIODevice::ReadOnly) && output.readAll() == first &&
                       preservesAnnotations("bus"),
               "Custom and catalog GGUF paths export identical matting"))
        return 1;
    bool removed = false;
    QTimer::singleShot(0, [&]() {
        auto* dialog =
                qobject_cast<QDialog*>(QApplication::activeModalWidget());
        auto* button = dialog ? dialog->findChild<QPushButton*>(
                                        "AnnotationModelRemove")
                              : nullptr;
        if (button && button->isEnabled() &&
            button->text() == "Remove reference") {
            removed = true;
            button->click();
        } else if (dialog)
            dialog->reject();
    });
    window->findChild<QPushButton*>("AnnotationModelBrowse")->click();
    if (!check(removed && QFileInfo::exists(custom) &&
                       QSettings()
                               .value("qAnyLabeling/customModels")
                               .toList()
                               .isEmpty(),
               "Removing the custom reference preserves the user model"))
        return 1;
    return 0;
}

int runYoloFace(QMainWindow* window,
                QTemporaryDir& work,
                const QStringList& inputs,
                const QString& capture,
                const QString& family = QString()) {
    qputenv("CLOUDVIEWER_DATA_ROOT", work.path().toUtf8());
    const QString image = work.filePath("friends.jpg");
    if (!check(QFile::copy(inputs[1], image), "Stage the real face image"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() == "auto_label")
            action->setChecked(true);
    if (family.isEmpty()) {
        if (!check(importCustomModel(window, "yolov8n-pose-source-f32.gguf",
                                     inputs[0]),
                   "Import the face GGUF using the existing pose executor"))
            return 1;
    } else {
        const QString filename = family + "-f32.gguf";
        const QString weights = catalogWeight(filename.toUtf8().constData(),
                                              aicore_yolo_model_cache_dir,
                                              aicore_yolo_free_buffer);
        QDir().mkpath(QFileInfo(weights).absolutePath());
        if (!check(stageModel(inputs[0], weights) &&
                           selectModel(window, family, filename),
                   "Select the published face model through the task catalog"))
            return 1;
    }
    auto* backend = window->findChild<QComboBox*>("AnnotationBackend");
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    if (!check(backend && confidence && iou, "Face inference controls"))
        return 1;
    backend->setCurrentIndex(backend->findData("cpu"));
    confidence->setValue(.25);
    iou->setValue(.45);
    QString status;
    if (!check(runAndWait(window, &status, nullptr),
               "Run the imported face model"))
        return 1;
    const auto document = readJson(work.filePath("friends.json"));
    const auto shapes = document["shapes"].toArray();
    const QStringList names{
            "face",     "left_eye",          "right_eye",
            "nost_tip", "left_mouth_corner", "right_mouth_corner"};
    if (!check(!shapes.isEmpty() && shapes.size() % 6 == 0,
               "Every face retains its five landmarks"))
        return 1;
    for (int i = 0; i < shapes.size(); ++i) {
        const auto shape = shapes[i].toObject();
        const bool box = i % 6 == 0;
        if (!check(shape["label"] == names[i % 6] &&
                           shape["group_id"].toInt(-1) == i / 6 &&
                           shape["shape_type"] ==
                                   (box ? "rectangle" : "point") &&
                           (box ? shape["score"].toDouble() >= .25
                                : shape["score"].isNull() ||
                                            shape["score"].isUndefined()),
                   "Face labels, groups and absent landmark scores match the "
                   "source"))
            return 1;
    }
    QFile output(capture);
    const auto bytes = QJsonDocument(document).toJson();
    if (!check(output.open(QIODevice::WriteOnly) &&
                       output.write(bytes) == bytes.size(),
               "Retain the actual face sidecar for original-source comparison"))
        return 1;
    if (!check(runAndWait(window, &status, nullptr) &&
                       readJson(work.filePath("friends.json"))["shapes"]
                                       .toArray() == shapes,
               "Repeated face replacement is stable"))
        return 1;
    std::fprintf(stderr, "YOLOv6 Face GGUF run path PASS\n");
    return 0;
}

// Opt-in service workflow, using independently generated original-framework
// results. The service and its checkpoint are supplied by the acceptance run.
// Exercise metadata-driven controls in the actual plugin without model assets.
// This fixture verifies UI/protocol ownership, not inference accuracy.
int runRemoteControls(QMainWindow* window) {
    auto* localFamily = window->findChild<QComboBox*>("AnnotationModelFamily");
    if (!check(localFamily && localFamily->findText("GroundingSAM") >= 0,
               "GroundingSAM catalog entry"))
        return 1;
    localFamily->setCurrentText("GroundingSAM");
    auto* fineness = window->findChild<QSlider*>("AnnotationMaskFineness");
    if (!check(fineness && !fineness->isHidden(),
               "GroundingSAM exposes mask fineness"))
        return 1;
    auto* amd = window->findChild<QPushButton*>("AnnotationAutoDecode");
    const int sam2Index =
            localFamily ? localFamily->findText("sam2.1_hiera_tiny") : -1;
    if (!check(sam2Index >= 0 && amd, "SAM2 catalog and AMD control")) return 1;
    localFamily->setCurrentIndex(sam2Index);
    auto* add = window->findChild<QPushButton*>(
            "AnnotationRemote_button_add_point");
    auto* remove = window->findChild<QPushButton*>(
            "AnnotationRemote_button_remove_point");
    if (!check(!amd->isHidden() && !amd->isChecked() && add && remove &&
                       !add->isHidden() && !remove->isHidden(),
               "Local SAM2 exposes upstream embedded prompt buttons and AMD"))
        return 1;
    add->click();
    if (!check(add->styleSheet().contains("workspace") ||
                       add->styleSheet() != remove->styleSheet(),
               "Embedded point button synchronizes prompt styling"))
        return 1;
    bool toolbarSelected = false;
    for (auto* action : window->findChildren<QAction*>())
        if (action->data().toString() == "sam_point")
            toolbarSelected = action->isChecked();
    if (!check(toolbarSelected,
               "Embedded point button synchronizes toolbar selection"))
        return 1;
    amd->click();
    if (!check(amd->isChecked() && amd->styleSheet().contains("#87CEEB"),
               "AMD toggles active styling"))
        return 1;
    localFamily->setCurrentIndex(localFamily->findText("sam3"));
    if (!check(amd->isHidden() && !amd->isChecked(), "Model switch resets AMD"))
        return 1;
    QTcpServer server;
    if (!check(server.listen(QHostAddress::LocalHost), "Listen for metadata"))
        return 1;
    const QByteArray metadata = R"({"data":{
      "z-detect":{"display_name":"Detector first","widgets":[
        {"name":"edit_conf","value":0.31},
        {"name":"edit_iou","value":0.42},
        {"name":"button_run"}]},
      "a-document":{"capabilities":{"ppocr_pipeline":{"enabled":true}}},
      "b-tasks":{"display_name":"Task model","widgets":[
        {"name":"edit_conf","value":0.63},
        {"name":"edit_text","value":"initial prompt"},
        {"name":"button_run"}],"available_tasks":[
          {"id":"z-first","name":"First task","active_widgets":{
            "edit_conf":{"tooltip":"Task confidence"},"button_run":{}}},
          {"id":"a-second","name":"Second task","batch_processing_mode":"video","active_widgets":{
            "edit_text":{"placeholder":"Describe an object","tooltip":"Task prompt"},
            "button_run":{}}}]}
    }})";
    int requests = 0;
    bool modelsOnly = true;
    QObject::connect(&server, &QTcpServer::newConnection, &server, [&]() {
        while (server.hasPendingConnections()) {
            auto* socket = server.nextPendingConnection();
            QObject::connect(
                    socket, &QTcpSocket::readyRead, socket, [&, socket]() {
                        QByteArray request =
                                socket->property("request").toByteArray();
                        request += socket->readAll();
                        socket->setProperty("request", request);
                        if (!request.contains("\r\n\r\n")) return;
                        ++requests;
                        modelsOnly &= request.startsWith("GET /v1/models ");
                        socket->write(
                                "HTTP/1.1 200 OK\r\nContent-Type: "
                                "application/json\r\n"
                                "Connection: close\r\nContent-Length: " +
                                QByteArray::number(metadata.size()) +
                                "\r\n\r\n" + metadata);
                        socket->disconnectFromHost();
                    });
            QObject::connect(socket, &QTcpSocket::disconnected, socket,
                             &QTcpSocket::deleteLater);
        }
    });
    QSettings settings;
    settings.setValue("qAnyLabeling/remoteServerUrl",
                      QString("http://127.0.0.1:%1").arg(server.serverPort()));
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* text = window->findChild<QLineEdit*>("SamTextPrompt");
    auto* models = window->findChild<QComboBox*>("AnnotationRemoteModel");
    auto* tasks = window->findChild<QComboBox*>("AnnotationRemoteTask");
    auto* family = window->findChild<QComboBox*>("AnnotationModelFamily");
    auto* status = window->findChild<QLabel*>("AnnotationStatus");
    if (!check(confidence && iou && text && models && tasks && family && status,
               "Inline remote selectors exist in the actual plugin"))
        return 1;
    confidence->setValue(.91);
    iou->setValue(.92);
    if (!check(selectModel(window, "Remote Server", "remote-server") &&
                       waitFor([&] { return models->count() == 2; }, 5000),
               "Load remote controls before opening an image or running"))
        return 1;
    if (!check(models->itemData(0).toString() == "z-detect" &&
                       models->itemData(1).toString() == "b-tasks" &&
                       models->currentIndex() == 0 && tasks->isHidden() &&
                       confidence->value() == .31 && iou->value() == .42 &&
                       models->toolTip() == "Detector first" &&
                       models->itemData(1, Qt::ToolTipRole) == "Task model",
               "Preserve wire order, exclude document capabilities and apply "
               "defaults"))
        return 1;
    models->setCurrentIndex(1);
    if (!check(tasks->count() == 2 && tasks->currentData() == "z-first" &&
                       tasks->itemData(1) == "a-second" &&
                       confidence->value() == .63 && !confidence->isHidden() &&
                       confidence->toolTip() == "Task confidence" &&
                       text->isHidden() && iou->isHidden(),
               "Model changes select its first task and its active controls"))
        return 1;
    confidence->setValue(.57);
    tasks->setCurrentIndex(1);
    if (!check(confidence->value() == .57 && confidence->isHidden() &&
                       !text->isHidden() && text->text() == "initial prompt" &&
                       text->placeholderText() == "Describe an object" &&
                       text->toolTip() == "Task prompt" &&
                       tasks->toolTip() == "Second task" &&
                       settings.value("qAnyLabeling/remoteServerTask") ==
                               "a-second",
               "Task changes preserve values and project text metadata"))
        return 1;
    QTemporaryDir batchImages;
    QImage batchImage(100, 100, QImage::Format_RGB32);
    batchImage.fill(Qt::white);
    const QString first = batchImages.filePath("first.png");
    if (!batchImage.save(first) ||
        !batchImage.save(batchImages.filePath("second.png")))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, first));
    const QStringList savedSkip{QStringLiteral("pending")};
    settings.setValue("batch/skip_statuses", savedSkip);
    QAction* batchAction = nullptr;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyShortcutId").toString() == "auto_run")
            batchAction = action;
    if (!check(batchAction, "Batch action exists")) return 1;
    for (bool video : {false, true}) {
        tasks->setCurrentIndex(video ? 1 : 0);
        bool verified = false;
        QTimer::singleShot(0, window, [&] {
            auto* dialog =
                    window->findChild<QDialog*>("AnnotationBatchRangeDialog");
            if (!dialog) return;
            const auto boxes = dialog->findChildren<QCheckBox*>();
            verified = boxes.size() == 3;
            for (auto* box : boxes)
                verified &= box->isEnabled() == !video &&
                            box->isChecked() ==
                                    (!video && box->text() == "Pending");
            bool summary = false;
            for (auto* label : dialog->findChildren<QLabel*>())
                summary |=
                        video ? label->text().contains("2 of 2 images selected")
                              : label->text().contains("2 skipped");
            verified &= summary;
            dialog->reject();
        });
        batchAction->trigger();
        if (!check(verified && settings.value("batch/skip_statuses")
                                               .toStringList() == savedSkip,
                   "Image batch applies skip preference; video disables "
                   "skipping and preserves it"))
            return 1;
    }
    // Leave before dispatching the metadata reply: it must not refill controls.
    family->setCurrentIndex(family->currentIndex() == 0 ? 1 : 0);
    if (!selectModel(window, "Remote Server", "remote-server")) return 1;
    family->setCurrentIndex(family->currentIndex() == 0 ? 1 : 0);
    waitFor([&] { return false; }, 100);
    if (!check(models->isHidden() && tasks->isHidden(),
               "Cancel metadata when leaving the remote family"))
        return 1;
    if (!selectModel(window, "Remote Server", "remote-server") ||
        !check(waitFor([&] { return status->text() == "Remote models ready"; },
                       5000),
               "Reload controls after a cancelled request"))
        return 1;
    if (!check(models->currentData() == "b-tasks" &&
                       tasks->currentData() == "a-second" && modelsOnly &&
                       requests >= 2 && confidence->value() == .63 &&
                       text->text() == "initial prompt",
               "Restore the selected model/task and its defaults without "
               "inference"))
        return 1;
    const QString capture =
            QString::fromLocal8Bit(qgetenv("QANYLABELING_REMOTE_UI_CAPTURE"));
    if (!capture.isEmpty()) window->grab().save(capture);
    std::fprintf(stderr, "Remote inline controls PASS\n");
    return 0;
}

// A real plugin/canvas and an HTTP recorder verify source prompt semantics.
// The recorder returns no inferred shapes and provides no accuracy evidence.
int runRemoteMarks(QMainWindow* window, const QTemporaryDir& work) {
    QTcpServer server;
    if (!server.listen(QHostAddress::LocalHost)) return 1;
    QJsonArray widgets;
    for (const auto& name :
         {"button_add_point", "button_remove_point", "button_add_rect",
          "add_pos_rect", "add_neg_rect", "button_run_rect", "button_clear",
          "button_finish_object", "button_send", "button_run", "input_conf",
          "input_iou", "output_label", "edit_conf", "edit_iou"})
        widgets.append(QJsonObject{{"name", name}});
    const QByteArray metadata =
            QJsonDocument(
                    QJsonObject{
                            {"data",
                             QJsonObject{{"interactive",
                                          QJsonObject{{"widgets", widgets}}},
                                         {"interactive-other",
                                          QJsonObject{{"widgets", widgets}}}}}})
                    .toJson();
    const QByteArray response = R"({"data":{"shapes":[],"replace":false}})";
    const auto respond = [](QTcpSocket* socket, const QByteArray& body) {
        socket->write(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Connection: close\r\nContent-Length: " +
                QByteArray::number(body.size()) + "\r\n\r\n" + body);
        socket->disconnectFromHost();
    };
    QVector<QJsonObject> predictions;
    QPointer<QTcpSocket> held;
    bool hold = false;
    QObject::connect(&server, &QTcpServer::newConnection, &server, [&] {
        while (server.hasPendingConnections()) {
            auto* socket = server.nextPendingConnection();
            QObject::connect(
                    socket, &QTcpSocket::readyRead, socket, [&, socket] {
                        if (socket->property("handled").toBool()) return;
                        auto bytes = socket->property("request").toByteArray();
                        bytes += socket->readAll();
                        socket->setProperty("request", bytes);
                        const int end = bytes.indexOf("\r\n\r\n");
                        if (end < 0) return;
                        int length = 0;
                        for (const auto& line : bytes.left(end).split('\n'))
                            if (line.toLower().startsWith("content-length:"))
                                length = line.mid(line.indexOf(':') + 1)
                                                 .trimmed()
                                                 .toInt();
                        if (bytes.size() < end + 4 + length) return;
                        socket->setProperty("handled", true);
                        if (bytes.startsWith("GET /v1/models ")) {
                            respond(socket, metadata);
                            return;
                        }
                        predictions.append(QJsonDocument::fromJson(
                                                   bytes.mid(end + 4, length))
                                                   .object()
                                                   .value("params")
                                                   .toObject());
                        if (hold)
                            held = socket;
                        else
                            respond(socket, response);
                    });
            QObject::connect(socket, &QTcpSocket::disconnected, socket,
                             &QTcpSocket::deleteLater);
        }
    });
    QSettings().setValue(
            "qAnyLabeling/remoteServerUrl",
            QString("http://127.0.0.1:%1").arg(server.serverPort()));
    if (!selectModel(window, "Remote Server", "remote-server")) return 1;
    auto* model = window->findChild<QComboBox*>("AnnotationRemoteModel");
    auto* status = window->findChild<QLabel*>("AnnotationStatus");
    if (!check(model && status &&
                       waitFor([&] { return model->count() == 2; }, 5000),
               "Resolve interactive model metadata"))
        return 1;
    const auto button = [&](const char* name) {
        return window->findChild<QPushButton*>(QString("AnnotationRemote_") +
                                               name);
    };
    for (const auto& value : widgets) {
        const QByteArray name =
                value.toObject().value("name").toString().toLatin1();
        if (name == "button_run" || name == "edit_conf" || name == "edit_iou")
            continue;
        auto* control = window->findChild<QWidget*>(
                QStringLiteral("AnnotationRemote_") + name.constData());
        if (!check(control && !control->isHidden(),
                   "Project every declared prompt control"))
            return 1;
    }
    auto* controls =
            window->findChild<QScrollArea*>("model_selection_scroll_area");
    window->resize(760, 640);
    if (!check(controls && controls->widget() &&
                       waitFor(
                               [&] {
                                   return controls->horizontalScrollBar()
                                                  ->maximum() > 0;
                               },
                               5000),
               "Narrow model controls scroll horizontally without wrapping"))
        return 1;
    auto* layout = controls->widget()->layout();
    const int rowHeight = controls->widget()->sizeHint().height();
    auto* bar = controls->horizontalScrollBar();
    if (!check(layout && layout->contentsMargins() == QMargins(0, 0, 0, 0) &&
                       layout->spacing() == 6 &&
                       controls->height() ==
                               rowHeight + bar->sizeHint().height(),
               "Model controls use source row margins, spacing and scrollbar "
               "height"))
        return 1;
    int previous = -1;
    for (const auto* name :
         {"button_send", "button_add_point", "button_remove_point",
          "button_add_rect", "add_pos_rect", "add_neg_rect", "button_clear",
          "button_run_rect", "button_finish_object"}) {
        auto* control = button(name);
        if (!check(control->parentWidget() == controls->widget() &&
                           control->x() > previous,
                   "Prompt controls retain source horizontal order"))
            return 1;
        previous = control->x();
    }
    controls->ensureWidgetVisible(button("button_finish_object"));
    if (!check(bar->value() > 0,
               "The last prompt control remains reachable at narrow width"))
        return 1;
    QImage image(100, 100, QImage::Format_RGB32);
    image.fill(Qt::white);
    const QString path = work.filePath("remote-marks.png");
    if (!image.save(path)) return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, path));
    auto* canvas = findCanvas(window);
    if (!canvas) return 1;
    for (auto* action : window->findChildren<QAction*>())
        if (action->objectName() == "qAnyShortcut_zoom_to_original")
            action->trigger();
    QApplication::processEvents();
    const auto send = [&](QEvent::Type type, const QPointF& p) {
        const QPointF at =
                QPointF(canvas->width() / 2.0, canvas->height() / 2.0) + p -
                QPointF(50, 50);
        QMouseEvent event(type, at, canvas->mapToGlobal(at.toPoint()),
                          Qt::LeftButton,
                          type == QEvent::MouseButtonRelease ? Qt::NoButton
                                                             : Qt::LeftButton,
                          Qt::NoModifier);
        QApplication::sendEvent(canvas, &event);
    };
    const auto point = [&](double x, double y) {
        send(QEvent::MouseButtonPress, QPointF(x, y));
        send(QEvent::MouseButtonRelease, QPointF(x, y));
    };
    const auto box = [&](const QPointF& start, const QPointF& end) {
        send(QEvent::MouseButtonPress, start);
        send(QEvent::MouseMove, end);
        send(QEvent::MouseButtonRelease, end);
    };
    hold = true;
    button("button_remove_point")->click();
    point(20.75, 30.25);
    if (!check(waitFor([&] { return predictions.size() == 1 && held; }, 5000),
               "A negative point starts inference without Run"))
        return 1;
    if (!check(!model->isEnabled() &&
                       !button("button_add_point")->isEnabled() &&
                       !window->findChild<QComboBox*>("AnnotationModelFamily")
                                ->isEnabled(),
               "Prediction freezes model and embedded prompt controls"))
        return 1;
    // Inject queued signals to retain stale-result defense coverage while
    // user-facing buttons are disabled during prediction.
    QMetaObject::invokeMethod(button("button_add_point"), "clicked",
                              Q_ARG(bool, false));
    point(70.5, 80.5);
    QMetaObject::invokeMethod(button("add_pos_rect"), "clicked",
                              Q_ARG(bool, false));
    box(QPointF(60, 64), QPointF(10, 12));
    QMetaObject::invokeMethod(button("add_neg_rect"), "clicked",
                              Q_ARG(bool, false));
    box(QPointF(22, 24), QPointF(44, 46));
    if (!check(predictions.size() == 1,
               "In-flight edits and deferred boxes do not queue requests"))
        return 1;
    hold = false;
    respond(held, response);
    if (!check(waitFor([&] { return status->text().contains("discarded"); },
                       5000) &&
                       predictions.size() == 1,
               "A superseded result is discarded while box prompting is "
               "deferred"))
        return 1;
    button("button_run_rect")->click();
    if (!check(waitFor(
                       [&] {
                           return predictions.size() == 2 &&
                                  status->text().contains(" annotations on ");
                       },
                       5000),
               "Run Rect submits the current ordered marks"))
        return 1;
    const QJsonArray expected{QJsonObject{{"type", "point"},
                                          {"data", QJsonArray{20, 30}},
                                          {"label", 0}},
                              QJsonObject{{"type", "point"},
                                          {"data", QJsonArray{70, 80}},
                                          {"label", 1}},
                              QJsonObject{{"type", "rectangle"},
                                          {"data", QJsonArray{10, 12, 60, 64}},
                                          {"label", 1}},
                              QJsonObject{{"type", "rectangle"},
                                          {"data", QJsonArray{22, 24, 44, 46}},
                                          {"label", 0}}};
    if (!check(predictions.last().value("marks").toArray() == expected,
               "Wire marks preserve operation order, polarity, integer "
               "coordinates and boxes"))
        return 1;
    button("button_clear")->click();
    button("button_send")->click();
    if (!check(waitFor(
                       [&] {
                           return predictions.size() == 3 &&
                                  status->text().contains(" annotations on ");
                       },
                       5000) &&
                       !predictions.last().contains("marks"),
               "Clear removes every prompt from the next request"))
        return 1;
    button("button_add_point")->click();
    hold = true;
    point(25, 25);
    if (!waitFor([&] { return predictions.size() == 4 && held; }, 5000))
        return 1;
    point(35, 35);
    point(45, 45);
    hold = false;
    respond(held, response);
    if (!check(waitFor(
                       [&] {
                           return predictions.size() == 5 &&
                                  status->text().contains(" annotations on ");
                       },
                       5000) &&
                       predictions.last()["marks"].toArray().size() == 3,
               "Rapid auto-prompt edits run one latest request after the stale "
               "result"))
        return 1;
    button("add_neg_rect")->click();
    box(QPointF(5, 6), QPointF(15, 16));
    if (!check(predictions.size() == 5,
               "Deferred marks do not start a request before model switching"))
        return 1;
    int toolChanges = 0;
    QAction toolObserver(window);
    QObject::connect(&toolObserver, &QAction::triggered,
                     [&] { ++toolChanges; });
    if (!check(QObject::connect(canvas, SIGNAL(toolChanged()), &toolObserver,
                                SLOT(trigger())),
               "Observe model-switch prompt mode changes"))
        return 1;
    model->setCurrentIndex(1);
    if (!check(toolChanges == 1,
               "Changing the remote model leaves prompt drawing mode"))
        return 1;
    button("button_send")->click();
    if (!check(waitFor(
                       [&] {
                           return predictions.size() == 6 &&
                                  status->text().contains(" annotations on ");
                       },
                       5000) &&
                       !predictions.last().contains("marks"),
               "Changing the remote model clears the old prompt sequence"))
        return 1;
    button("button_add_point")->click();
    point(55, 55);
    if (!check(waitFor(
                       [&] {
                           return predictions.size() == 7 &&
                                  status->text().contains(" annotations on ");
                       },
                       5000) &&
                       predictions.last()["marks"].toArray() ==
                               QJsonArray{
                                       QJsonObject{{"type", "point"},
                                                   {"data", QJsonArray{55, 55}},
                                                   {"label", 1}}},
               "The new model starts automatic prompting with only new marks"))
        return 1;
    button("button_clear")->click();
    const QString capture = QString::fromLocal8Bit(
            qgetenv("QANYLABELING_REMOTE_MARKS_CAPTURE"));
    if (!capture.isEmpty()) {
        QJsonArray requests;
        for (const auto& request : predictions) requests.append(request);
        QFile output(capture);
        if (!output.open(QIODevice::WriteOnly) ||
            output.write(QJsonDocument(QJsonObject{{"requests", requests}})
                                 .toJson()) < 0)
            return 1;
    }
    std::fprintf(stderr, "Remote prompt wire workflow PASS\n");
    return 0;
}

int runRemote(QMainWindow* window,
              const QTemporaryDir& work,
              const QJsonObject& fixture) {
    if (!check(selectModel(window, "Remote Server", "remote-server"),
               "Select the real remote service"))
        return 1;
    auto* confidence =
            window->findChild<QDoubleSpinBox*>("AnnotationConfidence");
    auto* iou = window->findChild<QDoubleSpinBox*>("AnnotationIou");
    auto* preserve = window->findChild<QPushButton*>("AnnotationReplaceToggle");
    auto* run = window->findChild<QPushButton*>("AnnotationRunModel");
    auto* status = window->findChild<QLabel*>("AnnotationStatus");
    if (!check(confidence && iou && preserve && run && status,
               "Remote workflow controls exist"))
        return 1;
    const auto predict = [&]() {
        status->clear();
        run->click();
        const bool done = waitFor(
                [&] { return status->text().contains(" annotations on "); },
                35000);
        if (!done)
            std::fprintf(stderr, "Remote status: %s\n",
                         status->text().toUtf8().constData());
        return done;
    };
    auto* remoteModel = window->findChild<QComboBox*>("AnnotationRemoteModel");
    if (!check(remoteModel &&
                       waitFor([&] { return remoteModel->count() > 0; },
                               5000) &&
                       confidence->value() == .25 && iou->value() == .7 &&
                       !preserve->isChecked(),
               "Preload the original model controls and defaults"))
        return 1;
    const auto first = fixture.value("cases").toArray().first().toObject();
    const QString warmup = work.filePath("remote-controls.jpg");
    if (!check(QFile::copy(first.value("image").toString(), warmup),
               "Stage the real metadata/control input"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, warmup));
    confidence->setValue(.61);
    iou->setValue(.23);
    preserve->setChecked(true);
    if (!check(predict(), "Resolve the original server metadata")) return 1;
    if (!check(confidence->value() == .61 && iou->value() == .23 &&
                       preserve->isChecked(),
               "Resolving the same metadata retains the user's control values"))
        return 1;
    auto* classes = window->findChild<QPushButton*>("AnnotationClassesFilter");
    if (!check(classes && !classes->isHidden() && !iou->isHidden() &&
                       !preserve->isHidden(),
               "Show the server-declared class, IoU and preservation controls"))
        return 1;
    bool initialSelection = true;
    const auto chooseClasses = [&](const QJsonValue& wanted, bool cancel) {
        bool accepted = false;
        QTimer::singleShot(0, window, [&]() {
            auto* dialog = window->findChild<QDialog*>(
                    "AnnotationClassesFilterDialog");
            auto* list = dialog ? dialog->findChild<QListWidget*>(
                                          "AnnotationFilterClasses")
                                : nullptr;
            auto* search = dialog ? dialog->findChild<QLineEdit*>(
                                            "AnnotationClassSearch")
                                  : nullptr;
            auto* toggle = dialog ? dialog->findChild<QPushButton*>(
                                            "AnnotationToggleClasses")
                                  : nullptr;
            auto* confirm = dialog ? dialog->findChild<QPushButton*>(
                                             "AnnotationConfirmClasses")
                                   : nullptr;
            auto* dismiss = dialog ? dialog->findChild<QPushButton*>(
                                             "AnnotationCancelClasses")
                                   : nullptr;
            if (!list || !search || !toggle || !confirm || !dismiss ||
                list->count() != 80) {
                if (dialog) dialog->reject();
                return;
            }
            if (initialSelection) {
                for (int i = 0; i < list->count(); ++i)
                    if (list->item(i)->checkState() != Qt::Checked) {
                        dialog->reject();
                        return;
                    }
                initialSelection = false;
            }
            if (cancel) {
                search->setText(QStringLiteral(" BUS "));
                int visible = 0;
                for (int i = 0; i < list->count(); ++i)
                    visible += !list->item(i)->isHidden();
                if (visible != 1) {
                    dialog->reject();
                    return;
                }
                toggle->click();
                int checked = 0;
                for (int i = 0; i < list->count(); ++i)
                    checked += list->item(i)->checkState() == Qt::Checked;
                if (checked != 79) {
                    dialog->reject();
                    return;
                }
                search->clear();
                initialSelection = true;
                dismiss->click();
            } else {
                const auto selected = wanted.toArray();
                for (int i = 0; i < list->count(); ++i)
                    list->item(i)->setCheckState(
                            wanted.isNull() || selected.contains(
                                                       list->item(i)->text())
                                    ? Qt::Checked
                                    : Qt::Unchecked);
                confirm->click();
            }
            accepted = true;
        });
        classes->click();
        return accepted;
    };
    if (!check(chooseClasses(QJsonValue::Null, true),
               "Search case-insensitively, toggle only visible classes, and "
               "cancel"))
        return 1;
    int checked = 0;
    for (const auto& value : fixture.value("cases").toArray()) {
        const auto item = value.toObject();
        const auto params = item.value("params").toObject();
        // The shared confidence spin box exposes two decimal places.
        if (params.value("conf_threshold").toDouble() == .9999) continue;
        const QString folder = work.filePath(
                QString::fromUtf8("remote_\xe6\xa0\x87\xe6\xb3\xa8_") +
                item.value("name").toString());
        const QString source = item.value("image").toString();
        const QString image =
                QDir(folder).filePath(QFileInfo(source).fileName());
        const QString sidecar = QDir(folder).filePath(
                QFileInfo(source).completeBaseName() + ".json");
        const QJsonObject manual{
                {"label", "manual"},
                {"shape_type", "rectangle"},
                {"points", QJsonArray{QJsonArray{0, 0}, QJsonArray{1, 1}}},
                {"fixture_extra", "untouched"}};
        if (!check(QDir().mkpath(folder) && QFile::copy(source, image),
                   "Stage the unchanged service input under a Unicode path"))
            return 1;
        QFile seed(sidecar);
        if (!check(seed.open(QIODevice::WriteOnly) &&
                           seed.write(QJsonDocument(
                                              QJsonObject{{"imagePath",
                                                           QFileInfo(image)
                                                                   .fileName()},
                                                          {"fixture_meta", 42},
                                                          {"shapes",
                                                           QJsonArray{manual}}})
                                              .toJson()) > 0,
                   "Seed an existing annotation with unknown fields"))
            return 1;
        seed.close();
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, image));
        if (!check(chooseClasses(item.value("filter_classes"), false),
                   "Select actual service classes in the source-style list"))
            return 1;
        confidence->setValue(params.value("conf_threshold").toDouble());
        iou->setValue(params.value("iou_threshold").toDouble());
        const auto truth = item.value("expected").toArray();
        for (int mode = 0; mode < 3; ++mode) {
            preserve->setChecked(mode == 0);
            if (!check(predict(),
                       "Run the official service through the plugin"))
                return 1;
            const auto saved = readJson(sidecar);
            const auto shapes = saved.value("shapes").toArray();
            const int offset = mode == 0 ? 1 : 0;
            if (!check(saved.value("fixture_meta").toInt() == 42 &&
                               shapes.size() == truth.size() + offset,
                       "Save replacement/preservation and unknown document "
                       "fields"))
                return 1;
            if (offset &&
                !check(shapes[0].toObject().value("fixture_extra") ==
                               "untouched",
                       "Preserve unknown fields of the existing manual shape"))
                return 1;
            for (int i = 0; i < truth.size(); ++i) {
                const auto actual = shapes[i + offset].toObject();
                const auto expected = truth[i].toObject();
                if (!check(actual.value("label") == expected.value("label") &&
                                   actual.value("shape_type") == "rectangle" &&
                                   std::abs(actual.value("score").toDouble() -
                                            expected.value("score")
                                                    .toDouble()) <= 1e-5,
                           "Save original-framework class, shape type and "
                           "score"))
                    return 1;
                const auto points = actual.value("points").toArray();
                const auto target = expected.value("points").toArray();
                if (!check(points.size() == target.size(),
                           "Save all box corners"))
                    return 1;
                for (int j = 0; j < points.size(); ++j)
                    for (int axis = 0; axis < 2; ++axis)
                        if (!check(std::abs(points[j]
                                                    .toArray()[axis]
                                                    .toDouble() -
                                            target[j]
                                                    .toArray()[axis]
                                                    .toDouble()) <= 1e-4,
                                   "Save independent original-framework "
                                   "coordinates"))
                            return 1;
            }
        }
        ++checked;
    }
    if (!check(checked == 8,
               "Exercise all representable service cases including class "
               "selection"))
        return 1;
    const auto sourceCase = fixture.value("cases").toArray().first().toObject();
    const QString source = sourceCase.value("image").toString();
    const QJsonObject retained{
            {"label", "retained"},
            {"shape_type", "rectangle"},
            {"points", QJsonArray{QJsonArray{2, 2}, QJsonArray{8, 8}}},
            {"unknown", 42}};
    const QJsonObject seed{{"shapes", QJsonArray{retained}},
                           {"unknown_document", "retain"}};
    for (int change = 0; change < 3; ++change) {
        const QString first =
                work.filePath(QString("stale-%1.png").arg(change));
        const QString next = work.filePath(QString("next-%1.png").arg(change));
        for (const QString& path : {first, next}) {
            if (!check(QFile::copy(source, path),
                       "Stage the stale-request input"))
                return 1;
            QFile file(QFileInfo(path).path() + "/" +
                       QFileInfo(path).completeBaseName() + ".json");
            if (!file.open(QIODevice::WriteOnly) ||
                file.write(QJsonDocument(seed).toJson()) <= 0)
                return 1;
        }
        QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, first));
        run->click();
        if (!check(status->text().startsWith("Resolving remote model"),
                   "Start the actual service metadata request"))
            return 1;
        // Change identity before dispatching the pending network reply. No
        // artificial server or timing delay is needed for this boundary.
        if (change == 0)
            QMetaObject::invokeMethod(window, "openImage",
                                      Q_ARG(QString, next));
        else if (change == 1) {
            auto* models =
                    window->findChild<QComboBox*>("AnnotationModelFamily");
            if (!models || models->count() < 2) return 1;
            models->setCurrentIndex(models->currentIndex() == 0 ? 1 : 0);
        } else
            window->close();
        if (!check(waitFor(
                           [&] {
                               return status->text().contains("discarded") ||
                                      status->text().contains(
                                              " annotations on ");
                           },
                           35000) &&
                           status->text().contains("discarded"),
                   "Discard metadata after image/model/close identity changes"))
            return 1;
        for (const QString& path : {first, next})
            if (!check(readJson(QFileInfo(path).path() + "/" +
                                QFileInfo(path).completeBaseName() + ".json") ==
                               seed,
                       "Stale metadata must not change either annotation file"))
                return 1;
        window->show();
        if (!selectModel(window, "Remote Server", "remote-server")) return 1;
        confidence->setValue(.25);
        iou->setValue(.7);
        if (!check(predict(),
                   "Restart remote inference after discarded metadata"))
            return 1;
    }
    std::fprintf(stderr, "Official remote plugin workflow PASS\n");
    return 0;
}

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QTemporaryDir settingsDir;
    QTemporaryDir workDir;
    if (!settingsDir.isValid() || !workDir.isValid() || argc < 2 || argc > 5 ||
        (argc == 5 && QByteArray(argv[2]) != "--yolov8-seg" &&
         QByteArray(argv[2]) != "--yolo-seg" &&
         QByteArray(argv[2]) != "--yolo-pose" &&
         QByteArray(argv[2]) != "--yolo-face" &&
         QByteArray(argv[2]) != "--yolo-face-catalog" &&
         QByteArray(argv[2]) != "--yolo-obb" &&
         QByteArray(argv[2]) != "--yolo-world" &&
         QByteArray(argv[2]) != "--yolo-detect" &&
         QByteArray(argv[2]) != "--rtdetrv2" &&
         QByteArray(argv[2]) != "--sam-negative" &&
         QByteArray(argv[2]) != "--efficientvit-sam" &&
         QByteArray(argv[2]) != "--yolo-sam2" &&
         QByteArray(argv[2]) != "--yolo-resnet" &&
         QByteArray(argv[2]) != "--class-filter" &&
         QByteArray(argv[2]) != "--classifier"))
        return 2;
    const bool upnOnly = argc == 4 && QByteArray(argv[2]) == "--upn";
    const bool sam3PcsOnly = argc == 4 && QByteArray(argv[2]) == "--sam3-pcs";
    const bool gecoOnly = argc == 4 && QByteArray(argv[2]) == "--geco";
    const bool internimageOnly =
            argc == 4 && QByteArray(argv[2]) == "--internimage";
    const bool clrnetOnly = argc == 4 && QByteArray(argv[2]) == "--clrnet";
    const bool rtmdetPoseOnly =
            argc == 4 && QByteArray(argv[2]) == "--rtmdet-pose";
    const bool dwposeOnly = argc == 4 && QByteArray(argv[2]) == "--dwpose";
    const bool taggedV5 = argc >= 3 && QByteArray(argv[2]) == "--tagged-v5";
    const bool remoteMarksOnly =
            argc == 3 && QByteArray(argv[2]) == "--remote-marks";
    const bool remoteControlsOnly =
            argc == 3 && QByteArray(argv[2]) == "--remote-controls";
    const bool remoteOnly = argc == 4 && QByteArray(argv[2]) == "--remote";
    const bool taggedOnly =
            taggedV5 || (argc >= 3 && QByteArray(argv[2]) == "--tagged");
    const bool classifierOnly =
            (argc == 3 || argc == 5) && QByteArray(argv[2]) == "--classifier";
    const QString classifierFamily = argc == 5 && classifierOnly
                                             ? QString::fromLocal8Bit(argv[4])
                                             : QStringLiteral("yolo26n-cls");
    const QString classifierModel =
            classifierFamily + (argc == 5 ? "-f32.gguf" : "-q8_0.gguf");
    const bool ocrOnly = argc >= 3 && QByteArray(argv[2]) == "--ocr";
    const bool attributeOnly =
            argc >= 3 && QByteArray(argv[2]) == "--attribute";
    const bool wevisoneOnly = argc >= 3 && QByteArray(argv[2]) == "--wevisone";
    const bool florenceOnly = argc == 3 && QByteArray(argv[2]) == "--florence";
    const bool groundingOnly =
            argc == 3 && QByteArray(argv[2]) == "--grounding";
    const bool groundingHQOnly =
            (argc == 3 || argc == 4) && QByteArray(argv[2]) == "--grounding-hq";
    const bool efficientVitSamOnly =
            argc == 5 && QByteArray(argv[2]) == "--efficientvit-sam" &&
            (QByteArray(argv[3]) == "l0" || QByteArray(argv[3]) == "l1");
    const bool edgeSamClipOnly =
            argc == 4 && QByteArray(argv[2]) == "--edge-sam-clip";
    const bool edgeSamOnly = argc == 4 && QByteArray(argv[2]) == "--edge-sam";
    const bool samMed2dOnly = argc == 4 && QByteArray(argv[2]) == "--sam-med2d";
    const bool samMobileOnly =
            argc == 3 && QByteArray(argv[2]) == "--sam-mobile";
    const bool samOriginalOnly =
            argc == 4 && QByteArray(argv[2]) == "--sam-original";
    const bool samNegativeOnly = samMobileOnly || samOriginalOnly ||
                                 ((argc == 3 || argc == 5) &&
                                  QByteArray(argv[2]) == "--sam-negative");
    const QString samFamily =
            samMobileOnly     ? QStringLiteral("sam-mobile-source")
            : samOriginalOnly ? QString::fromLocal8Bit(argv[3])
            : samNegativeOnly && argc == 5
                    ? QString::fromLocal8Bit(argv[4])
                    : QStringLiteral("sam2.1_hiera_tiny");
    const bool samAutomaticOnly =
            argc == 3 && QByteArray(argv[2]) == "--sam-amg";
    const bool yolov8Seg = argc >= 3 && QByteArray(argv[2]) == "--yolov8-seg";
    const bool yoloPoseOnly = argc == 5 && QByteArray(argv[2]) == "--yolo-pose";
    const bool yoloFaceCatalogOnly =
            argc == 5 && QByteArray(argv[2]) == "--yolo-face-catalog";
    const bool yoloFaceOnly =
            yoloFaceCatalogOnly ||
            (argc == 5 && QByteArray(argv[2]) == "--yolo-face");
    const bool yoloObbOnly = argc == 5 && QByteArray(argv[2]) == "--yolo-obb";
    const bool yoloDetectOnly =
            argc == 5 && QByteArray(argv[2]) == "--yolo-detect";
    const bool yoloResnetOnly =
            argc == 5 && QByteArray(argv[2]) == "--yolo-resnet";
    const auto* yoloResnet =
            yoloResnetOnly ? aicore_yolo_detect_classify_pipeline_by_id(argv[4])
                           : nullptr;
    if (yoloResnetOnly && !yoloResnet) return 2;
    const bool yoloSam2Only = argc == 5 && QByteArray(argv[2]) == "--yolo-sam2";
    const auto* yoloSam2 =
            yoloSam2Only ? aicore_yolo_sam2_pipeline_by_id(argv[4]) : nullptr;
    if (yoloSam2Only && !yoloSam2) return 2;
    const bool yoloMobileSamOnly =
            argc == 4 && QByteArray(argv[2]) == "--yolo-mobile-sam";
    const bool yoloWorldOnly =
            argc == 5 && QByteArray(argv[2]) == "--yolo-world";
    const bool yoloSegOnly =
            yolov8Seg || (argc >= 3 && QByteArray(argv[2]) == "--yolo-seg");
    const auto* obbTracking =
            yoloObbOnly ? aicore_yolo_tracking_pipeline_by_id(argv[4])
                        : nullptr;
    const QString yoloSegFamily = argc == 5   ? QString::fromLocal8Bit(argv[4])
                                  : yolov8Seg ? QStringLiteral("yolov8s-seg")
                                              : QStringLiteral("yolo26s-seg");
    const bool rtdetrOnly = argc == 5 && QByteArray(argv[2]) == "--rtdetrv2";
    const QString rtdetrFamily =
            rtdetrOnly ? QString::fromLocal8Bit(argv[4]) : QString();
    const bool dfineSegOnly = argc == 3 && QByteArray(argv[2]) == "--dfine-seg";
    const bool classFilterOnly =
            argc == 5 && QByteArray(argv[2]) == "--class-filter";
    const QString classFilterFile =
            classFilterOnly ? QString::fromLocal8Bit(argv[4]) : QString();
    const bool scrfdOnly = argc == 3 && QByteArray(argv[2]) == "--scrfd";
    const bool rmbgOnly =
            (argc == 3 || argc == 4) && QByteArray(argv[2]) == "--rmbg";
    const QByteArray rmbgFilename =
            rmbgOnly && argc == 4 ? QByteArray(argv[3])
                                  : QByteArray("bria-rmbg-1.4-source-f32.gguf");
    const bool explicitMode =
            upnOnly || sam3PcsOnly || gecoOnly || internimageOnly ||
            clrnetOnly || rtmdetPoseOnly || dwposeOnly || taggedOnly ||
            classifierOnly || ocrOnly || attributeOnly || wevisoneOnly ||
            florenceOnly || groundingOnly || groundingHQOnly || samMed2dOnly ||
            edgeSamOnly || edgeSamClipOnly || efficientVitSamOnly ||
            samNegativeOnly || samAutomaticOnly || classFilterOnly ||
            dfineSegOnly || rtdetrOnly || scrfdOnly || rmbgOnly ||
            yoloSegOnly || yoloPoseOnly || yoloFaceOnly || yoloObbOnly ||
            yoloWorldOnly || yoloDetectOnly || remoteOnly ||
            remoteControlsOnly || remoteMarksOnly || yoloSam2Only ||
            yoloMobileSamOnly || yoloResnetOnly;
    if (argc >= 3 && !explicitMode) return 2;
    QJsonObject sourceFixture;
    if (upnOnly || sam3PcsOnly || gecoOnly || internimageOnly || clrnetOnly ||
        rtmdetPoseOnly || dwposeOnly || samMed2dOnly || edgeSamOnly ||
        edgeSamClipOnly || efficientVitSamOnly) {
        const QString path =
                QString::fromLocal8Bit(argv[efficientVitSamOnly ? 4 : 3]);
        if (!QFileInfo::exists(path)) {
            std::fprintf(stderr, "SKIP: missing source reference fixture %s\n",
                         path.toLocal8Bit().constData());
            return 77;
        }
        sourceFixture = readJson(path);
        if (!check(!sourceFixture.isEmpty(),
                   "Source reference fixture is a nonempty JSON object"))
            return 1;
    }
    QCoreApplication::setOrganizationName(QStringLiteral("ACloudViewerTests"));
    QCoreApplication::setApplicationName(QStringLiteral("qAnyLabelingRunPath"));
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settingsDir.path());
    const auto remoteFixture =
            remoteOnly ? readJson(QString::fromLocal8Bit(argv[3]))
                       : QJsonObject();
    if (remoteOnly) {
        if (remoteFixture.isEmpty()) return 2;
        QSettings settings;
        settings.setValue("qAnyLabeling/remoteServerUrl",
                          remoteFixture.value("url").toString());
        settings.setValue("qAnyLabeling/remoteServerApiKey",
                          remoteFixture.value("token").toString());
        settings.setValue("qAnyLabeling/remoteServerModel",
                          remoteFixture.value("model").toString());
        settings.setValue("qAnyLabeling/autoSave", true);
    }

    const QString root = dataRoot() + QStringLiteral("/extract/");
    const QString ramModel =
            QStringLiteral("ram_plus_swin_large_14m-q8_0.gguf");
    const QString relModel = QStringLiteral("relsgg-vits16plus-q8_0.gguf");
    const QString demo = root + QStringLiteral("ram_datasets/demo/demo1.jpg");
    const QString horse =
            root + QStringLiteral("relate_datasets/demo_images/horse.jpg");
    const QStringList required =
            upnOnly || sam3PcsOnly || gecoOnly || internimageOnly ||
                            clrnetOnly || rtmdetPoseOnly || dwposeOnly ||
                            samMed2dOnly || edgeSamOnly || edgeSamClipOnly ||
                            efficientVitSamOnly || remoteOnly ||
                            remoteControlsOnly || remoteMarksOnly
                    ? QStringList{}
            : yoloResnetOnly
                    ? QStringList{catalogWeight(yoloResnet->detector_filename,
                                                aicore_yolo_model_cache_dir,
                                                aicore_yolo_free_buffer),
                                  catalogWeight(yoloResnet->classifier_filename,
                                                aicore_yolo_model_cache_dir,
                                                aicore_yolo_free_buffer),
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : yoloSam2Only
                    ? QStringList{catalogWeight(yoloSam2->detector_filename,
                                                aicore_yolo_model_cache_dir,
                                                aicore_yolo_free_buffer),
                                  catalogWeight(yoloSam2->segmenter_filename,
                                                aicore_sam3_model_cache_dir,
                                                aicore_sam3_free_buffer),
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : yoloMobileSamOnly
                    ? QStringList{catalogWeight("yolov5s-source-f32.gguf",
                                                aicore_yolo_model_cache_dir,
                                                aicore_yolo_free_buffer),
                                  catalogWeight("sam-mobile-source-f32.gguf",
                                                aicore_sam3_model_cache_dir,
                                                aicore_sam3_free_buffer),
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : rmbgOnly  ? QStringList{catalogWeight(rmbgFilename.constData(),
                                                    aicore_rmbg_model_cache_dir,
                                                    aicore_rmbg_free_buffer),
                                     root + "objects_detection_data/images/"
                                             "bus.jpg"}
            : scrfdOnly ? QStringList{catalogWeight(
                                              "scrfd_10g_bnkps-f32.gguf",
                                              aicore_facedetect_model_cache_dir,
                                              aicore_facedetect_free_buffer),
                                      root + "friends_faces/query/friends1.jpg"}
            : yoloFaceOnly
                    ? QStringList{yoloFaceCatalogOnly
                                          ? catalogWeight(
                                                    (yoloSegFamily +
                                                     "-f32.gguf")
                                                            .toUtf8()
                                                            .constData(),
                                                    aicore_yolo_model_cache_dir,
                                                    aicore_yolo_free_buffer)
                                          : QString::fromLocal8Bit(argv[4]),
                                  root + "friends_faces/query/friends1.jpg"}
            : yoloSegOnly || yoloPoseOnly || yoloObbOnly || yoloWorldOnly ||
                            yoloDetectOnly
                    ? QStringList{catalogWeight(
                                          obbTracking
                                                  ? obbTracking
                                                            ->detector_filename
                                                  : (yoloSegFamily +
                                                     "-f32.gguf")
                                                            .toUtf8()
                                                            .constData(),
                                          aicore_yolo_model_cache_dir,
                                          aicore_yolo_free_buffer),
                                  yoloSegFamily == "doclayout_yolo-source"
                                          ? root + "doclayout_examples/"
                                                   "academic.jpg"
                                  : yoloObbOnly
                                          ? root + "framework_references/"
                                                   "xanylabeling/demo_obb.png"
                                          : ecvTestDataRepository::findDatasetFile(
                                                    ecvTestDataRepository::Dataset::
                                                            ObjectsDetection,
                                                    QStringLiteral("bus.jpg"))}
            : classFilterOnly
                    ? QStringList{classFilterFile.startsWith("rfdetr-")
                                          ? catalogWeight(
                                                    classFilterFile.toUtf8()
                                                            .constData(),
                                                    aicore_rfdetr_model_cache_dir,
                                                    aicore_rfdetr_free_buffer)
                                          : catalogWeight(
                                                    classFilterFile.toUtf8()
                                                            .constData(),
                                                    aicore_dfine_model_cache_dir,
                                                    aicore_dfine_free_buffer),
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : dfineSegOnly || rtdetrOnly
                    ? QStringList{catalogWeight(
                                          (rtdetrOnly
                                                   ? rtdetrFamily +
                                                             "-source-f32.gguf"
                                                   : QString("dfine_seg_n_coco."
                                                             "gguf"))
                                                  .toUtf8()
                                                  .constData(),
                                          aicore_dfine_model_cache_dir,
                                          aicore_dfine_free_buffer),
                                  rtdetrFamily.startsWith("rio_detr_")
                                          ? root + "framework_references/"
                                                   "xanylabeling/demo_obb.png"
                                          : ecvTestDataRepository::findDatasetFile(
                                                    ecvTestDataRepository::Dataset::
                                                            ObjectsDetection,
                                                    QStringLiteral("bus.jpg"))}
            : samNegativeOnly || samAutomaticOnly
                    ? QStringList{samNegativeOnly && argc == 5
                                          ? QString::fromLocal8Bit(argv[3])
                                          : catalogWeight(
                                                    (samFamily +
                                                     (samFamily.startsWith(
                                                              "sam-")
                                                              ? "-f32.gguf"
                                                              : "_q8_0.gguf"))
                                                            .toUtf8()
                                                            .constData(),
                                                    aicore_sam3_model_cache_dir,
                                                    aicore_sam3_free_buffer),
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : groundingHQOnly
                    ? QStringList{catalogWeight(
                                          "groundingdino-fused-f32.gguf",
                                          aicore_grounding_model_cache_dir,
                                          aicore_grounding_free_buffer),
                                  catalogWeight(
                                          "sam-hq-vit-l-source-q8-f32.gguf",
                                          aicore_sam3_model_cache_dir,
                                          aicore_sam3_free_buffer),
                                  ecvTestDataRepository::findDatasetFile(
                                          ecvTestDataRepository::Dataset::
                                                  ObjectsDetection,
                                          QStringLiteral("bus.jpg"))}
            : groundingOnly
                    ? QStringList{catalogWeight(
                                          "groundingdino-swint-source-q8-f32."
                                          "gguf",
                                          aicore_grounding_model_cache_dir,
                                          aicore_grounding_free_buffer),
                                  catalogWeight(
                                          "openvision-countgd-f32.gguf",
                                          aicore_grounding_model_cache_dir,
                                          aicore_grounding_free_buffer),
                                  catalogWeight("sam2.1_hiera_large_f16.gguf",
                                                aicore_sam3_model_cache_dir,
                                                aicore_sam3_free_buffer),
                                  ecvTestDataRepository::findDatasetFile(
                                          ecvTestDataRepository::Dataset::
                                                  ObjectsDetection,
                                          QStringLiteral("bus.jpg"))}
            : florenceOnly
                    ? QStringList{catalogWeight(
                                          "florence2-large-ft-f16.gguf",
                                          aicore_vision_language_model_cache_dir,
                                          aicore_vision_language_free_buffer),
                                  ecvTestDataRepository::findDatasetFile(
                                          ecvTestDataRepository::Dataset::
                                                  ObjectsDetection,
                                          QStringLiteral("bus.jpg"))}
            : wevisoneOnly
                    ? QStringList{wevisoneCatalogWeight(
                                          "wevisone-vlm-2b-q8_0.gguf"),
                                  wevisoneCatalogWeight(
                                          "mmproj-wevisone-vlm-2b-f16.gguf"),
                                  wevisoneCatalogWeight(
                                          "wevisone-mask-decoder-2b-f32.gguf"),
                                  root + "wevisone_vl_test_data/livingroom.jpg",
                                  root + "wevisone_vl_test_data/seabreeze.jpg"}
            : attributeOnly
                    ? QStringList{attributeCatalogWeight(
                                          "pulc-person-f32.gguf"),
                                  attributeCatalogWeight(
                                          "pulc-vehicle-f32.gguf"),
                                  ecvTestDataRepository::findDatasetFile(
                                          ecvTestDataRepository::Dataset::
                                                  ObjectsDetection,
                                          QStringLiteral("bus.jpg"))}
            : ocrOnly
                    ? QStringList{root + "ocr_models/ppocr-det-ch-q8_0.gguf",
                                  root + "ocr_models/ppocr-rec-en-q8_0.gguf",
                                  root + "ocr_models/pplcnet-layout-q8_0.gguf",
                                  root + "ppocr_testdata/scenes/ppocrv4_en.jpg"}
            : classifierOnly
                    ? QStringList{root + "yolo_models/" + classifierModel,
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : taggedV5
                    ? QStringList{root + "ram_models/"
                                         "ram_swin_large_14m-f32.gguf",
                                  root + "yolo_models/yolov5m-source-f32.gguf",
                                  root + "objects_detection_data/images/"
                                         "bus.jpg"}
            : taggedOnly
                    ? QStringList{root + "ram_models/" + ramModel, horse,
                                  root + "yolo_models/yolov8s-world-f16.gguf",
                                  root + "yolo_models/clip-ViT-B-32-f16.gguf"}
                    : QStringList{
                              root + QStringLiteral("ram_models/") + ramModel,
                              root + "ram_models/tag2text_swin_14m-q8_0.gguf",
                              root + QStringLiteral("relation_models/") +
                                      relModel,
                              demo, horse};
    for (const QString& needed : required) {
        if (!QFileInfo::exists(needed)) {
            std::fprintf(stderr, "%s: missing %s\n",
                         taggedOnly || classifierOnly || ocrOnly ||
                                         attributeOnly || wevisoneOnly ||
                                         classFilterOnly || dfineSegOnly ||
                                         rtdetrOnly || scrfdOnly || rmbgOnly ||
                                         yoloSegOnly || yoloPoseOnly ||
                                         yoloFaceOnly || yoloObbOnly ||
                                         yoloWorldOnly || yoloDetectOnly ||
                                         samNegativeOnly || samAutomaticOnly ||
                                         yoloSam2Only || yoloMobileSamOnly ||
                                         yoloResnetOnly
                                 ? "FAIL"
                                 : "SKIP",
                         needed.toLocal8Bit().constData());
            return taggedOnly || classifierOnly || ocrOnly || attributeOnly ||
                                   wevisoneOnly || classFilterOnly ||
                                   dfineSegOnly || rtdetrOnly || scrfdOnly ||
                                   rmbgOnly || yoloSegOnly || yoloPoseOnly ||
                                   yoloFaceOnly || yoloObbOnly ||
                                   yoloWorldOnly || yoloDetectOnly ||
                                   samNegativeOnly || samAutomaticOnly ||
                                   yoloSam2Only || yoloMobileSamOnly ||
                                   yoloResnetOnly
                           ? 1
                           : 77;
        }
        // This case switches the tagger during inference. Finish shared cache
        // verification first so the switch cannot target model preparation.
        if (taggedOnly && needed.endsWith(QStringLiteral(".gguf"))) {
            const ecvAssetIntegrity::Anchor anchor{
                    QCryptographicHash::Sha256,
                    ecvAssetIntegrity::PinnedDigest(
                            QFileInfo(needed).fileName())};
            if (!check(anchor.digestHex.size() == 64 &&
                               ecvAssetIntegrity::isVerified(
                                       needed, anchor, 1024 * 1024, true,
                                       ecvAssetIntegrity::OnMiss::DeepVerify),
                       "verify tagged inference dependencies"))
                return 1;
        }
    }

    // A tracking workspace builds its model picker during plugin startup.
    // Isolate its model cache before loading the plugin so the picker and the
    // test's staged checkpoint resolve through the same data root.
    QTemporaryDir trackingDataRoot;
    if (yoloObbOnly) {
        if (!check(trackingDataRoot.isValid(),
                   "Temporary YOLO tracking data root"))
            return 1;
        qputenv("CLOUDVIEWER_DATA_ROOT", trackingDataRoot.path().toUtf8());
    }

    QPluginLoader loader(QString::fromLocal8Bit(argv[1]));
    auto* plugin = qobject_cast<ccStdPluginInterface*>(loader.instance());
    if (!plugin)
        std::fprintf(stderr, "loader: %s\n",
                     loader.errorString().toLocal8Bit().constData());
    if (!check(plugin && plugin->getActions().size() == 1,
               "plugin failed to load"))
        return 1;
    plugin->getActions().first()->trigger();
    QApplication::processEvents();
    QMainWindow* window = nullptr;
    for (QWidget* widget : QApplication::topLevelWidgets())
        if (widget->objectName() == QStringLiteral("qAnyLabelingWorkspace"))
            window = qobject_cast<QMainWindow*>(widget);
    if (!check(window, "workspace window not found")) return 1;
    if (!check(waitFor(
                       [window]() {
                           const auto* models = window->findChild<QComboBox*>(
                                   "AnnotationModelFamily");
                           const auto* devices = window->findChild<QComboBox*>(
                                   "AnnotationBackend");
                           return models && models->count() > 0 && devices &&
                                  devices->count() > 0;
                       },
                       30000),
               "Deferred model and device catalogs are ready"))
        return 1;
    if (upnOnly) return runUPN(window, workDir, sourceFixture);
    if (sam3PcsOnly) return runSamPCS(window, workDir, sourceFixture);
    if (gecoOnly) return runGeCo(window, workDir, sourceFixture);
    if (internimageOnly) return runInternImage(window, workDir, sourceFixture);
    if (clrnetOnly)
        return runDwpose(window, workDir, sourceFixture, false, true);
    if (rtmdetPoseOnly) return runDwpose(window, workDir, sourceFixture, true);
    if (dwposeOnly) return runDwpose(window, workDir, sourceFixture);
    if (remoteControlsOnly) return runRemoteControls(window);
    if (remoteMarksOnly) return runRemoteMarks(window, workDir);
    if (remoteOnly) return runRemote(window, workDir, remoteFixture);
    if (taggedOnly)
        return runTagged(window, workDir, root,
                         argc == 4 ? QString::fromLocal8Bit(argv[3])
                                   : QStringLiteral("cpu"),
                         taggedV5);
    if (florenceOnly)
        return runFlorence(window, workDir, required[0], required[1]);
    if (groundingOnly) return runGrounding(window, workDir, required);
    if (groundingHQOnly)
        return runGroundingHQ(
                window, workDir, required,
                argc == 4 ? QString::fromLocal8Bit(argv[3]) : QString());
    if (samMed2dOnly || edgeSamOnly || edgeSamClipOnly || efficientVitSamOnly)
        return runSamSource(
                window, workDir, sourceFixture,
                efficientVitSamOnly
                        ? QStringLiteral("efficientvit-sam-%1-vit-h-source")
                                  .arg(QString::fromLocal8Bit(argv[3]))
                : edgeSamOnly || edgeSamClipOnly
                        ? QStringLiteral("edge-sam-source")
                        : QStringLiteral("sam-med2d-vit-b-source"));
    if (samNegativeOnly)
        return runSamNegative(window, workDir, required, samFamily, argc == 5);
    if (samAutomaticOnly) return runSamAutomatic(window, workDir, required);
    if (yoloResnetOnly)
        return runYoloResnet(plugin, window, workDir, required, *yoloResnet,
                             QString::fromLocal8Bit(argv[3]));
    if (yoloSam2Only)
        return runYoloSam2(window, workDir, required, *yoloSam2,
                           QString::fromLocal8Bit(argv[3]));
    if (yoloMobileSamOnly)
        return runYoloMobileSam(plugin, window, workDir, required,
                                QString::fromLocal8Bit(argv[3]));
    if (yoloFaceOnly)
        return runYoloFace(window, workDir, required,
                           QString::fromLocal8Bit(argv[3]),
                           yoloFaceCatalogOnly ? yoloSegFamily : QString());
    if (yoloSegOnly || yoloPoseOnly || yoloObbOnly || yoloWorldOnly ||
        yoloDetectOnly)
        return runYoloAnnotation(
                plugin, window, workDir, required,
                argc >= 4 ? QString::fromLocal8Bit(argv[3]) : QString(),
                yoloSegFamily);
    if (rtdetrOnly)
        return runDfineAnnotation(window, workDir, required, rtdetrFamily,
                                  QString::fromLocal8Bit(argv[3]));
    if (classFilterOnly)
        return runClassSelection(window, workDir, required, classFilterFile,
                                 QString::fromLocal8Bit(argv[3]));
    if (dfineSegOnly) return runDfineAnnotation(window, workDir, required);
    if (scrfdOnly) return runScrfd(window, workDir, required);
    if (rmbgOnly) return runRmbg(window, workDir, required);
    if (attributeOnly) {
        // Resolve every input while the shared data root is still active
        // (AICore catalog cache for the converted PULC weights, the shared
        // ObjectsDetection dataset for the real image), then pass them in
        // explicitly; missing inputs skip honestly instead of injecting
        // environment variables.
        const QString personWeights =
                attributeCatalogWeight("pulc-person-f32.gguf");
        const QString vehicleWeights =
                attributeCatalogWeight("pulc-vehicle-f32.gguf");
        const QString imageSource = ecvTestDataRepository::findDatasetFile(
                ecvTestDataRepository::Dataset::ObjectsDetection,
                QStringLiteral("bus.jpg"));
        if (personWeights.isEmpty() || vehicleWeights.isEmpty() ||
            !QFileInfo(personWeights).isFile() ||
            !QFileInfo(vehicleWeights).isFile()) {
            std::fprintf(stderr,
                         "SKIP: converted PULC weights missing at %s / %s; "
                         "generate them with the AICore attribute probe "
                         "before running this branch\n",
                         personWeights.toUtf8().constData(),
                         vehicleWeights.toUtf8().constData());
            return 77;
        }
        if (imageSource.isEmpty()) {
            std::fprintf(stderr,
                         "SKIP: the shared ObjectsDetection dataset "
                         "(bus.jpg) is not prepared\n");
            return 77;
        }
        return runAttribute(window, workDir,
                            argc == 4 ? QString::fromLocal8Bit(argv[3])
                                      : QStringLiteral("cpu"),
                            personWeights, vehicleWeights, imageSource);
    }
    if (classifierOnly)
        return runClassifier(
                window, workDir, root, classifierFamily, classifierModel,
                argc == 5 ? QString::fromLocal8Bit(argv[3]) : QString());
    if (wevisoneOnly)
        return runWeVisOne(window, workDir, root, required.first(),
                           argc == 4 ? QString::fromLocal8Bit(argv[3])
                                     : QStringLiteral("auto"));
    if (ocrOnly)
        return runOcr(window, workDir, root,
                      argc == 4 ? QString::fromLocal8Bit(argv[3])
                                : QStringLiteral("cpu"));

    // ---------------------------------------------------------------- RAM
    const QString ramImage = workDir.filePath(QStringLiteral("demo1.jpg"));
    if (!check(QFile::copy(demo, ramImage), "copy RAM sample")) return 1;
    {
        // A reviewed (checked) image: a model result that changes its tags
        // must send it back to unchecked, like upstream.
        QFile out(workDir.filePath(QStringLiteral("demo1.json")));
        if (!check(out.open(QIODevice::WriteOnly), "write RAM sidecar"))
            return 1;
        out.write(QJsonDocument(
                          QJsonObject{{QStringLiteral("version"),
                                       QStringLiteral("4.0.6")},
                                      {QStringLiteral("flags"), QJsonObject()},
                                      {QStringLiteral("shapes"), QJsonArray()},
                                      {QStringLiteral("checked"), true},
                                      {QStringLiteral("imagePath"),
                                       QStringLiteral("demo1.jpg")},
                                      {QStringLiteral("imageData"),
                                       QJsonValue::Null}})
                          .toJson());
    }
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, ramImage));
    QApplication::processEvents();
    if (!check(selectModel(window, QStringLiteral("ram_plus_swin_large_14m"),
                           ramModel),
               "RAM++ must be selectable in the model picker"))
        return 1;
    bool confidenceDisabled = false;
    for (auto* spin : window->findChildren<QDoubleSpinBox*>())
        if (!spin->isEnabled() &&
            spin->toolTip().contains(QStringLiteral("built-in thresholds")))
            confidenceDisabled = true;
    if (!check(confidenceDisabled,
               "RAM must disable the confidence control it does not use"))
        return 1;

    QString status;
    qint64 firstMs = 0, secondMs = 0;
    if (!check(runAndWait(window, &status, &firstMs), "RAM run did not finish"))
        return 1;
    const QString ramSidecar = workDir.filePath(QStringLiteral("demo1.json"));
    if (!check(waitFor([&]() { return QFileInfo::exists(ramSidecar); }, 20000),
               "RAM run must save the sidecar (auto-save)"))
        return 1;
    const QJsonObject ramDoc = readJson(ramSidecar);
    if (!check(!ramDoc.value(QStringLiteral("checked")).toBool(),
               "A tag-changing result must clear the checked flag"))
        return 1;
    const QJsonArray tags = ramDoc.value(QStringLiteral("tags")).toArray();
    if (!check(!tags.isEmpty() && tags.contains(QStringLiteral("couch")),
               "RAM tags must land in the sidecar 'tags' array"))
        return 1;
    if (!check(ramDoc.value(QStringLiteral("shapes")).toArray().isEmpty(),
               "RAM must not create object shapes"))
        return 1;
    auto* tagList =
            window->findChild<QFrame*>(QStringLiteral("imageTagsPanel"));
    QStringList shownTags;
    if (tagList)
        QMetaObject::invokeMethod(tagList, "tags",
                                  Q_RETURN_ARG(QStringList, shownTags));
    if (!check(tagList && shownTags.size() == tags.size(),
               "The image-tags strip must show exactly the stored tags"))
        return 1;
    std::fprintf(stdout, "RAM status: %s\n", status.toLocal8Bit().constData());

    if (!check(runAndWait(window, &status, &secondMs),
               "second RAM run did not finish"))
        return 1;
    if (!check(readJson(ramSidecar).value(QStringLiteral("tags")).toArray() ==
                       tags,
               "Re-running RAM must replace, not append, the tags"))
        return 1;
    std::fprintf(stdout,
                 "RAM run time: first=%lld ms (includes model load) "
                 "second=%lld ms\n",
                 static_cast<long long>(firstMs),
                 static_cast<long long>(secondMs));

    const QString firstTag = tags.first().toString();
    if (!check(setRamOptions(window, "zh", {}, {firstTag}) &&
                       runAndWait(window, &status, &secondMs) &&
                       readJson(ramSidecar)["tags"].toArray() ==
                               QJsonArray{annotationRamTag(firstTag, "zh")
                                                  .trimmed()},
               "RAM Chinese output and keep-only option reach the real worker "
               "and sidecar"))
        return 1;
    // Upstream has no permanent status-bar checkbox; the review state is
    // driven by the toggle_annotation_checked action.
    QAction* reviewed = nullptr;
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyShortcutId").toString() ==
            QLatin1String("toggle_annotation_checked"))
            reviewed = action;
    if (!check(reviewed, "review toggle action is exposed")) return 1;
    reviewed->trigger();
    if (!check(runAndWait(window, &status, &secondMs) &&
                       readJson(ramSidecar)["checked"].toBool(),
               "unchanged normalized Chinese tags preserve reviewed state"))
        return 1;
    QJsonArray withoutFirst = tags;
    withoutFirst.removeAt(0);
    if (!check(setRamOptions(window, "en", {firstTag}, {firstTag}) &&
                       runAndWait(window, &status, &secondMs) &&
                       readJson(ramSidecar)["tags"].toArray() == withoutFirst,
               "RAM delete-tags takes precedence over keep-only, matching "
               "upstream"))
        return 1;
    if (!check(setRamOptions(window, "en", {}, {"not a model label"}) &&
                       runAndWait(window, &status, &secondMs) &&
                       readJson(ramSidecar)["tags"].toArray().isEmpty(),
               "RAM empty filtered output clears previously saved tags"))
        return 1;
    if (!check(setRamOptions(window, "en", {}, {}) &&
                       runAndWait(window, &status, &secondMs) &&
                       readJson(ramSidecar)["tags"].toArray() == tags,
               "RAM clearing options restores embedded per-class thresholds "
               "and original tags"))
        return 1;

    // Tag2Text adds an image caption; it must survive auto-save and reload,
    // rather than existing only in the transient status message.
    if (!check(selectModel(window, "tag2text_swin_14m",
                           "tag2text_swin_14m-q8_0.gguf") &&
                       runAndWait(window, &status, &secondMs),
               "Tag2Text caption run completes"))
        return 1;
    const auto captionDoc = readJson(ramSidecar);
    const QString caption = captionDoc["description"].toString();
    if (!check(!caption.trimmed().isEmpty() &&
                       !captionDoc["tags"].toArray().isEmpty() &&
                       captionDoc["shapes"].toArray().isEmpty(),
               "Tag2Text saves its caption and tags without object shapes"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, ramImage));
    auto* captionEditor =
            window->findChild<QPlainTextEdit*>("AnnotationDescription");
    if (!check(captionEditor && captionEditor->toPlainText() == caption,
               "Tag2Text caption is visible after reloading the sidecar"))
        return 1;

    // ----------------------------------------------------------- Relate
    const QString relImage = workDir.filePath(QStringLiteral("horse.jpg"));
    if (!check(QFile::copy(horse, relImage), "copy relate sample")) return 1;
    const auto rectangle = [](const QString& label, double x1, double y1,
                              double x2, double y2) {
        return QJsonObject{
                {QStringLiteral("label"), label},
                {QStringLiteral("shape_type"), QStringLiteral("rectangle")},
                {QStringLiteral("points"),
                 QJsonArray{QJsonArray{x1, y1}, QJsonArray{x2, y2}}},
                {QStringLiteral("flags"), QJsonObject()}};
    };
    // Person and horse boxes YOLO26s q8_0 detects on this 1280x907 sample.
    const QJsonObject horseDoc{
            {QStringLiteral("version"), QStringLiteral("4.0.6")},
            {QStringLiteral("checked"), true},
            {QStringLiteral("flags"), QJsonObject()},
            {QStringLiteral("shapes"),
             QJsonArray{rectangle(QStringLiteral("person"), 475.3, 136.3, 643.8,
                                  626.1),
                        rectangle(QStringLiteral("horse"), 131.3, 315.7, 990.9,
                                  867.1)}},
            {QStringLiteral("imagePath"), QStringLiteral("horse.jpg")},
            {QStringLiteral("imageData"), QJsonValue::Null},
            {QStringLiteral("imageHeight"), 907},
            {QStringLiteral("imageWidth"), 1280}};
    const QString relSidecar = workDir.filePath(QStringLiteral("horse.json"));
    {
        QFile out(relSidecar);
        if (!check(out.open(QIODevice::WriteOnly), "write relate sidecar"))
            return 1;
        out.write(QJsonDocument(horseDoc).toJson());
    }
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, relImage));
    QApplication::processEvents();
    if (!check(selectModel(window, QStringLiteral("relsgg-vits16plus"),
                           relModel),
               "RelateAnything must be selectable in the model picker"))
        return 1;
    auto* objects = window->findChild<QListWidget*>(
            QStringLiteral("AnnotationObjects"));
    auto* relationTable = window->findChild<QTableWidget*>(
            QStringLiteral("AnnotationRelationTable"));
    if (!check(objects && objects->count() == 2 && relationTable,
               "relate sample must load two objects and the relation table"))
        return 1;

    // 1) one rectangle selected is not enough to run relate directly.
    //    Current contract (align d244541bad): the run fetches the missing
    //    detector files ("fetch what is missing", one file per round) and
    //    re-enters the detection stage; offline the fetch fails with an
    //    explicit message, and without a fetchable asset the window falls
    //    back to the actionable hint. The only forbidden outcome is a
    //    silent finish that ignores the missing dependency.
    objects->clearSelection();
    objects->item(0)->setSelected(true);
    QApplication::processEvents();
    const bool detectorCached = QFileInfo::exists(
            root + QStringLiteral("yolo_models/yoloe-26s-seg-pf-f16.gguf"));
    if (!detectorCached) {
        runAndWait(window, &status, nullptr);
        const bool actedOnMissingDependency =
                status.contains(QStringLiteral("at least two")) ||
                status.contains(QStringLiteral("download failed")) ||
                status.contains(QStringLiteral("relation"));
        if (!check(actedOnMissingDependency,
                   qPrintable(
                           QStringLiteral(
                                   "Run without two rectangles must fetch the "
                                   "detector or say what to do (status=\"%1\")")
                                   .arg(status))))
            return 1;
        // Offline the fetch fails before the detector stage; online it
        // succeeds and the stage proposes its own rectangles (the 1b
        // branch asserts that path on detector-cached machines).
        if (!check(relationTable->rowCount() == 0 ||
                           status.contains(QStringLiteral("relation")),
                   qPrintable(QStringLiteral("No direct edges from one "
                                             "rectangle without a "
                                             "detector stage (status=\"%1\")")
                                      .arg(status))))
            return 1;
    }

    // 1b) the detector stage: with nothing selected and the official
    //     detector cached, the run adds the detected objects as real
    //     rectangles and the edges refer to them.
    if (detectorCached) {
        objects->clearSelection();
        QApplication::processEvents();
        const int shapesBefore = objects->count();
        const bool detectorDone = runAndWait(window, &status, nullptr);
        if (!detectorDone || !status.contains(QStringLiteral("relation")))
            std::fprintf(stderr, "detector-stage status=[%s] done=%d\n",
                         status.toLocal8Bit().constData(), int(detectorDone));
        if (!check(detectorDone && status.contains(QStringLiteral("relation")),
                   "detector stage must report its relations"))
            return 1;
        std::fprintf(stdout, "Detector-stage status: %s\n",
                     status.toLocal8Bit().constData());
        if (!check(objects->count() > shapesBefore,
                   "the detector stage must add its objects as rectangles"))
            return 1;
        if (!check(relationTable->rowCount() >= 1,
                   "the detector stage must list at least one edge"))
            return 1;
        const QString detectedSubject = relationTable->item(0, 0)->text();
        const QString detectedObject = relationTable->item(0, 2)->text();
        std::fprintf(
                stdout, "Detector-stage edge: %s -[%s]-> %s\n",
                detectedSubject.toLocal8Bit().constData(),
                relationTable->item(0, 1)->text().toLocal8Bit().constData(),
                detectedObject.toLocal8Bit().constData());
        // Clicking the first edge selects its subject on the canvas, which
        // only works if the edge points at a real, newly added rectangle.
        QMetaObject::invokeMethod(relationTable, "cellClicked", Q_ARG(int, 0),
                                  Q_ARG(int, 0));
        QApplication::processEvents();
        if (!check(objects->selectedItems().size() == 1 &&
                           objects->row(objects->selectedItems().first()) >=
                                   shapesBefore,
                   "an edge of the detector stage must select one of the "
                   "added rectangles"))
            return 1;
        // The detected rectangles are real annotations, so auto-save wrote
        // them to the sidecar (that is the point of this stage).
        if (!check(readJson(relSidecar)
                                   .value(QStringLiteral("shapes"))
                                   .toArray()
                                   .size() > 2,
                   "the detector stage must save its rectangles in the "
                   "sidecar"))
            return 1;
    }
    // A cold successful dependency download also adds detector objects.
    // Restore the reviewed sample after either path before selecting its boxes.
    {
        QFile out(relSidecar);
        if (!check(out.open(QIODevice::WriteOnly),
                   "restore the relate sidecar"))
            return 1;
        out.write(QJsonDocument(horseDoc).toJson());
    }
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, ramImage));
    QApplication::processEvents();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, relImage));
    QApplication::processEvents();
    if (!check(objects->count() == 2,
               "the restored sample must have two objects again"))
        return 1;

    // 1c) the detector is a choice (as in the standalone plugin): pick an
    //     RF-DETR model in the Options popup and the stage runs with it.
    if (QFileInfo::exists(
                root + QStringLiteral("rfdetr_models/rfdetr-nano-f16.gguf"))) {
        if (auto* panel =
                    window->findChild<QWidget*>(QStringLiteral("AIModel")))
            panel->show();
        QApplication::processEvents();
        auto* optionsButton = window->findChild<QPushButton*>(
                QStringLiteral("AnnotationRelateOptions"));
        const auto chooseDetector = [&](const QString& file) {
            QTimer pick;
            pick.setInterval(50);
            QObject::connect(&pick, &QTimer::timeout, [&]() {
                for (QWidget* top : QApplication::topLevelWidgets()) {
                    if (top->objectName() !=
                                QStringLiteral("RelateOptionsDialog") ||
                        !top->isVisible())
                        continue;
                    if (auto* combo = top->findChild<QComboBox*>(
                                QStringLiteral("RelateDetector")))
                        combo->setCurrentIndex(combo->findData(file));
                    if (auto* ok = top->findChild<QPushButton*>(
                                QStringLiteral("RelateOptionsOk"))) {
                        pick.stop();
                        ok->click();
                        return;
                    }
                }
            });
            pick.start();
            optionsButton->click();
            pick.stop();
        };
        if (!check(optionsButton && optionsButton->isVisibleTo(window),
                   "the Options button must be visible for RelateAnything"))
            return 1;
        chooseDetector(QStringLiteral("rfdetr-nano-f16.gguf"));
        objects->clearSelection();
        QApplication::processEvents();
        const int before = objects->count();
        const bool ok = runAndWait(window, &status, nullptr);
        std::fprintf(stdout, "RF-DETR detector-stage status: %s\n",
                     status.toLocal8Bit().constData());
        if (!check(ok && status.contains(QStringLiteral("relation")) &&
                           objects->count() > before,
                   "the detector stage must run with the RF-DETR choice and "
                   "add its objects"))
            return 1;
        // YOLO-World is open vocabulary: the run bakes the official 497
        // object names through the CLIP text encoder before detecting.
        if (QFileInfo::exists(root +
                              QStringLiteral("yolo_models/yolov8s-worldv2-f16."
                                             "gguf")) &&
            QFileInfo::exists(root +
                              QStringLiteral("yolo_models/"
                                             "clip-ViT-B-32-f16.gguf"))) {
            chooseDetector(QStringLiteral("yolov8s-worldv2-f16.gguf"));
            objects->clearSelection();
            QApplication::processEvents();
            const int worldBefore = objects->count();
            const bool worldOk = runAndWait(window, &status, nullptr);
            std::fprintf(stdout, "YOLO-World detector-stage status: %s\n",
                         status.toLocal8Bit().constData());
            if (!check(worldOk && status.contains(QStringLiteral("relation")) &&
                               objects->count() > worldBefore,
                       "the detector stage must run with the YOLO-World "
                       "choice and add its objects"))
                return 1;
        }
        chooseDetector(QStringLiteral("yoloe-26s-seg-pf-f16.gguf"));
        {
            QFile out(relSidecar);
            if (!check(out.open(QIODevice::WriteOnly),
                       "restore the relate sidecar"))
                return 1;
            out.write(QJsonDocument(horseDoc).toJson());
        }
        QMetaObject::invokeMethod(window, "openImage",
                                  Q_ARG(QString, ramImage));
        QApplication::processEvents();
        QMetaObject::invokeMethod(window, "openImage",
                                  Q_ARG(QString, relImage));
        QApplication::processEvents();
        if (!check(objects->count() == 2,
                   "the restored sample must have two objects again"))
            return 1;
    }

    // 2) two rectangles selected: real inference.
    QWidget* canvas = findCanvas(window);
    if (!check(canvas, "canvas not found")) return 1;
    objects->selectAll();
    QApplication::processEvents();
    const QImage before = canvas->grab().toImage();
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains(QStringLiteral("relation")),
               "relate run must report its relations"))
        return 1;
    std::fprintf(stdout, "Relate status: %s\n",
                 status.toLocal8Bit().constData());
    if (!check(relationTable->rowCount() >= 1,
               "relate run must list at least one edge"))
        return 1;
    const QString subject = relationTable->item(0, 0)->text();
    const QString object = relationTable->item(0, 2)->text();
    const double score = relationTable->item(0, 4)->text().toDouble();
    std::fprintf(stdout, "Relate edge: %s -[%s %s]-> %s\n",
                 subject.toLocal8Bit().constData(),
                 relationTable->item(0, 1)->text().toLocal8Bit().constData(),
                 relationTable->item(0, 4)->text().toLocal8Bit().constData(),
                 object.toLocal8Bit().constData());
    if (!check(subject == QStringLiteral("person") &&
                       object == QStringLiteral("horse") && score >= 0.5,
               "person must relate to horse above the 0.5 floor"))
        return 1;
    if (!check(canvas->grab().toImage() != before,
               "the relation overlay must be painted on the canvas"))
        return 1;
    // Relations are display-only: the sidecar still has exactly two shapes.
    if (!check(readJson(relSidecar)
                                       .value(QStringLiteral("shapes"))
                                       .toArray()
                                       .size() == 2 &&
                       !readJson(relSidecar)
                                .contains(QStringLiteral("relations")),
               "relations must not be written to the sidecar"))
        return 1;

    // Display-only edges leave a reviewed image checked and unsaved.
    // Upstream has no status-bar checkbox; the reviewed state is carried
    // by the window title marker and the sidecar flag.
    if (!check(window->windowTitle().contains(
                       QStringLiteral("[Check Passed]")) &&
                       readJson(relSidecar)
                               .value(QStringLiteral("checked"))
                               .toBool(),
               "RelateAnything must not uncheck or rewrite a reviewed image"))
        return 1;

    // 3) clicking a row selects the subject box.
    QMetaObject::invokeMethod(relationTable, "cellClicked", Q_ARG(int, 0),
                              Q_ARG(int, 0));
    QApplication::processEvents();
    if (!check(objects->selectedItems().size() == 1 &&
                       objects->row(objects->selectedItems().first()) == 0,
               "clicking an edge must select its subject (the person box)"))
        return 1;

    // 4) Auto Run is refused up front for relate.
    QAction* autoRun = nullptr;
    for (QAction* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() ==
            QStringLiteral("auto_run"))
            autoRun = action;
    auto* statusLabel =
            window->findChild<QLabel*>(QStringLiteral("AnnotationStatus"));
    if (!check(autoRun && statusLabel, "Auto Run action not found")) return 1;
    // Auto Run is only enabled while the AI panel is open (Qt6 trigger
    // honors the enabled state), so show it the way the user does.
    for (auto* action : window->findChildren<QAction*>())
        if (action->property("qAnyToolbarId").toString() ==
            QStringLiteral("auto_label"))
            action->setChecked(true);
    QApplication::processEvents();
    statusLabel->setText(QString());
    autoRun->trigger();
    QApplication::processEvents();
    if (!check(statusLabel->text().contains(
                       QStringLiteral("not available in Auto Run")),
               "Auto Run must refuse RelateAnything with a reason"))
        return 1;

    // 4b) the Options popup: custom predicates are encoded by the relation
    //     model's own text student, so the run may only name those words.
    {
        auto* optionsButton = window->findChild<QPushButton*>(
                QStringLiteral("AnnotationRelateOptions"));
        // The AI panel starts hidden; show it the way the user does.
        if (auto* panel =
                    window->findChild<QWidget*>(QStringLiteral("AIModel")))
            panel->show();
        QApplication::processEvents();
        auto* runButton = window->findChild<QPushButton*>(
                QStringLiteral("AnnotationRunModel"));
        if (optionsButton && !optionsButton->isVisibleTo(window))
            std::fprintf(
                    stderr,
                    "options: hidden=%d  run visibleTo=%d  panel "
                    "visibleTo=%d  family=[%s]\n",
                    int(optionsButton->isHidden()),
                    int(runButton && runButton->isVisibleTo(window)),
                    int(window->findChild<QWidget*>(QStringLiteral("AIModel"))
                                ->isVisibleTo(window)),
                    window->findChild<QComboBox*>(
                                  QStringLiteral("AnnotationModelFamily"))
                            ->currentText()
                            .toLocal8Bit()
                            .constData());
        if (!check(optionsButton && optionsButton->isVisibleTo(window),
                   "the Options button must be visible for RelateAnything"))
            return 1;
        QTimer fill;
        fill.setInterval(50);
        QObject::connect(&fill, &QTimer::timeout, [&]() {
            for (QWidget* top : QApplication::topLevelWidgets()) {
                if (top->objectName() !=
                            QStringLiteral("RelateOptionsDialog") ||
                    !top->isVisible())
                    continue;
                if (auto* edit = top->findChild<QLineEdit*>(
                            QStringLiteral("RelatePredicates")))
                    edit->setText(QStringLiteral("riding | holding"));
                // The floor is lowered so the two words can surface.
                if (auto* floorBox = top->findChild<QDoubleSpinBox*>(
                            QStringLiteral("RelateRelationThreshold")))
                    floorBox->setValue(0.05);
                if (auto* ok = top->findChild<QPushButton*>(
                            QStringLiteral("RelateOptionsOk"))) {
                    fill.stop();
                    ok->click();
                    return;
                }
            }
        });
        fill.start();
        optionsButton->click();
        fill.stop();
        objects->selectAll();
        QApplication::processEvents();
        if (!check(runAndWait(window, &status, nullptr) &&
                           status.contains(QStringLiteral("relation")),
                   "a custom-predicate run must report its relations"))
            return 1;
        std::fprintf(stdout, "Custom-predicate status: %s\n",
                     status.toLocal8Bit().constData());
        bool onlyChosen = relationTable->rowCount() >= 1;
        for (int row = 0; row < relationTable->rowCount(); ++row) {
            const QString word = relationTable->item(row, 1)->text();
            std::fprintf(stdout, "  custom edge: %s\n",
                         word.toLocal8Bit().constData());
            onlyChosen = onlyChosen && (word == QStringLiteral("riding") ||
                                        word == QStringLiteral("holding"));
        }
        if (!check(onlyChosen,
                   "a custom vocabulary must restrict the edges to its "
                   "predicates"))
            return 1;
    }

    // 5) editing the shapes invalidates the index-based overlay.
    objects->selectAll();
    QApplication::processEvents();
    QKeyEvent del(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier);
    QCoreApplication::sendEvent(canvas, &del);
    QApplication::processEvents();
    if (!check(relationTable->rowCount() == 0,
               "deleting shapes must clear the stale relation table"))
        return 1;

    // 6) Auto Run with a tagging model over the whole folder: every image
    //    gets tags, and a tags-only result must not replace its shapes.
    const QString horseShapesBefore = QString::fromUtf8(
            QJsonDocument(readJson(relSidecar)
                                  .value(QStringLiteral("shapes"))
                                  .toArray())
                    .toJson(QJsonDocument::Compact));
    // Put two shapes back on horse.json so "kept" is observable.
    {
        QJsonObject doc = horseDoc;
        QFile out(relSidecar);
        if (!check(out.open(QIODevice::WriteOnly), "rewrite horse sidecar"))
            return 1;
        out.write(QJsonDocument(doc).toJson());
    }
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, ramImage));
    QApplication::processEvents();
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, relImage));
    QApplication::processEvents();
    if (!check(selectModel(window, QStringLiteral("ram_plus_swin_large_14m"),
                           ramModel),
               "RAM++ must be selectable for Auto Run"))
        return 1;
    // Accept the modal range dialog (all images) as soon as it appears.
    QTimer acceptRange;
    acceptRange.setInterval(50);
    QObject::connect(&acceptRange, &QTimer::timeout, [&]() {
        for (QWidget* top : QApplication::topLevelWidgets()) {
            if (top->objectName() !=
                        QStringLiteral("AnnotationBatchRangeDialog") ||
                !top->isVisible())
                continue;
            // The range starts at the current image; cover the whole folder.
            if (auto* from = top->findChild<QSpinBox*>(
                        QStringLiteral("AnnotationBatchFrom")))
                from->setValue(1);
            for (auto* button : top->findChildren<QPushButton*>())
                if (button->text() == QStringLiteral("Run")) {
                    button->click();
                    acceptRange.stop();
                    return;
                }
        }
    });
    acceptRange.start();
    statusLabel->setText(QString());
    autoRun->trigger();
    const bool finished = waitFor(
            [&]() {
                return statusLabel->text().startsWith(
                               QStringLiteral("Auto Run completed")) ||
                       statusLabel->text().startsWith(
                               QStringLiteral("Auto Run stopped"));
            },
            600000);
    acceptRange.stop();
    if (!finished || !statusLabel->text().startsWith(
                             QStringLiteral("Auto Run completed (2")))
        std::fprintf(stderr, "Auto Run status=[%s] files=%d finished=%d\n",
                     statusLabel->text().toLocal8Bit().constData(),
                     window->findChild<QListWidget*>(
                                   QStringLiteral("AnnotationFiles"))
                             ->count(),
                     int(finished));
    if (!check(finished && statusLabel->text().startsWith(
                                   QStringLiteral("Auto Run completed (2")),
               "Auto Run over two images must complete"))
        return 1;
    const QJsonObject ramBatch = readJson(ramSidecar);
    const QJsonObject horseBatch = readJson(relSidecar);
    if (!check(!ramBatch.value(QStringLiteral("tags")).toArray().isEmpty() &&
                       !horseBatch.value(QStringLiteral("tags"))
                                .toArray()
                                .isEmpty(),
               "Auto Run must write tags for every image in the range"))
        return 1;
    if (!check(horseBatch.value(QStringLiteral("shapes")).toArray().size() == 2,
               "A tags-only Auto Run result must keep the existing shapes"))
        return 1;
    if (!check(!horseBatch.value(QStringLiteral("checked")).toBool(),
               "Tags written by Auto Run must uncheck a reviewed image"))
        return 1;
    (void)horseShapesBefore;
    return 0;
}
