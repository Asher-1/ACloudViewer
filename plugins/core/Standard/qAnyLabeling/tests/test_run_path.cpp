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
#include <aicore/grounding_capi.h>
#include <aicore/sam3_capi.h>
#include <aicore/vision_language_capi.h>
#include <aicore/wevisone_capi.h>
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
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QMouseEvent>
#include <QPlainTextEdit>
#include <QPluginLoader>
#include <QPointer>
#include <QProgressDialog>
#include <QPushButton>
#include <QSettings>
#include <QSlider>
#include <QSpinBox>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <QTreeWidget>
#include <cstdio>
#include <functional>

#include "AnnotationTagging.h"
#include "ecvTestDataRepository.h"

namespace {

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
    if (familyIndex < 0) return false;
    models->setCurrentIndex(familyIndex);
    const int quantIndex = quant->findData(filename);
    const int cpuIndex = backend->findData(QStringLiteral("cpu"));
    if (quantIndex < 0 || cpuIndex < 0) return false;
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

// Click Run and wait until the status label changes to something other than
// the sentinel, i.e. the worker result has been handled by the window.
bool runAndWait(
        QMainWindow* window,
        QString* statusOut,
        qint64* msOut,
        const QString& buttonName = QStringLiteral("AnnotationRunModel")) {
    auto* status =
            window->findChild<QLabel*>(QStringLiteral("AnnotationStatus"));
    auto* run = window->findChild<QPushButton*>(buttonName);
    if (!status || !run) return false;
    const QString sentinel = QStringLiteral("<running>");
    status->setText(sentinel);
    QElapsedTimer timer;
    timer.start();
    // Status trajectory: the run path is event-driven, so the sequence of
    // status texts (not just the last one) is the diagnostic evidence.
    QString lastText = sentinel;
    std::fprintf(stderr, "[runAndWait] click: %s\n",
                 buttonName.toUtf8().constData());
    run->click();
    // "Running ...", "Downloading ..." and the download progress line
    // ("18.7 KB / 23.3 MB (0%)") are progress, not a result.
    const bool done = waitFor(
            [&]() {
                const QString text = status->text();
                if (text != lastText) {
                    lastText = text;
                    std::fprintf(stderr, "[runAndWait %lldms] status=\"%s\"\n",
                                 timer.elapsed(), text.toUtf8().constData());
                }
                return text != sentinel &&
                       !text.startsWith(QStringLiteral("Running")) &&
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
                       !skip->isHidden(),
               "OCR catalog layout picker defaults off and exposes skip "
               "detection"))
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
               "reload OCR selected-region fixture"))
        return 1;
    objects->item(0)->setSelected(true);
    objects->item(2)->setSelected(true);
    if (!check(runAndWait(window, &status, &elapsed,
                          "AnnotationOcrSkipDetection") &&
                       status.contains("text region"),
               "recognize selected custom-label region"))
        return 1;
    const auto updated = readJson(sidecar);
    const auto updatedShapes = updated["shapes"].toArray();
    const QJsonObject recognized = updatedShapes.first().toObject();
    const auto description = recognized.value("description");
    bool preserved = recognized.keys() == selected.keys();
    for (auto it = selected.constBegin(); it != selected.constEnd(); ++it)
        if (it.key() != "description")
            preserved &= recognized.value(it.key()) == it.value();
    if (!check(!description.toString().isEmpty() &&
                       description != "before recognition" && preserved &&
                       updatedShapes[1].toObject() == kept &&
                       updatedShapes[2].toObject() == locked &&
                       !updated["checked"].toBool(),
               "skip detection changes only the transcription, saves, and "
               "preserves score/geometry/metadata/unselected/locked shapes"))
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
    if (!check(runAndWait(window, &status, &elapsed) &&
                       readJson(sidecar)["shapes"].toArray() == detected,
               "normal Run after skip performs detection and replaces the old "
               "objects"))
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
                       readJson(sidecar)["shapes"].toArray() == detected,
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
              const QString& device) {
    const QString path = work.filePath(QStringLiteral("horse.jpg"));
    if (!check(QFile::copy(
                       root + QStringLiteral(
                                      "relate_datasets/demo_images/horse.jpg"),
                       path),
               "copy tagged detector fixture"))
        return 1;
    QMetaObject::invokeMethod(window, "openImage", Q_ARG(QString, path));
    if (!check(selectModel(window, "yolov8s-world", "yolov8s-world-f16.gguf"),
               "select YOLO-World"))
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
            QStringLiteral("ram_plus_swin_large_14m-q8_0.gguf"));
    if (!check(tagIndex > 0, "RAM++ catalog dependency")) return 1;
    tagger->setCurrentIndex(tagIndex);
    QLineEdit* text = nullptr;
    for (auto* field : window->findChildren<QLineEdit*>())
        if (field->placeholderText() ==
            QStringLiteral("Classes, comma separated"))
            text = field;
    if (!check(text, "world vocabulary field")) return 1;
    text->setText(QStringLiteral("person, horse"));
    auto* encoder = window->findChild<QComboBox*>("AnnotationTextEncoder");
    if (!check(encoder && encoder->findData(QStringLiteral(
                                  "clip-ViT-B-32-f16.gguf")) >= 0,
               "World text encoder"))
        return 1;
    encoder->setCurrentIndex(
            encoder->findData(QStringLiteral("clip-ViT-B-32-f16.gguf")));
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
    if (!check(!shapes.isEmpty() && document["tags"].toArray().isEmpty(),
               "object tags stay out of image-level tags"))
        return 1;
    for (const auto& value : shapes) {
        const auto shape = value.toObject();
        if (!check(!shape["description"].toString().isEmpty() &&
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
    if (!check(confidence, "World confidence is exposed")) return 1;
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
                  const QString& root) {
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
    if (!check(selectModel(window, "yolo26n-cls", "yolo26n-cls-q8_0.gguf"),
               "select classifier model"))
        return 1;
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
                const int index = combo ? combo->findText("yolo26n-cls") : -1;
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
    if (!check(QFile::copy(root + "yolo_models/yolo26n-cls-q8_0.gguf",
                           customPath),
               "copy custom classifier outside the model cache"))
        return 1;
    const bool imported =
            importCustomModel(window, "yolo26n-cls-q8_0.gguf", customPath);
    QString customStatus;
    if (!check(imported && runAndWait(window, &customStatus, nullptr) &&
                       readJson(sidecar)["flags"].toObject() == savedFlags &&
                       readJson(sidecar)["shapes"].toArray().size() == 1,
               "renamed user GGUF executes the original task and matches the "
               "catalog classifier")) {
        std::fprintf(stderr, "%s\n", customStatus.toUtf8().constData());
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
    if (!check(QFile::link(inputs[0], directory + "/" + detector) &&
                       QFile::link(
                               inputs[1],
                               directory + "/openvision-countgd-f32.gguf") &&
                       QFile::link(inputs[2],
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
    const auto segmented = readJson(sidecar)["shapes"].toArray();
    const auto polygon = segmented.last().toObject();
    if (!check(polygon["shape_type"] == "polygon" &&
                       polygon["label"] == "AUTOLABEL_OBJECT" &&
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
    const auto promptedShapes = readJson(sidecar)["shapes"].toArray();
    const auto prompted = promptedShapes.last().toObject();
    if (!check(prompted["shape_type"] == "rectangle" &&
                       prompted["label"] == "AUTOLABEL_OBJECT" &&
                       !prompted["score"].isDouble(),
               "Direct SAM2 prompting keeps the upstream unlabeled geometry"))
        return 1;
    output->setCurrentIndex(output->findData("rotation"));
    if (!check(output->currentData() == "rotation",
               "GroundingSAM2 exposes the upstream rotation output"))
        return 1;
    crop->setChecked(true);
    mouse(QEvent::MouseButtonPress, start, Qt::LeftButton, Qt::LeftButton);
    mouse(QEvent::MouseMove, end, Qt::NoButton, Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, end, Qt::LeftButton, Qt::NoButton);
    if (!check(runAndWait(window, &status, nullptr) &&
                       objects->count() == promptedShapes.size() + 1,
               "Cropping the drawn box appends a restored SAM2 mask"))
        return 1;
    const auto cropped = readJson(sidecar)["shapes"].toArray();
    const auto restored = cropped.last().toObject();
    const auto corners = restored["points"].toArray();
    if (!check(restored["shape_type"] == "rotation" &&
                       restored["label"] == "AUTOLABEL_OBJECT" &&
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

int runGroundingHQ(QMainWindow* window,
                   const QTemporaryDir& work,
                   const QStringList& inputs) {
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
    if (!check(QFile::link(inputs[0], directory + "/" + detector),
               "Stage original floating detector"))
        return 1;
    text->setText("bus");
    QString status;
    if (!check(runAndWait(window, &status, nullptr) && objects->count() == 0 &&
                       status.contains("Convert the local SAM model") &&
                       !status.contains("Downloading"),
               "Missing local SAM-HQ names the conversion destination"))
        return 1;
    if (!check(QFile::link(inputs[1], sam), "Stage local SAM-HQ conversion"))
        return 1;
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
    if (!check(runAndWait(window, &status, nullptr) && objects->count() == 2,
               "Cropped box prompting runs SAM-HQ directly"))
        return 1;
    const auto prompted = readJson(sidecar)["shapes"].toArray();
    if (!check(prompted[0] == detected[0] &&
                       prompted.last().toObject()["shape_type"] == "rotation" &&
                       prompted.last().toObject()["points"].toArray().size() ==
                               4,
               "SAM-HQ crop restoration preserves existing annotations"))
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
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains(directory + "/" + filename) &&
                       !status.contains("Downloading"),
               "Missing local Florence weights report the exact cache path"))
        return 1;
    QDir().mkpath(directory);
    if (!check(QFile::link(weights, directory + "/" + filename),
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
                 "Florence Run: catalog/local-error/detection/region/caption/"
                 "replace/save/required-prompt/stale-result PASS\n");
    return 0;
}

int runAttribute(QMainWindow* window,
                 const QTemporaryDir& work,
                 const QString& device,
                 const QString& personWeights,
                 const QString& vehicleWeights,
                 const QString& imageSource) {
    // Stage the local recipes only inside a temporary data root; the shared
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
    if (!check(selectModel(window, "PULC Person (local F32)",
                           "pulc-person-f32.gguf"),
               "The public local person recipe must appear in the picker"))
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
    if (!check(runAndWait(window, &status, nullptr) &&
                       status.contains(directory + "/pulc-person-f32.gguf") &&
                       !status.contains("Downloading"),
               "A missing local model must report its path and must not "
               "download"))
        return 1;
    QDir().mkpath(directory);
    if (!check(QFile::link(personWeights,
                           directory + "/pulc-person-f32.gguf") &&
                       QFile::link(vehicleWeights,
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
        if (!check(selectModel(window,
                               family == "person" ? "PULC Person (local F32)"
                                                  : "PULC Vehicle (local F32)",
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
    if (!check(selectModel(window, "PULC Vehicle (local F32)",
                           "pulc-vehicle-f32.gguf"),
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
    if (!check(selectModel(window, "PULC Person (local F32)",
                           "pulc-person-f32.gguf"),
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
    if (!check(selectModel(window, "PULC Vehicle (local F32)",
                           "pulc-vehicle-f32.gguf"),
               "Switch the context before the error test"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    if (!check(runAndWait(window, &status, nullptr),
               "Create the real vehicle context"))
        return 1;
    const auto beforeError = readJson(work.filePath("other.json"));
    const QString personPath = directory + "/pulc-person-f32.gguf";
    if (!check(QFile::rename(personPath, personPath + ".saved"),
               "Park the temporary recipe link"))
        return 1;
    {
        QFile corrupt(personPath);
        if (!check(corrupt.open(QIODevice::WriteOnly),
                   "Create the temporary invalid model"))
            return 1;
        corrupt.write("invalid GGUF");
    }
    if (!check(selectModel(window, "PULC Person (local F32)",
                           "pulc-person-f32.gguf"),
               "Select the invalid local model"))
        return 1;
    backend->setCurrentIndex(deviceIndex);
    if (!check(runAndWait(window, &status, nullptr) && !status.isEmpty() &&
                       !status.contains("attributes:") &&
                       !status.contains("Downloading") &&
                       readJson(work.filePath("other.json")) == beforeError,
               "A real model load failure releases the in-flight state and "
               "writes no document"))
        return 1;
    if (!check(QFile::remove(personPath) &&
                       QFile::rename(personPath + ".saved", personPath) &&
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
                 "picker/local-error/replace/attributes/save/switch/"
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

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QTemporaryDir settingsDir;
    QTemporaryDir workDir;
    if (!settingsDir.isValid() || !workDir.isValid() || (argc < 2 || argc > 4))
        return 2;
    const bool taggedOnly = argc >= 3 && QByteArray(argv[2]) == "--tagged";
    const bool classifierOnly =
            argc == 3 && QByteArray(argv[2]) == "--classifier";
    const bool ocrOnly = argc >= 3 && QByteArray(argv[2]) == "--ocr";
    const bool attributeOnly =
            argc >= 3 && QByteArray(argv[2]) == "--attribute";
    const bool wevisoneOnly = argc >= 3 && QByteArray(argv[2]) == "--wevisone";
    const bool florenceOnly = argc == 3 && QByteArray(argv[2]) == "--florence";
    const bool groundingOnly =
            argc == 3 && QByteArray(argv[2]) == "--grounding";
    const bool groundingHQOnly =
            argc == 3 && QByteArray(argv[2]) == "--grounding-hq";
    const bool explicitMode = taggedOnly || classifierOnly || ocrOnly ||
                              attributeOnly || wevisoneOnly || florenceOnly ||
                              groundingOnly || groundingHQOnly;
    if (argc >= 3 && !explicitMode) return 2;
    QCoreApplication::setOrganizationName(QStringLiteral("ACloudViewerTests"));
    QCoreApplication::setApplicationName(QStringLiteral("qAnyLabelingRunPath"));
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope,
                       settingsDir.path());

    const QString root = dataRoot() + QStringLiteral("/extract/");
    const QString ramModel =
            QStringLiteral("ram_plus_swin_large_14m-q8_0.gguf");
    const QString relModel = QStringLiteral("relsgg-vits16plus-q8_0.gguf");
    const QString demo = root + QStringLiteral("ram_datasets/demo/demo1.jpg");
    const QString horse =
            root + QStringLiteral("relate_datasets/demo_images/horse.jpg");
    const QStringList required =
            groundingHQOnly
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
                    ? QStringList{root + "yolo_models/yolo26n-cls-q8_0.gguf",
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
                                         attributeOnly || wevisoneOnly
                                 ? "FAIL"
                                 : "SKIP",
                         needed.toLocal8Bit().constData());
            return taggedOnly || classifierOnly || ocrOnly || attributeOnly ||
                                   wevisoneOnly
                           ? 1
                           : 77;
        }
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
    if (taggedOnly)
        return runTagged(window, workDir, root,
                         argc == 4 ? QString::fromLocal8Bit(argv[3])
                                   : QStringLiteral("cpu"));
    if (florenceOnly)
        return runFlorence(window, workDir, required[0], required[1]);
    if (groundingOnly) return runGrounding(window, workDir, required);
    if (groundingHQOnly) return runGroundingHQ(window, workDir, required);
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
    if (classifierOnly) return runClassifier(window, workDir, root);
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
