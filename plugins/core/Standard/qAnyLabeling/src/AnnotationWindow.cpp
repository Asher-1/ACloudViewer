// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "AnnotationWindow.h"

#include <QtCompat.h>
#include <aicore/aliked_capi.h>

#include <QAbstractItemModel>
#include <QAbstractItemView>
#include <QActionGroup>
#include <QApplication>
#include <QBuffer>
#include <QCheckBox>
#include <QClipboard>
#include <QCloseEvent>
#include <QColor>
#include <QColorDialog>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDirIterator>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QDragEnterEvent>
#include <QDragMoveEvent>
#include <QEvent>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontComboBox>
#include <QFormLayout>
#include <QFrame>
#include <QGraphicsOpacityEffect>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHash>
#include <QHeaderView>
#include <QImageReader>
#include <QInputDialog>
#include <QIntValidator>
#include <QJsonArray>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QLineF>
#include <QListWidget>
#include <QLockFile>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QMimeData>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QPixmap>
#include <QPlainTextEdit>
#include <QPointer>
#include <QPolygonF>
#include <QProgressBar>
#include <QProgressDialog>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QScopedValueRollback>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSet>
#include <QSettings>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QStatusBar>
#include <QStyleOptionFocusRect>
#include <QStylePainter>
#include <QSvgRenderer>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QTreeWidget>
#include <QUrl>
#include <QUuid>
#include <QVBoxLayout>
#include <QWidgetAction>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "AnnotationChatConfig.h"
#include "AnnotationConfig.h"
#include "AnnotationDocument.h"
#include "AnnotationImageTags.h"
#include "AnnotationLabelDialog.h"
#include "AnnotationLogging.h"
#include "AnnotationNavigator.h"
#include "AnnotationOrderedJson.h"
#include "AnnotationPopup.h"
#include "AnnotationTagging.h"
#include "AnnotationWindow.h"
#include "AnnotationYaml.h"
#include "ChatServiceClient.h"
#include "GroundingDinoApiClient.h"
#include "LocalChatEngine.h"
#include "LomaBridgeDialog.h"
#include "PointCloudWindow.h"
#include "PpocrDialog.h"
#include "RelateDetectors.h"
#include "RelateOptionsDialog.h"
#include "RemoteServerClient.h"
#include "RemoteServerDialog.h"
#include "Shortcuts/ecvKeySequences.h"
#include "UltralyticsTrainDialog.h"
#include "VideoAnnotationDialog.h"
#include "VideoFrameExtraction.h"
#include "VideoMaskImport.h"
#include "VideoSegmentExporter.h"
#include "VideoTab.h"
#include "WeVisOneLabeling.h"
#include "aicore/attribute_capi.h"
#include "aicore/deeplsd_capi.h"
#include "aicore/depth_capi.h"
#include "aicore/dfine_capi.h"
#include "aicore/facedetect_capi.h"
#include "aicore/gkd_capi.h"
#include "aicore/grounding_capi.h"
#include "aicore/model_catalog_capi.h"
#include "aicore/ocr_capi.h"
#include "aicore/relation_capi.h"
#include "aicore/rfdetr_capi.h"
#include "aicore/rmbg_capi.h"
#include "aicore/sam3_capi.h"
#include "aicore/tagging_capi.h"
#include "aicore/vision_language_capi.h"
#include "aicore/wevisone_capi.h"
#include "aicore/yolo_capi.h"
#include "ecvAICoreDeviceUiHelper.h"
#include "ecvAICoreUiHelper.h"
#include "ecvAssetIntegrity.h"
#include "ecvModelDownloader.h"
#include "ecvTestDataRepository.h"

namespace {
// QSet's iterator-range constructor needs Qt 5.14; removeDuplicates() is
// available on every supported Qt.
// Python truthiness of a JSON value (upstream `if shape_data.get(...)`).
bool jsonTruthy(const QJsonValue& value) {
    if (value.isUndefined() || value.isNull()) return false;
    if (value.isBool()) return value.toBool();
    if (value.isDouble()) return value.toDouble() != 0;
    if (value.isString()) return !value.toString().isEmpty();
    if (value.isArray()) return !value.toArray().isEmpty();
    return !value.toObject().isEmpty();
}
bool isAutoLabelingMark(const QString& label) {
    return label == QLatin1String("AUTOLABEL_OBJECT") ||
           label == QLatin1String("AUTOLABEL_ADD") ||
           label == QLatin1String("AUTOLABEL_REMOVE");
}
bool hasDuplicateNames(QStringList names) {
    return names.removeDuplicates() > 0;
}

const QStringList kImageFilters = {
        QStringLiteral("*.jpg"),  QStringLiteral("*.jpeg"),
        QStringLiteral("*.png"),  QStringLiteral("*.bmp"),
        QStringLiteral("*.webp"), QStringLiteral("*.tif"),
        QStringLiteral("*.tiff")};

QString imageFilter() {
    return QObject::tr("Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)");
}

bool acceptsImageDrop(const QMimeData* mime) {
    if (!mime->hasUrls()) return false;
    for (const QUrl& url : mime->urls()) {
        const QFileInfo info(url.toLocalFile());
        if (info.isDir() ||
            (info.isFile() &&
             info.suffix().compare(QStringLiteral("json"),
                                   Qt::CaseInsensitive) == 0) ||
            (info.isFile() && kImageFilters.contains(QStringLiteral("*.%1").arg(
                                      info.suffix().toLower()))))
            return true;
    }
    return false;
}

QString iconPath(const QString& name) {
    return QStringLiteral(":/CC/plugin/qAnyLabeling/images/") + name;
}

// Upstream widgets/panel.py:PanelCheckBox -- a QCheckBox that paints a 14px
// circular check glyph with a rounded hover/pressed backdrop instead of the
// native indicator. It stays a QCheckBox so the existing objectName probes
// (AnnotationDescriptionVisibility) keep resolving.
class PanelCheckBox : public QCheckBox {
public:
    explicit PanelCheckBox(QWidget* parent = nullptr) : QCheckBox(parent) {}

protected:
    bool hitButton(const QPoint& pos) const override {
        return rect().contains(pos);
    }
    void paintEvent(QPaintEvent*) override {
        QStylePainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        if (isEnabled() && (underMouse() || isDown())) {
            painter.setPen(Qt::NoPen);
            QColor backdrop = palette().color(QPalette::Highlight);
            backdrop.setAlpha(isDown() ? 70 : 40);
            painter.setBrush(backdrop);
            painter.drawRoundedRect(rect(), 6, 6);
        }
        const QRect glyph((width() - 14) / 2, (height() - 14) / 2, 14, 14);
        const QColor text = palette().color(QPalette::WindowText);
        const QColor primary = palette().color(QPalette::Highlight);
        QPen pen(isChecked() ? primary : text);
        pen.setWidthF(1.4);
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawEllipse(QRectF(glyph).adjusted(1, 1, -1, -1));
        if (isChecked()) {
            QPen checkPen(primary);
            checkPen.setWidthF(1.6);
            checkPen.setCapStyle(Qt::RoundCap);
            checkPen.setJoinStyle(Qt::RoundJoin);
            painter.setPen(checkPen);
            const qreal x = glyph.x();
            const qreal y = glyph.y();
            QPolygonF check;
            check << QPointF(x + 4.0, y + 7.2) << QPointF(x + 6.2, y + 9.6)
                  << QPointF(x + 10.2, y + 4.6);
            painter.drawPolyline(check);
        }
        if (hasFocus()) {
            QStyleOptionFocusRect focus;
            focus.initFrom(this);
            focus.rect = rect();
            painter.drawPrimitive(QStyle::PE_FrameFocusRect, focus);
        }
    }
};

// Upstream widgets/panel.py:HoverControl -- reveal a panel control only while
// the pointer is inside the panel, or while the control holds keyboard focus.
class HoverControl : public QObject {
public:
    HoverControl(QWidget* panel, QWidget* control)
        : QObject(panel), m_control(control) {
        m_effect = new QGraphicsOpacityEffect(control);
        m_effect->setOpacity(0.0);
        control->setGraphicsEffect(m_effect);
        panel->installEventFilter(this);
        control->installEventFilter(this);
    }

protected:
    bool eventFilter(QObject* obj, QEvent* event) override {
        if (obj == parent()) {
            if (event->type() == QEvent::Enter)
                m_hovered = true;
            else if (event->type() == QEvent::Leave ||
                     event->type() == QEvent::Hide)
                m_hovered = false;
            else
                return QObject::eventFilter(obj, event);
        } else if (event->type() != QEvent::FocusIn &&
                   event->type() != QEvent::FocusOut) {
            return QObject::eventFilter(obj, event);
        }
        const bool visible = m_hovered || m_control->hasFocus();
        m_effect->setOpacity(visible ? 1.0 : 0.0);
        return QObject::eventFilter(obj, event);
    }

private:
    QWidget* m_control;
    QGraphicsOpacityEffect* m_effect = nullptr;
    bool m_hovered = false;
};

// UserRole remains the image path; annotation review is an independent fact.
constexpr int kAnnotationCheckedRole = Qt::UserRole + 1;

QJsonValue normalizedChecked(const QJsonValue& value) {
    if (value.isString() && value.toString() == QStringLiteral("failed"))
        return value;
    return QJsonValue(value.isBool() && value.toBool());
}

// Upstream persists a relation as {subject_id, object_id, label, score} where
// the ids are the shapes' other_data["shape_id"] (uuid4().hex, assigned
// lazily when a shape joins a relation). Sidecars written before this schema
// carry subject_index/object_index instead; they resolve by position until the
// relation is edited.
QString newRelationShapeId() {
    return QUuid::createUuid().toString(QUuid::WithoutBraces).remove('-');
}

int relationShapeIndex(const QJsonObject& relation,
                       const QString& idKey,
                       const QString& indexKey,
                       const QHash<QString, int>& byId,
                       int count) {
    const QJsonValue id = relation.value(idKey);
    if (id.isString() && byId.contains(id.toString()))
        return byId.value(id.toString());
    const int index = relation.value(indexKey).toInt(-1);
    return index >= 0 && index < count ? index : -1;
}

QString relationLabel(const QJsonObject& relation) {
    const QJsonValue label = relation.value(QStringLiteral("label"));
    return label.isString()
                   ? label.toString()
                   : relation.value(QStringLiteral("predicate")).toString();
}

// Upstream _skip_export_status: a missing or non-reviewed sidecar counts as
// unchecked; "failed" is the third status of the review tri-state.
bool skipExportStatus(const QJsonObject& document,
                      bool skipUnchecked,
                      bool skipPassed,
                      bool skipFailed) {
    const QJsonValue checked =
            normalizedChecked(document.value(QStringLiteral("checked")));
    if (checked == QJsonValue(QStringLiteral("failed"))) return skipFailed;
    if (checked == QJsonValue(true)) return skipPassed;
    return skipUnchecked;
}

bool copyExportedImage(const QString& source, const QString& target) {
    QFile input(source);
    QSaveFile output(target);
    if (!input.open(QIODevice::ReadOnly) || !output.open(QIODevice::WriteOnly))
        return false;
    const QByteArray bytes = input.readAll();
    return output.write(bytes) == bytes.size() && output.commit();
}

// Upstream pop_up passes group_id/description/difficult/kie_linking with the
// label edit; they live in the shape's extra object (sidecar other_data).
AnnotationLabelContext labelContextFromExtra(const QJsonObject& extra) {
    AnnotationLabelContext context;
    const QJsonValue group = extra.value(QStringLiteral("group_id"));
    if (group.isDouble()) context.groupId = group.toInt();
    context.description = extra.value(QStringLiteral("description")).toString();
    context.difficult = extra.value(QStringLiteral("difficult")).toBool();
    context.kieLinking = extra.value(QStringLiteral("kie_linking")).toArray();
    return context;
}

void applyLabelContext(QJsonObject& extra,
                       const AnnotationLabelContext& context) {
    // Defaults are dropped from extra; AnnotationShape::toJson re-emits the
    // labelme-style default fields, while review_status stays implicit.
    if (context.groupId.isValid())
        extra.insert(QStringLiteral("group_id"), context.groupId.toInt());
    else
        extra.remove(QStringLiteral("group_id"));
    if (!context.description.isEmpty())
        extra.insert(QStringLiteral("description"), context.description);
    else
        extra.remove(QStringLiteral("description"));
    if (context.difficult)
        extra.insert(QStringLiteral("difficult"), true);
    else
        extra.remove(QStringLiteral("difficult"));
    if (!context.kieLinking.isEmpty())
        extra.insert(QStringLiteral("kie_linking"), context.kieLinking);
    else
        extra.remove(QStringLiteral("kie_linking"));
}

// Upstream _add_export_options: the checkboxes shared by the YOLO and VOC
// export dialogs.
struct ExportReviewOptions {
    QGridLayout* layout = nullptr;
    QCheckBox* includeImages = nullptr;
    QCheckBox* skipEmpty = nullptr;
    QCheckBox* skipUnchecked = nullptr;
    QCheckBox* skipPassed = nullptr;
    QCheckBox* skipFailed = nullptr;

    bool skipStatus(const QJsonObject& document) const {
        return skipExportStatus(document, skipUnchecked->isChecked(),
                                skipPassed->isChecked(),
                                skipFailed->isChecked());
    }
};

template <typename Owner>
ExportReviewOptions makeExportReviewOptions(QWidget* parent) {
    ExportReviewOptions options;
    options.layout = new QGridLayout;
    options.includeImages =
            new QCheckBox(Owner::tr("Save with images?"), parent);
    options.skipEmpty = new QCheckBox(Owner::tr("Skip empty labels?"), parent);
    options.skipUnchecked = new QCheckBox(Owner::tr("Skip unchecked?"), parent);
    options.skipPassed = new QCheckBox(Owner::tr("Skip passed?"), parent);
    options.skipFailed = new QCheckBox(Owner::tr("Skip failed?"), parent);
    options.layout->addWidget(options.includeImages, 0, 0);
    options.layout->addWidget(options.skipEmpty, 0, 1);
    options.layout->addWidget(options.skipUnchecked, 1, 0);
    options.layout->addWidget(options.skipPassed, 1, 1);
    options.layout->addWidget(options.skipFailed, 1, 2);
    return options;
}

bool annotationReviewed(const QListWidgetItem* item) {
    const QJsonValue checked = normalizedChecked(
            QJsonValue::fromVariant(item->data(kAnnotationCheckedRole)));
    return checked == QJsonValue(true) || checked == QJsonValue("failed");
}

void setFileReviewStatus(QListWidgetItem* item, const QJsonValue& value) {
    const QJsonValue checked = normalizedChecked(value);
    item->setData(kAnnotationCheckedRole, checked.toVariant());
    const bool passed = checked == QJsonValue(true);
    const bool failed = checked == QJsonValue("failed");
    item->setToolTip(item->data(Qt::UserRole).toString() + QLatin1Char('\n') +
                     (failed   ? QObject::tr("Check Failed")
                      : passed ? QObject::tr("Check Passed")
                               : QObject::tr("Unchecked")));
    QPixmap icon(12, 12);
    icon.fill(Qt::transparent);
    QPainter painter(&icon);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(failed   ? "#DE350B"
                            : passed ? "#22A06B"
                                     : "#8C98A4"));
    painter.drawEllipse(QRectF(1, 1, 10, 10));
    painter.end();
    item->setIcon(QIcon(icon));
}

QString quantization(const QString& filename) {
    if (filename == QStringLiteral("dfine_s_obj2coco.gguf"))
        return QStringLiteral("f32");
    const QString stem = QFileInfo(filename).completeBaseName();
    for (const QString& suffix :
         {QStringLiteral("dynamic-u8"), QStringLiteral("q8_0"),
          QStringLiteral("q4_0"), QStringLiteral("q4_1"),
          QStringLiteral("q4_K"), QStringLiteral("f16"), QStringLiteral("f32"),
          QStringLiteral("q8")}) {
        if (stem.endsWith(QLatin1Char('-') + suffix, Qt::CaseInsensitive) ||
            stem.endsWith(QLatin1Char('_') + suffix, Qt::CaseInsensitive))
            return suffix;
    }
    return stem.section(QLatin1Char('-'), -1);
}

// Pairing and defaults belong to the public OCR task recipe.
QString ocrDetPartner(const QString& recFilename) {
    const auto* preset =
            aicore_ocr_preset_by_rec_filename(recFilename.toUtf8().constData());
    return preset ? QString::fromUtf8(preset->det_stem) + QLatin1Char('-') +
                            quantization(recFilename) + QStringLiteral(".gguf")
                  : QString();
}

QString ocrClassifierPartner(const QString& recFilename) {
    const auto* preset =
            aicore_ocr_preset_by_rec_filename(recFilename.toUtf8().constData());
    return preset ? QString::fromUtf8(preset->cls_stem) + QLatin1Char('-') +
                            QStringLiteral("f32.gguf")
                  : QString();
}

QString modelFamily(const QString& filename) {
    const QString stem = QFileInfo(filename).completeBaseName();
    return stem.left(stem.size() - quantization(filename).size() - 1);
}

// Upstream widgets/panel.py:_PanelCorner. Masks the square corners of child
// widgets that paint over the panel's rounded border.
class AnnotationPanelCorner final : public QWidget {
public:
    explicit AnnotationPanelCorner(QWidget* parent) : QWidget(parent) {
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setAutoFillBackground(false);
        setStyleSheet(QStringLiteral("background: transparent; border: none;"));
    }

protected:
    void paintEvent(QPaintEvent*) override {
        auto* panel = qobject_cast<QFrame*>(parentWidget());
        if (!panel) return;
        const int radius = panel->property("panelRadius").toInt();
        QRectF rect(panel->rect());
        rect.translate(-x(), -y());
        QPainterPath rounded;
        rounded.addRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius,
                               radius);
        QPainterPath outside;
        outside.addRect(rect);
        outside.addPath(rounded);
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.fillPath(outside,
                         panel->parentWidget()
                                 ? panel->parentWidget()->palette().color(
                                           QPalette::Window)
                                 : palette().color(QPalette::Window));
        painter.setPen(
                QPen(panel->property("panelBorderColor").value<QColor>(), 1));
        painter.drawPath(rounded);
    }
};

// Upstream widgets/panel.py:RoundedPanel (radius 12, objectName sidebarPanel).
class AnnotationRoundedPanel final : public QFrame {
public:
    explicit AnnotationRoundedPanel(QWidget* parent = nullptr)
        : QFrame(parent) {
        setObjectName(QStringLiteral("sidebarPanel"));
        setProperty("panelRadius", 12);
        for (auto*& corner : m_corners)
            corner = new AnnotationPanelCorner(this);
    }

protected:
    void resizeEvent(QResizeEvent* event) override {
        QFrame::resizeEvent(event);
        const int size = property("panelRadius").toInt() + 2;
        const QPoint positions[4] = {QPoint(0, 0), QPoint(width() - size, 0),
                                     QPoint(0, height() - size),
                                     QPoint(width() - size, height() - size)};
        for (int i = 0; i < 4; ++i) {
            m_corners[i]->setGeometry(positions[i].x(), positions[i].y(), size,
                                      size);
            m_corners[i]->raise();
            m_corners[i]->update();
        }
    }

    void showEvent(QShowEvent* event) override {
        QFrame::showEvent(event);
        for (auto* corner : m_corners) corner->raise();
    }

private:
    QWidget* m_corners[4] = {nullptr, nullptr, nullptr, nullptr};
};

// Upstream canvas_adjustment.py:GridSettingsPopup. Keep this light popup
// independent of the workspace theme, as in the source widget.
class AnnotationGridPopup final : public QFrame {
public:
    explicit AnnotationGridPopup(QWidget* parent)
        : QFrame(parent,
                 Qt::Popup | Qt::FramelessWindowHint |
                         Qt::NoDropShadowWindowHint) {
        setAttribute(Qt::WA_TranslucentBackground);
        setObjectName(QStringLiteral("grid_settings_popup"));
    }
    int arrowY = 24;

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        QPainterPath rounded;
        rounded.addRoundedRect(QRectF(9.5, 0.5, width() - 10, height() - 1), 8,
                               8);
        QPainterPath arrow;
        QPolygonF points;
        points << QPointF(10, arrowY - 7) << QPointF(1, arrowY)
               << QPointF(10, arrowY + 7);
        arrow.addPolygon(points);
        painter.setPen(QColor(QStringLiteral("#d2d2d7")));
        painter.setBrush(Qt::white);
        painter.drawPath(rounded.united(arrow));
    }
};

// Upstream settings/dialog.py:_drag_offset -- frameless dialogs move by
// dragging the header strip.
class SettingsDragFilter final : public QObject {
public:
    SettingsDragFilter(QWidget* dialog, QObject* parent)
        : QObject(parent), m_dialog(dialog) {}

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() == QEvent::MouseButtonPress) {
            auto* mouse = static_cast<QMouseEvent*>(event);
            if (mouse->button() == Qt::LeftButton) {
                m_offset = qtCompatMouseEventGlobalPosInt(mouse) -
                           m_dialog->frameGeometry().topLeft();
                m_dragging = true;
                return true;
            }
        } else if (event->type() == QEvent::MouseMove && m_dragging) {
            auto* mouse = static_cast<QMouseEvent*>(event);
            if (mouse->buttons() & Qt::LeftButton) {
                m_dialog->move(qtCompatMouseEventGlobalPosInt(mouse) -
                               m_offset);
                return true;
            }
        } else if (event->type() == QEvent::MouseButtonRelease) {
            m_dragging = false;
            return true;
        }
        return QObject::eventFilter(watched, event);
    }

private:
    QWidget* m_dialog;
    QPoint m_offset;
    bool m_dragging = false;
};

// Upstream utils/qt.py:on_thumbnail_click -- any press closes the preview.
class ThumbnailCloseFilter final : public QObject {
public:
    explicit ThumbnailCloseFilter(QDialog* dialog)
        : QObject(dialog), m_dialog(dialog) {}

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() == QEvent::MouseButtonPress) {
            m_dialog->accept();
            return true;
        }
        return QObject::eventFilter(watched, event);
    }

private:
    QDialog* m_dialog;
};
}  // namespace

AnnotationWindow::AnnotationWindow(QWidget* parent) : QMainWindow(parent) {
    setObjectName(QStringLiteral("qAnyLabelingWorkspace"));
    setWindowTitle(tr("X-AnyLabeling Annotation"));
    setMinimumSize(900, 600);
    resize(1320, 820);
    // Upstream label_widget.py _ui_resize_timer: the UI density is re-derived
    // 100 ms after the last resize event settles.
    m_baseFont = font();
    m_uiResizeTimer = new QTimer(this);
    m_uiResizeTimer->setSingleShot(true);
    m_uiResizeTimer->setInterval(100);
    connect(m_uiResizeTimer, &QTimer::timeout, this,
            &AnnotationWindow::updateUiDensity);
    setAcceptDrops(true);
    qApp->installEventFilter(this);
    // Surface the shared repository's transport detail for the Use Test
    // Data preparation in the application console (guarded to the
    // preparation window so unrelated dataset work stays silent here).
    connect(&ecvTestDataRepository::instance(),
            &ecvTestDataRepository::downloadLogMessage, this,
            [this](const QString& message) {
                if (m_testDataPreparation) qany_log::log(message);
            });
    // One lifetime-bound subscription, including synchronous cached extraction.
    connect(&ecvTestDataRepository::instance(),
            &ecvTestDataRepository::datasetReady, this,
            [this](bool ok, ecvTestDataRepository::Dataset kind) {
                if (!m_testDataPreparation ||
                    kind != ecvTestDataRepository::Dataset::AnyLabeling)
                    return;
                m_testDataPreparation = false;
                m_testDataAction->setEnabled(true);
                m_testDataButton->setEnabled(true);
                if (!ok) {
                    m_status->setText(
                            tr("Test data preparation failed (see console for "
                               "details)"));
                    return;
                }
                applyTestData(m_testDataTarget);
            });
    QSettings settings;
    settings.beginGroup(QStringLiteral("qAnyLabeling"));
    m_recentFiles =
            settings.value(QStringLiteral("recentFiles")).toStringList();
    m_directory = settings.value(QStringLiteral("lastDirectory")).toString();
    m_autoSave = settings.value(QStringLiteral("autoSave"),
                                annotationConfig::value("auto_save"))
                         .toBool();
    {
        const int saved =
                settings.value(QStringLiteral("relateProfile"), 0).toInt();
        const auto profile = saved == 1 ? RelateOptions::Profile::ImageDemo
                                        : RelateOptions::Profile::VideoReel;
        m_relateOptions = RelateOptions::forProfile(profile);
        if (settings.contains(QStringLiteral("relateRelationThreshold"))) {
            m_relateOptions.relationThreshold =
                    settings.value(QStringLiteral("relateRelationThreshold"))
                            .toFloat();
            m_relateOptions.spatialThreshold =
                    settings.value(QStringLiteral("relateSpatialThreshold"))
                            .toFloat();
            m_relateOptions.maxRelations =
                    settings.value(QStringLiteral("relateMaxRelations"), 8)
                            .toInt();
            m_relateOptions.maxSpatial =
                    settings.value(QStringLiteral("relateMaxSpatial"), 3)
                            .toInt();
            m_relateOptions.decompose =
                    settings.value(QStringLiteral("relateDecompose"), true)
                            .toBool();
            m_relateOptions.detectConfidence =
                    settings.value(QStringLiteral("relateDetectConfidence"), .2)
                            .toFloat();
            m_relateOptions.detectIou =
                    settings.value(QStringLiteral("relateDetectIou"), .5)
                            .toFloat();
            m_relateOptions.maxBoxFraction =
                    settings.value(QStringLiteral("relateMaxBoxFraction"), .85)
                            .toFloat();
            m_relateOptions.maxBoxes =
                    settings.value(QStringLiteral("relateMaxBoxes"), 24)
                            .toInt();
        }
        m_relateOptions.predicates =
                settings.value(QStringLiteral("relatePredicates")).toString();
        m_relateOptions.detector =
                settings.value(QStringLiteral("relateDetector")).toString();
        m_relateOptions.profile = m_relateOptions.matchedProfile();
    }
    m_saveWithImageData = settings.value(QStringLiteral("storeData"),
                                         annotationConfig::value("store_data"))
                                  .toBool();
    m_keepPreviousBrightness =
            settings.value(QStringLiteral("keepPreviousBrightness"),
                           annotationConfig::value("keep_prev_brightness"))
                    .toBool();
    m_keepPreviousContrast =
            settings.value(QStringLiteral("keepPreviousContrast"),
                           annotationConfig::value("keep_prev_contrast"))
                    .toBool();
    m_keepPreviousScale =
            settings.value(QStringLiteral("keepPreviousScale"),
                           annotationConfig::value("keep_prev_scale"))
                    .toBool();
    m_autoUseLastLabel =
            settings.value(QStringLiteral("autoUseLastLabel"),
                           annotationConfig::value("auto_use_last_label"))
                    .toBool();
    m_autoHighlightShape =
            settings.value(QStringLiteral("autoHighlightShape"),
                           annotationConfig::value("auto_highlight_shape"))
                    .toBool();
    m_autoSwitchToEditMode =
            settings.value(QStringLiteral("autoSwitchToEditMode"),
                           annotationConfig::value("auto_switch_to_edit_mode"))
                    .toBool();
    m_validateLabel = settings.value(QStringLiteral("validateLabel"),
                                     annotationConfig::value("validate_label"))
                              .toString();
    m_loggerLevel = settings.value(QStringLiteral("loggerLevel"),
                                   annotationConfig::value("logger_level"))
                            .toString();
    m_remoteModelId =
            settings.value(QStringLiteral("remoteServerModel")).toString();
    m_remoteTaskId =
            settings.value(QStringLiteral("remoteServerTask")).toString();
    m_exifScanEnabled =
            settings.value(QStringLiteral("exifScanEnabled"),
                           annotationConfig::value("exif_scan_enabled"))
                    .toBool();
    m_displayLabelPopup =
            settings.value(QStringLiteral("displayLabelPopup"),
                           annotationConfig::value("display_label_popup"))
                    .toBool();
    m_fileListCheckboxEditable =
            settings.value(QStringLiteral("fileListCheckboxEditable"),
                           annotationConfig::value(
                                   "file_list_checkbox_editable"))
                    .toBool();
    m_sortLabels = settings.value(QStringLiteral("sortLabels"),
                                  annotationConfig::value("sort_labels"))
                           .toBool();
    m_showLabelTextField =
            settings.value(QStringLiteral("showLabelTextField"),
                           annotationConfig::value("show_label_text_field"))
                    .toBool();
    m_labelCompletion =
            settings.value(QStringLiteral("labelCompletion"),
                           annotationConfig::value("label_completion"))
                    .toString();
    m_fitToContentColumn =
            settings.value(QStringLiteral("fitToContentColumn"),
                           annotationConfig::value("fit_to_content/column"))
                    .toBool();
    m_fitToContentRow =
            settings.value(QStringLiteral("fitToContentRow"),
                           annotationConfig::value("fit_to_content/row"))
                    .toBool();
    m_moveMode = settings.value(QStringLiteral("moveMode"),
                                annotationConfig::value("move_mode"))
                         .toString();
    m_fontFamily = settings.value(QStringLiteral("fontFamily"),
                                  annotationConfig::value("font_family"))
                           .toString();
    m_systemClipboard =
            settings.value(QStringLiteral("systemClipboard"),
                           annotationConfig::value("system_clipboard"))
                    .toBool();
    m_switchToChecked =
            settings.value(QStringLiteral("switchToChecked"),
                           annotationConfig::value("switch_to_checked"))
                    .toBool();
    m_defaultBrushRadius = std::clamp(
            settings.value(QStringLiteral("brushRadius"), 12).toInt(), 1, 200);
    m_defaultShapeOpacity = std::clamp(
            settings.value(QStringLiteral("shapeOpacity"), 100).toInt(), 0,
            100);
    m_defaultMaskOpacity = std::clamp(
            settings.value(QStringLiteral("maskOpacity"),
                           annotationConfig::value("canvas/mask/opacity"))
                    .toInt(),
            0, 255);
    m_magicDefaultThreshold = std::clamp(
            settings.value(QStringLiteral("magicWand/defaultThreshold"),
                           annotationConfig::value(
                                   "canvas/magic_wand/default_threshold"))
                    .toInt(),
            0, 255);
    m_magicDragSensitivity = std::max(
            0.1, settings.value(QStringLiteral("magicWand/dragSensitivity"),
                                annotationConfig::value(
                                        "canvas/magic_wand/drag_sensitivity"))
                         .toDouble());
    m_magicLuminanceWeight = std::clamp(
            settings.value(QStringLiteral("magicWand/luminanceWeight"),
                           annotationConfig::value(
                                   "canvas/magic_wand/luminance_weight"))
                    .toDouble(),
            0.0, 1.0);
    m_shapePointSize = std::clamp(
            settings.value(QStringLiteral("shape/pointSize"),
                           annotationConfig::value("shape/point_size"))
                    .toInt(),
            1, 64);
    m_shapeLineWidth = std::clamp(
            settings.value(QStringLiteral("shape/lineWidth"),
                           annotationConfig::value("shape/line_width"))
                    .toDouble(),
            0.5, 32.0);
    m_canvasEpsilon =
            std::clamp(settings.value(QStringLiteral("canvas/epsilon"),
                                      annotationConfig::value("canvas/epsilon"))
                               .toDouble(),
                       0.5, 100.0);
    m_doubleClickClose =
            settings.value(QStringLiteral("canvas/doubleClickClose"),
                           annotationConfig::value("canvas/double_click")
                                           .toString() ==
                                   QStringLiteral("close"))
                    .toBool();
    m_doubleClickEditLabel =
            settings.value(QStringLiteral("canvas/doubleClickEditLabel"),
                           annotationConfig::value(
                                   "canvas/double_click_edit_label"))
                    .toBool();
    m_numBackups = std::clamp(
            settings.value(QStringLiteral("canvas/numBackups"),
                           annotationConfig::value("canvas/num_backups"))
                    .toInt(),
            1, 1000);
    m_wheelRectangleEditing =
            settings.value(QStringLiteral("canvas/wheelRectangleEditing"),
                           annotationConfig::value(
                                   "canvas/wheel_rectangle_editing/enable"))
                    .toBool();
    m_wheelAdjustStep =
            std::clamp(settings.value(QStringLiteral("canvas/wheelAdjustStep"),
                                      annotationConfig::value(
                                              "canvas/wheel_rectangle_editing/"
                                              "adjust_step"))
                               .toDouble(),
                       0.1, 50.0);
    m_wheelScaleStep = std::clamp(
            settings.value(QStringLiteral("canvas/wheelScaleStep"),
                           annotationConfig::value(
                                   "canvas/wheel_rectangle_editing/scale_step"))
                    .toDouble(),
            0.001, 1.0);
    m_wheelNavigationMode =
            settings.value(QStringLiteral("canvas/wheelNavigationMode"),
                           annotationConfig::value(
                                   "canvas/wheel_navigation_mode"))
                    .toString();
    m_crosshairVisible =
            settings.value(QStringLiteral("canvas/crosshair/show"),
                           annotationConfig::value("canvas/crosshair/show"))
                    .toBool();
    m_crosshairWidth = std::clamp(
            settings.value(QStringLiteral("canvas/crosshair/width"),
                           annotationConfig::value("canvas/crosshair/width"))
                    .toDouble(),
            0.5, 16.0);
    m_crosshairColor = QColor(
            settings.value(QStringLiteral("canvas/crosshair/color"),
                           annotationConfig::value("canvas/crosshair/color"))
                    .toString());
    if (!m_crosshairColor.isValid()) m_crosshairColor = QColor("#00FF00");
    m_crosshairOpacity = std::clamp(
            settings.value(QStringLiteral("canvas/crosshair/opacity"),
                           annotationConfig::value("canvas/crosshair/opacity"))
                    .toDouble(),
            0.0, 1.0);
    m_rotationLargeIncrement = std::clamp(
            settings.value(QStringLiteral("canvas/rotation/largeIncrement"),
                           annotationConfig::value(
                                   "canvas/rotation/large_increment"))
                    .toDouble(),
            0.01, 45.0);
    m_rotationSmallIncrement = std::clamp(
            settings.value(QStringLiteral("canvas/rotation/smallIncrement"),
                           annotationConfig::value(
                                   "canvas/rotation/small_increment"))
                    .toDouble(),
            0.01, 10.0);
    m_resetOutOfBoundsRotation =
            settings.value(QStringLiteral("canvas/rotation/resetOutOfBounds"),
                           annotationConfig::value(
                                   "canvas/rotation/reset_out_of_bounds"))
                    .toBool();
    m_brushPointDistance = std::clamp(
            settings.value(QStringLiteral("canvas/brush/pointDistance"),
                           annotationConfig::value(
                                   "canvas/brush/point_distance"))
                    .toDouble(),
            0.0, 500.0);
    m_brushSimplifyEpsilon = std::clamp(
            settings.value(QStringLiteral("canvas/brush/simplifyEpsilon"),
                           annotationConfig::value(
                                   "canvas/brush/simplify_epsilon"))
                    .toDouble(),
            0.0, 100.0);
    m_brushMaxUndoSteps = std::clamp(
            settings.value(QStringLiteral("canvas/brush/maxUndoSteps"),
                           annotationConfig::value(
                                   "canvas/brush/max_undo_steps"))
                    .toInt(),
            1, 1000);
    m_brushMaxUndoMemoryMb = std::clamp(
            settings.value(QStringLiteral("canvas/brush/maxUndoMemoryMb"),
                           annotationConfig::value(
                                   "canvas/brush/max_undo_memory_mb"))
                    .toInt(),
            1, 4096);
    m_magicSimplifyEpsilon = std::clamp(
            settings.value(QStringLiteral("canvas/magicWand/simplifyEpsilon"),
                           annotationConfig::value(
                                   "canvas/magic_wand/simplify_epsilon"))
                    .toDouble(),
            0.0, 100.0);
    m_magicOpacity = std::clamp(
            settings.value(QStringLiteral("canvas/magicWand/opacity"),
                           annotationConfig::value("canvas/magic_wand/opacity"))
                    .toDouble(),
            0.0, 1.0);
    m_cuboidMinDepth = std::clamp(
            settings.value(QStringLiteral("canvas/cuboid/minDepth"),
                           annotationConfig::value("canvas/cuboid/min_depth"))
                    .toDouble(),
            0.0, 10000.0);
    const QJsonDocument digitDocument = QJsonDocument::fromJson(
            settings.value(QStringLiteral("digitShortcuts")).toByteArray());
    if (digitDocument.isObject()) {
        const QJsonObject shortcuts = digitDocument.object();
        for (auto it = shortcuts.constBegin(); it != shortcuts.constEnd();
             ++it) {
            bool ok = false;
            const int digit = it.key().toInt(&ok);
            const QJsonObject value = it.value().toObject();
            if (ok && digit >= 0 && digit <= 9 &&
                value.value(QStringLiteral("mode")).isString() &&
                value.value(QStringLiteral("label")).isString())
                m_digitShortcuts.insert(
                        digit,
                        qMakePair(
                                value.value(QStringLiteral("mode")).toString(),
                                value.value(QStringLiteral("label"))
                                        .toString()));
        }
    }
    m_ramTagMode =
            settings.value(QStringLiteral("ramTagMode"), QStringLiteral("en"))
                    .toString();
    if (m_ramTagMode != QStringLiteral("zh"))
        m_ramTagMode = QStringLiteral("en");
    m_ramDeleteTags =
            settings.value(QStringLiteral("ramDeleteTags")).toStringList();
    m_ramFilterTags =
            settings.value(QStringLiteral("ramFilterTags")).toStringList();
    settings.endGroup();
    createUi();
    createActions();
    restoreShortcuts();
    connect(m_canvas, &AnnotationCanvas::shapeFinished, this, [this](int) {
        if (!m_autoSwitchToEditMode || !m_tools) return;
        m_canvas->setTool(QStringLiteral("edit"));
        for (QAction* action : m_tools->actions()) {
            if (action->data().toString() == QStringLiteral("edit")) {
                action->setChecked(true);
                break;
            }
        }
        updateInstruction();
    });
    connect(m_canvas, &AnnotationCanvas::shapeDoubleClicked, this,
            [this](int) { editSelectedLabel(); });
    // Upstream relation_edit_requested / relation_delete_requested: both
    // carry an overlay row, resolved to the sidecar index on this side.
    connect(m_canvas, &AnnotationCanvas::relationEditRequested, this,
            [this](int row) { relationDialog(relationIndexAt(row)); });
    connect(m_canvas, &AnnotationCanvas::relationDeleteRequested, this,
            [this](int row) { deleteRelation(relationIndexAt(row)); });
    // The upstream workspace starts with the optional AI panel collapsed.
    // Keep the toolbar action available without consuming canvas height at
    // startup.
    m_labelLoopPopup = new AnnotationPopup(this);
    m_labelLoopPopup->setObjectName(QStringLiteral("AnnotationReviewPopup"));
    {
        // Source shape.* color group and move mode (defaults follow
        // xanylabeling_config.yaml).
        const QSettings persist;
        const auto readColor = [&persist](const QString& key,
                                          const QColor& fallback) {
            const QColor parsed =
                    QColor(persist.value(QStringLiteral("qAnyLabeling/") + key)
                                   .toString());
            return parsed.isValid() ? parsed : fallback;
        };
        const QString strategy =
                persist.value(QStringLiteral("qAnyLabeling/shapeColorStrategy"),
                              annotationConfig::value("shape_color"))
                        .toString();
        m_canvas->setShapeColorMode(
                strategy == QStringLiteral("manual")
                        ? AnnotationCanvas::ShapeColorMode::Manual
                        : AnnotationCanvas::ShapeColorMode::Auto);
        m_canvas->setDefaultShapeColor(
                readColor(QStringLiteral("defaultShapeColor"),
                          annotationConfig::color("default_shape_color")));
        m_canvas->setShiftAutoShapeColor(
                persist.value(QStringLiteral(
                                      "qAnyLabeling/shiftAutoShapeColor"),
                              0)
                        .toInt());
        m_canvas->setShapeStyleColors(
                readColor(QStringLiteral("shapeLineColor"),
                          annotationConfig::color("shape/line_color")),
                readColor(QStringLiteral("shapeFillColor"),
                          annotationConfig::color("shape/fill_color")),
                readColor(QStringLiteral("shapeVertexFillColor"),
                          annotationConfig::color("shape/vertex_fill_color")),
                readColor(QStringLiteral("shapeSelectLineColor"),
                          annotationConfig::color("shape/select_line_color")),
                readColor(QStringLiteral("shapeSelectFillColor"),
                          annotationConfig::color("shape/select_fill_color")),
                readColor(QStringLiteral("shapeHoverVertexFillColor"),
                          annotationConfig::color("shape/hvertex_fill_color")));
        if (!m_fontFamily.isEmpty()) setFont(QFont(m_fontFamily));
    }
    QTimer::singleShot(0, this, [this]() {
        // Cold-start: the model/device combos live in the hidden AI panel and
        // populateDeviceCombo() probes ggml backends (Vulkan/CUDA), which is
        // the dominant first-open cost on GPU hosts. Defer it off the ctor
        // critical path so the window appears immediately; it runs on the
        // first event-loop tick, before the user can open the AI panel.
        populateModels();
        if (m_modelPanel) m_modelPanel->hide();
    });

    m_thread = new QThread(this);
    m_worker = new AnnotationWorker;
    m_worker->moveToThread(m_thread);
    qRegisterMetaType<AnnotationInference>("AnnotationInference");
    qRegisterMetaType<AnnotationPrompt>("AnnotationPrompt");
    connect(this, &AnnotationWindow::inferenceRequested, m_worker,
            &AnnotationWorker::infer, Qt::QueuedConnection);
    connect(m_worker, &AnnotationWorker::finished, this,
            &AnnotationWindow::onInference, Qt::QueuedConnection);
    connect(m_thread, &QThread::finished, m_worker, &QObject::deleteLater);
    m_thread->start();

    m_downloader = new ecvModelDownloader(this);
    connect(m_downloader, &ecvModelDownloader::progress, this,
            [this](qint64 received, qint64 total) {
                updateDownloadProgress(received, total);
            });
    connect(m_downloader, &ecvModelDownloader::finished, this,
            [this](bool ok, const QString&) {
                m_downloadRow->hide();
                updateActionState();
                if (m_batchCancelRequested) {
                    finishBatch(tr("Auto Run cancelled (%1 images completed)")
                                        .arg(m_batchIndex));
                    return;
                }
                m_status->setText(ok ? tr("Model ready")
                                     : tr("Model download failed"));
                if (!ok && m_batchRunning)
                    finishBatch(tr("Auto Run stopped: model download failed"));
                if (ok && m_pendingPromptGeneration == m_generation &&
                    m_pendingPromptGeneration != 0) {
                    m_runAfterDownload = false;
                    runPromptPreview();
                    return;
                }
                if (!ok) m_pendingPromptGeneration = 0;
                if (ok && m_runAfterDownload &&
                    m_downloadGeneration == m_generation &&
                    m_downloadImagePath == m_imagePath &&
                    m_downloadFilename == m_quant->currentData().toString() &&
                    !m_image.isNull()) {
                    m_runAfterDownload = false;
                    runDetection();
                    if (!m_inferenceRunning && !m_downloader->isBusy())
                        m_automaticMasksRequested = false;
                    if (m_batchRunning && !m_inferenceRunning &&
                        !m_downloader->isBusy())
                        finishBatch(m_status->text());
                    return;
                }
                m_runAfterDownload = false;
                m_automaticMasksRequested = false;
                if (m_batchRunning && !m_inferenceRunning)
                    finishBatch(m_status->text());
            });
}

void AnnotationWindow::setAppInterface(ecvMainAppInterface* app) {
    m_app = app;
    if (m_videoDialog) {
        if (auto* tab = m_videoDialog->findChild<VideoTab*>())
            tab->setAppInterface(m_app);
    }
}

AnnotationWindow::~AnnotationWindow() {
    // Tearing down child QActions re-enters the shortcut registry, which
    // emits commandsChanged while this window's children are already
    // freed. Sever the instruction refresh before QWidget deletes them.
    disconnect(&ecvKeySequences::instance(), &ecvKeySequences::commandsChanged,
               this, nullptr);
    qApp->removeEventFilter(this);
    m_runAfterDownload = false;
    if (m_downloader && m_downloader->isBusy()) m_downloader->cancel();
    if (m_thread) {
        if (m_worker) m_worker->cancel();
        m_thread->quit();
        m_thread->wait();
    }
}

void AnnotationWindow::openImage(const QString& file) { openFile(file); }

// The Describe action runs the local vision model of the public llm catalog
// on the current image and stores the caption as the image-level
// description. The recommended row is selected for new requests; missing or
// unverified assets go through ChatServiceClient's shared verified path.
static QString vlmDescribeModel() {
    return LocalChatEngine::preferredVisionModel();
}

void AnnotationWindow::runVlmDescribe() {
    if (m_imagePath.isEmpty()) {
        m_status->setText(tr("Open an image before running AI Describe"));
        return;
    }
    if (!m_vlmDescribeClient) {
        m_vlmDescribeClient = new ChatServiceClient(this);
        connect(m_vlmDescribeClient, &ChatServiceClient::statusChanged,
                m_status, [this](const QString& message) {
                    if (m_vlmDescribeClient && m_vlmDescribeClient->busy())
                        m_status->setText(message);
                });
        connect(m_vlmDescribeClient, &ChatServiceClient::finished, this,
                [this](const QString& text, const QString& error) {
                    if (!error.isEmpty()) {
                        m_vlmDescribeQueue.clear();
                        m_vlmDescribeTargets.clear();
                        m_vlmDescribeDone = m_vlmDescribeTotal = 0;
                        if (m_vlmDescribeAction)
                            m_vlmDescribeAction->setEnabled(true);
                        m_status->setText(
                                tr("AI Describe failed: %1").arg(error));
                        return;
                    }
                    const QString caption = text.trimmed();
                    if (caption.isEmpty()) {
                        m_status->setText(tr("AI Describe returned no text"));
                        return;
                    }
                    if (!m_vlmDescribeTargets.isEmpty()) {
                        // Region pass: this reply belongs to the queue head,
                        // which runVlmDescribeNext drains before submitting
                        // the following crop.
                        const int index = m_vlmDescribeTargets.takeFirst();
                        m_vlmDescribeQueue.removeFirst();
                        if (index >= 0 && index < m_canvas->shapes().size())
                            m_canvas->setShapeDescription(index, caption);
                        ++m_vlmDescribeDone;
                        if (m_vlmDescribeAction)
                            m_vlmDescribeAction->setEnabled(true);
                        runVlmDescribeNext();
                        return;
                    }
                    if (m_document.value(QStringLiteral("description"))
                                .toString() != caption) {
                        m_document.insert(QStringLiteral("description"),
                                          caption);
                        updateDescriptionEditor();
                        setDirty(true);
                    }
                    if (m_vlmDescribeAction)
                        m_vlmDescribeAction->setEnabled(true);
                    m_status->setText(tr("AI Describe: %1").arg(caption));
                });
    }
    if (m_vlmDescribeClient->busy()) return;
    const QString model = vlmDescribeModel();
    if (model.isEmpty()) {
        m_status->setText(tr("The llm catalog has no local vision model"));
        return;
    }
    // Selected shapes describe each object through cropped views; no
    // selection keeps the image-level caption. One client serializes the
    // queue, so the region pass submits the first crop and the finished
    // handler chains the rest.
    m_vlmDescribeTargets.clear();
    m_vlmDescribeQueue.clear();
    const QSet<int> selected = m_canvas->selectedIndices();
    if (!selected.isEmpty()) {
        // qtCompatQVectorFromSet: the QVector iterator-range constructor was
        // added in Qt 5.14 and the focal lane (Qt 5.12) has no such overload
        // (CI cpu-focal: "no matching function for call to
        // QVector<int>::QVector(QSet<int>::const_iterator, ...)").
        QVector<int> targets = qtCompatQVectorFromSet(selected);
        std::sort(targets.begin(), targets.end());
        if (!m_vlmDescribeCrops) m_vlmDescribeCrops = new QTemporaryDir;
        if (!m_vlmDescribeCrops->isValid()) {
            m_status->setText(
                    tr("AI Describe: cannot create the crop directory"));
            return;
        }
        const QImage source = m_canvas->displayImage();
        for (const int index : targets) {
            if (index < 0 || index >= m_canvas->shapes().size()) continue;
            const AnnotationShape& shape = m_canvas->shapes()[index];
            QRectF bounds;
            if (!shape.points.isEmpty())
                bounds = QPolygonF(shape.points).boundingRect();
            else if (!shape.mask.isNull())
                bounds = QRectF(shape.mask.rect());
            if (!bounds.isValid() || bounds.isEmpty()) continue;
            const QRect crop = bounds.toAlignedRect().intersected(
                    QRect(0, 0, source.width(), source.height()));
            if (crop.isEmpty()) continue;
            const QString path = m_vlmDescribeCrops->filePath(
                    QStringLiteral("shape-%1.png").arg(index));
            if (!source.copy(crop).save(path, "PNG")) continue;
            m_vlmDescribeQueue.append({index, path});
            m_vlmDescribeTargets.append(index);
        }
        if (m_vlmDescribeQueue.isEmpty()) {
            m_status->setText(
                    tr("AI Describe: no selected shape has a "
                       "croppable region"));
            return;
        }
    }
    m_vlmDescribeDone = 0;
    m_vlmDescribeTotal = m_vlmDescribeQueue.size();
    QString error;
    QJsonArray messages;
    if (!m_vlmDescribeQueue.isEmpty()) {
        messages.append(ChatServiceClient::userMessage(
                tr("Describe the main object in this image crop in one "
                   "concise sentence suitable as an annotation description."),
                m_vlmDescribeQueue.first().second, &error));
    } else {
        messages.append(ChatServiceClient::userMessage(
                tr("Describe this image in one concise sentence suitable "
                   "as an annotation dataset description."),
                m_imagePath, &error));
    }
    if (!error.isEmpty()) {
        m_status->setText(error);
        return;
    }
    ChatServiceClient::Settings settings;
    settings.baseUrl = QUrl(QStringLiteral("aicore://llm"));
    settings.model = model;
    settings.temperature = 0.0;  // deterministic caption
    settings.maxTokens = 96;
    if (m_vlmDescribeAction) m_vlmDescribeAction->setEnabled(false);
    if (m_vlmDescribeTotal > 0)
        m_status->setText(tr("AI Describe: running %1 (0/%2)")
                                  .arg(model)
                                  .arg(m_vlmDescribeTotal));
    else
        m_status->setText(tr("AI Describe: running %1").arg(model));
    m_vlmDescribeClient->complete(settings, messages, true);
}

void AnnotationWindow::runVlmDescribeNext() {
    if (!m_vlmDescribeClient) return;
    if (!m_vlmDescribeQueue.isEmpty()) {
        const QString model = vlmDescribeModel();
        if (model.isEmpty()) return;
        QString error;
        const QJsonArray messages{ChatServiceClient::userMessage(
                tr("Describe the main object in this image crop in one "
                   "concise sentence suitable as an annotation description."),
                m_vlmDescribeQueue.first().second, &error)};
        if (!error.isEmpty()) {
            m_status->setText(error);
            return;
        }
        ChatServiceClient::Settings settings;
        settings.baseUrl = QUrl(QStringLiteral("aicore://llm"));
        settings.model = model;
        settings.temperature = 0.0;  // deterministic caption
        settings.maxTokens = 96;
        m_status->setText(tr("AI Describe: running %1 (%2/%3)")
                                  .arg(model)
                                  .arg(m_vlmDescribeDone)
                                  .arg(m_vlmDescribeTotal));
        m_vlmDescribeClient->complete(settings, messages, true);
        return;
    }
    if (m_vlmDescribeTotal > 0) {
        // Region pass finished: refresh the object list and save flow.
        updateObjects();
        setDirty(true);
        m_status->setText(tr("AI Describe: described %1 object(s)")
                                  .arg(m_vlmDescribeDone));
        m_vlmDescribeDone = 0;
        m_vlmDescribeTotal = 0;
    }
    if (m_vlmDescribeAction) m_vlmDescribeAction->setEnabled(true);
}

void AnnotationWindow::createUi() {
    m_workspace = new QWidget(this);
    auto* workspaceLayout = new QHBoxLayout(m_workspace);
    workspaceLayout->setContentsMargins(0, 0, 0, 0);
    workspaceLayout->setSpacing(0);

    // Keep the tool strip inside the labeling workspace, matching the
    // upstream layout: a horizontal scrollable strip above the canvas,
    // not another host toolbar.
    m_toolbarHost = new QWidget(m_workspace);
    m_toolbarHost->setObjectName(QStringLiteral("AnnotationToolbarHost"));
    m_toolbarHostLayout = new QHBoxLayout(m_toolbarHost);
    m_toolbarHostLayout->setContentsMargins(0, 0, 0, 0);
    m_toolbarHostLayout->setSpacing(0);
    m_toolbarScrollArea = new QScrollArea(m_workspace);
    m_toolbarScrollArea->setObjectName(
            QStringLiteral("AnnotationToolbarScrollArea"));
    m_toolbarScrollArea->setFrameShape(QFrame::NoFrame);
    m_toolbarScrollArea->setWidgetResizable(true);
    m_toolbarScrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    m_toolbarScrollArea->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    // Upstream label_widget.py L3370-3375: the strip is exactly as tall as
    // the toolbar and grows by six pixels only while the horizontal
    // scrollbar is active.
    m_toolbarScrollArea->setFixedHeight(m_toolbarHeight);
    m_toolbarScrollArea->setWidget(m_toolbarHost);
    connect(m_toolbarScrollArea->horizontalScrollBar(),
            &QScrollBar::rangeChanged, this, [this](int minimum, int maximum) {
                m_toolbarScrollArea->setFixedHeight(
                        m_toolbarHeight + (maximum > minimum ? 6 : 0));
            });

    auto* central = new QWidget(this);
    auto* centralLayout = new QVBoxLayout(central);
    // Upstream views/mainwindow.py main_layout margins around the labeling
    // widget (toolbar strip, instruction and canvas all sit inside them).
    centralLayout->setContentsMargins(10, 2, 10, 10);
    centralLayout->setSpacing(4);
    centralLayout->addWidget(m_toolbarScrollArea);
    m_instruction = new QLabel(
            tr("Current mode: Edit | Shortcuts: Previous (A), Next (D), "
               "Rectangle (R), Polygon (P), Settings (Ctrl+0)"),
            central);
    m_instruction->setObjectName(QStringLiteral("AnnotationInstructions"));
    // Upstream label_widget.py L2511-2513 creates the instruction label but
    // never adds it to a layout and hides it; mode and shortcut feedback is
    // carried by the status bar instead.
    m_instruction->setContentsMargins(0, 0, 0, 0);
    m_instruction->hide();
    m_sidebarToggle = new QToolButton(central);
    m_sidebarToggle->setObjectName(QStringLiteral("AnnotationSidebarToggle"));
    m_sidebarToggle->setIcon(
            QIcon(iconPath(QStringLiteral("panel-right.svg"))));
    m_sidebarToggle->setIconSize(QSize(18, 18));
    m_sidebarToggle->setFixedSize(26, 26);
    m_sidebarToggle->setFocusPolicy(Qt::NoFocus);
    m_sidebarToggle->setToolTip(tr("Toggle right panel"));
    m_sidebarToggle->setAccessibleName(m_sidebarToggle->toolTip());
    // The sidebar toggle joins the toolbar utility tail in createActions,
    // matching the upstream widget-action placement.
    m_canvas = new AnnotationCanvas(central);
    m_canvas->setObjectName(QStringLiteral("AnnotationCanvas"));
    m_canvas->setAcceptDrops(true);
    m_canvas->installEventFilter(this);
    m_canvasScrollArea = new QScrollArea(central);
    m_canvasScrollArea->setObjectName(
            QStringLiteral("AnnotationCanvasScrollArea"));
    m_canvasScrollArea->setFrameShape(QFrame::NoFrame);
    m_canvasScrollArea->setWidgetResizable(true);
    m_canvasScrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    m_canvasScrollArea->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    m_canvasScrollArea->setWidget(m_canvas);
    // Upstream label_widget.py L2692-2698: the canvas scroll area lives in a
    // RoundedPanel card (sidebarPanel, radius 12) that stretches centrally.
    m_canvasPanel = new AnnotationRoundedPanel(central);
    auto* canvasPanelLayout = new QVBoxLayout(m_canvasPanel);
    canvasPanelLayout->setContentsMargins(0, 0, 0, 0);
    canvasPanelLayout->setSpacing(0);
    canvasPanelLayout->addWidget(m_canvasScrollArea);
    centralLayout->addWidget(m_canvasPanel, 1);

    m_adjustmentPanel = new QFrame(m_canvas);
    m_adjustmentPanel->setObjectName(QStringLiteral("canvas_adjustment"));
    m_adjustmentPanel->setAttribute(Qt::WA_StyledBackground);
    m_adjustmentPanel->setStyleSheet(QStringLiteral(
            "#canvas_adjustment { background: rgba(255,255,255,220); "
            "border-radius: 6px; }"));
    auto* adjustmentLayout = new QVBoxLayout(m_adjustmentPanel);
    adjustmentLayout->setContentsMargins(10, 8, 10, 8);
    adjustmentLayout->setSpacing(5);
    auto* adjustmentHeader = new QHBoxLayout;
    m_adjustmentToggle = new QToolButton(m_adjustmentPanel);
    m_adjustmentToggle->setIcon(
            QIcon(iconPath(QStringLiteral("caret-down.svg"))));
    m_adjustmentToggle->setIconSize(QSize(10, 10));
    m_adjustmentToggle->setToolTip(tr("Collapse adjustments"));
    m_adjustmentToggle->setFixedSize(20, 20);
    m_adjustmentToggle->setFocusPolicy(Qt::NoFocus);
    adjustmentHeader->addWidget(m_adjustmentToggle);
    adjustmentHeader->addStretch();
    auto* adjustmentContent = new QWidget(m_adjustmentPanel);
    auto* contentLayout = new QVBoxLayout(adjustmentContent);
    contentLayout->setContentsMargins(0, 0, 0, 0);
    contentLayout->setSpacing(5);
    auto addAdjustment = [this, contentLayout](const QString& name, int maximum,
                                               int initial, QLabel*& valueLabel,
                                               QToolButton** pin = nullptr) {
        auto* row = new QHBoxLayout;
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(4);
        auto* nameLabel = new QLabel(name, m_adjustmentPanel);
        nameLabel->setFixedWidth(64);
        auto* slider = new QSlider(Qt::Horizontal, m_adjustmentPanel);
        slider->setRange(0, maximum);
        slider->setValue(initial);
        slider->setFixedWidth(90);
        slider->setFocusPolicy(Qt::NoFocus);
        valueLabel = new QLabel(m_adjustmentPanel);
        valueLabel->setFixedWidth(36);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        auto* reset = new QToolButton(m_adjustmentPanel);
        reset->setIcon(QIcon(iconPath(QStringLiteral("refresh.svg"))));
        reset->setToolTip(tr("Reset to default"));
        reset->setFixedSize(22, 20);
        reset->setFocusPolicy(Qt::NoFocus);
        connect(reset, &QToolButton::clicked, slider,
                [slider, initial]() { slider->setValue(initial); });
        row->addWidget(nameLabel);
        row->addWidget(slider);
        row->addWidget(valueLabel);
        row->addWidget(reset);
        if (pin) {
            *pin = new QToolButton(m_adjustmentPanel);
            (*pin)->setCheckable(true);
            (*pin)->setFixedSize(22, 20);
            (*pin)->setIconSize(QSize(14, 14));
            (*pin)->setFocusPolicy(Qt::NoFocus);
            (*pin)->setToolTip(tr("Keep this value when switching images"));
            (*pin)->setAccessibleName((*pin)->toolTip());
            (*pin)->setIcon(QIcon(iconPath(QStringLiteral("unlock.svg"))));
            connect(*pin, &QToolButton::toggled, *pin,
                    [button = *pin](bool checked) {
                        button->setIcon(QIcon(iconPath(
                                checked ? QStringLiteral("lock.svg")
                                        : QStringLiteral("unlock.svg"))));
                    });
            row->addWidget(*pin);
        }
        row->addSpacing(4);
        contentLayout->addLayout(row);
        return slider;
    };
    m_opacitySlider = addAdjustment(tr("Fill Opacity"), 100, 100,
                                    m_opacityValue, &m_opacityPin);
    m_brightnessSlider = addAdjustment(tr("Brightness"), 150, 50,
                                       m_brightnessValue, &m_brightnessPin);
    m_contrastSlider = addAdjustment(tr("Contrast"), 150, 50, m_contrastValue,
                                     &m_contrastPin);
    m_opacityPin->setObjectName(QStringLiteral("AnnotationOpacityPin"));
    m_brightnessPin->setObjectName(QStringLiteral("AnnotationBrightnessPin"));
    m_contrastPin->setObjectName(QStringLiteral("AnnotationContrastPin"));
    m_opacityPin->setChecked(true);
    m_opacitySlider->setObjectName(QStringLiteral("AnnotationOpacity"));
    m_brightnessSlider->setObjectName(QStringLiteral("AnnotationBrightness"));
    m_contrastSlider->setObjectName(QStringLiteral("AnnotationContrast"));
    // Annotation check status (upstream canvas_adjustment status control):
    // three-way pass/fail/pending state of the current image annotation.
    auto* statusRow = new QHBoxLayout;
    statusRow->setContentsMargins(0, 0, 0, 0);
    statusRow->setSpacing(4);
    auto* statusName = new QLabel(tr("Status"), m_adjustmentPanel);
    statusName->setFixedWidth(64);
    auto makeStateButton = [this](const QString& tip, const QString& text,
                                  const QString& objectName) {
        auto* button = new QRadioButton(text, m_adjustmentPanel);
        button->setToolTip(tip);
        button->setObjectName(objectName);
        button->setFocusPolicy(Qt::NoFocus);
        return button;
    };
    m_checkStatePending =
            makeStateButton(tr("Clear the check state"), tr("Pending"),
                            QStringLiteral("AnnotationCheckPending"));
    m_checkStatePass =
            makeStateButton(tr("Mark annotation as checked"), tr("Passed"),
                            QStringLiteral("AnnotationCheckPass"));
    m_checkStateFail =
            makeStateButton(tr("Mark annotation as failed"), tr("Failed"),
                            QStringLiteral("AnnotationCheckFail"));
    connect(m_checkStatePass, &QRadioButton::clicked, this,
            [this]() { setAnnotationChecked(QJsonValue(true)); });
    connect(m_checkStateFail, &QRadioButton::clicked, this, [this]() {
        setAnnotationChecked(QJsonValue(QStringLiteral("failed")));
    });
    connect(m_checkStatePending, &QRadioButton::clicked, this,
            [this]() { setAnnotationChecked(QJsonValue(false)); });
    statusRow->addWidget(statusName);
    statusRow->addWidget(m_checkStatePending);
    statusRow->addStretch();
    statusRow->addWidget(m_checkStatePass);
    statusRow->addStretch();
    statusRow->addWidget(m_checkStateFail);
    // Attribute font remains a canvas configuration value, not an extra
    // adjustment row in the frozen upstream widget.
    m_canvas->setAttributeFontSize(
            annotationConfig::jsonValue(
                    QStringLiteral("canvas/attributes/font_size"))
                    .toInt(8));
    auto* gridRow = new QHBoxLayout;
    gridRow->setContentsMargins(0, 0, 0, 0);
    gridRow->setSpacing(4);
    auto* gridName = new QLabel(tr("Image grid"), m_adjustmentPanel);
    gridName->setFixedWidth(64);
    gridName->setToolTip(tr("Adjust image grid opacity."));
    m_gridOpacitySlider = new QSlider(Qt::Horizontal, m_adjustmentPanel);
    m_gridOpacitySlider->setObjectName(QStringLiteral("AnnotationGridOpacity"));
    m_gridOpacitySlider->setRange(0, 100);
    m_gridOpacitySlider->setFixedWidth(90);
    m_gridOpacitySlider->setFocusPolicy(Qt::NoFocus);
    m_gridOpacitySlider->setToolTip(gridName->toolTip());
    QSettings gridSettings;
    m_gridOpacitySlider->setValue(
            gridSettings.value(QStringLiteral("qAnyLabeling/grid/enabled"),
                               false)
                            .toBool()
                    ? gridSettings
                              .value(QStringLiteral(
                                             "qAnyLabeling/grid/opacity"),
                                     100)
                              .toInt()
                    : 0);
    auto* gridValue = new QLabel(m_adjustmentPanel);
    gridValue->setObjectName(QStringLiteral("AnnotationGridOpacityValue"));
    gridValue->setFixedWidth(36);
    gridValue->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    auto* gridReset = new QToolButton(m_adjustmentPanel);
    gridReset->setObjectName(QStringLiteral("AnnotationGridReset"));
    gridReset->setIcon(QIcon(iconPath(QStringLiteral("refresh.svg"))));
    gridReset->setToolTip(tr("Reset to default"));
    auto* gridButton = new QToolButton(m_adjustmentPanel);
    gridButton->setObjectName(QStringLiteral("AnnotationGridSettings"));
    gridButton->setIcon(QIcon(iconPath(QStringLiteral("settings.svg"))));
    gridButton->setToolTip(tr("Grid settings"));
    gridButton->setAccessibleName(gridButton->toolTip());
    for (auto* button : {gridReset, gridButton}) {
        button->setFixedSize(22, 20);
        button->setIconSize(QSize(14, 14));
        button->setFocusPolicy(Qt::NoFocus);
    }
    gridRow->addWidget(gridName);
    gridRow->addWidget(m_gridOpacitySlider);
    gridRow->addWidget(gridValue);
    gridRow->addWidget(gridReset);
    gridRow->addWidget(gridButton);
    gridRow->addSpacing(4);
    contentLayout->addLayout(gridRow);
    contentLayout->addLayout(statusRow);

    auto* gridPopup = new AnnotationGridPopup(m_adjustmentPanel);
    gridPopup->setStyleSheet(QStringLiteral(
            "#grid_settings_popup QLabel, #grid_settings_popup QCheckBox {"
            " color: #1d1d1f; background: transparent; }"
            "#grid_settings_popup QCheckBox { spacing: 6px; }"));
    auto* gridLayout = new QGridLayout(gridPopup);
    gridLayout->setContentsMargins(21, 12, 12, 12);
    gridLayout->setHorizontalSpacing(12);
    gridLayout->setVerticalSpacing(8);
    m_gridSizeSpin = new QSpinBox(gridPopup);
    m_gridSizeSpin->setObjectName(QStringLiteral("AnnotationGridSize"));
    m_gridSizeSpin->setStyleSheet(
            chatStyle("workspace_spinbox", false) +
            QStringLiteral("QSpinBox { color: #1d1d1f; }"));
    m_gridSizeSpin->setRange(5, 1000);
    m_gridSizeSpin->setValue(100);
    m_gridColorCombo = new QComboBox(gridPopup);
    m_gridColorCombo->setObjectName(QStringLiteral("AnnotationGridColor"));
    m_gridColorCombo->setStyleSheet(
            chatStyle("workspace_settings_combo", false));
    m_gridColorCombo->addItem(tr("White"), QStringLiteral("white"));
    m_gridColorCombo->addItem(tr("Black"), QStringLiteral("black"));
    m_gridColorCombo->addItem(tr("Red"), QStringLiteral("red"));
    m_gridColorCombo->addItem(tr("Green"), QStringLiteral("green"));
    m_gridColorCombo->addItem(tr("Blue"), QStringLiteral("blue"));
    m_gridColorCombo->setCurrentIndex(
            std::max(0, m_gridColorCombo->findData(gridSettings.value(
                                QStringLiteral("qAnyLabeling/grid/color"),
                                QStringLiteral("white")))));
    m_gridLabelsCheck = new QCheckBox(tr("Show grid labels"), gridPopup);
    m_gridLabelsCheck->setObjectName(QStringLiteral("AnnotationGridLabels"));
    m_gridLabelsCheck->setStyleSheet(
            chatStyle("workspace_checkbox_indicator", false));
    gridLayout->addWidget(new QLabel(tr("Size:"), gridPopup), 0, 0);
    gridLayout->addWidget(m_gridSizeSpin, 0, 1);
    gridLayout->addWidget(new QLabel(tr("Color:"), gridPopup), 1, 0);
    gridLayout->addWidget(m_gridColorCombo, 1, 1);
    gridLayout->addWidget(m_gridLabelsCheck, 2, 1);
    auto applyGrid = [this, gridValue]() {
        const int opacity = m_gridOpacitySlider->value();
        const bool enabled = opacity > 0;
        const int size = m_gridSizeSpin->value();
        const QString color = m_gridColorCombo->currentData().toString();
        const bool labels = m_gridLabelsCheck->isChecked();
        QSettings settings;
        settings.setValue(QStringLiteral("qAnyLabeling/grid/enabled"), enabled);
        settings.setValue(QStringLiteral("qAnyLabeling/grid/size"), size);
        settings.setValue(QStringLiteral("qAnyLabeling/grid/color"), color);
        settings.setValue(QStringLiteral("qAnyLabeling/grid/opacity"), opacity);
        settings.setValue(QStringLiteral("qAnyLabeling/grid/labels"), labels);
        gridValue->setText(QStringLiteral("%1%").arg(opacity));
        m_canvas->setGridOptions(enabled, size, color, opacity, labels);
    };
    connect(m_gridSizeSpin, qOverload<int>(&QSpinBox::valueChanged), this,
            applyGrid);
    connect(m_gridColorCombo, qOverload<int>(&QComboBox::currentIndexChanged),
            this, applyGrid);
    connect(m_gridLabelsCheck, &QCheckBox::toggled, this, applyGrid);
    connect(m_gridOpacitySlider, &QSlider::valueChanged, this, applyGrid);
    connect(gridReset, &QToolButton::clicked, this, [this, applyGrid]() {
        const QSignalBlocker opacity(m_gridOpacitySlider);
        const QSignalBlocker size(m_gridSizeSpin);
        const QSignalBlocker color(m_gridColorCombo);
        const QSignalBlocker labels(m_gridLabelsCheck);
        m_gridOpacitySlider->setValue(0);
        m_gridSizeSpin->setValue(100);
        m_gridColorCombo->setCurrentIndex(
                m_gridColorCombo->findData(QStringLiteral("white")));
        m_gridLabelsCheck->setChecked(false);
        applyGrid();
    });
    connect(gridButton, &QToolButton::clicked, this,
            [this, gridPopup, gridButton]() {
                if (gridPopup->isVisible()) {
                    gridPopup->hide();
                    return;
                }
                gridPopup->adjustSize();
                gridPopup->layout()->activate();
                const QPoint anchor = gridButton->mapToGlobal(
                        QPoint(gridButton->width(), gridButton->height() / 2));
                const auto* screen = QGuiApplication::screenAt(anchor);
                gridPopup->arrowY = m_gridColorCombo->geometry().center().y();
                int top = anchor.y() - gridPopup->arrowY;
                const QRect bounds =
                        screen ? screen->availableGeometry() : QRect();
                if (screen)
                    top = std::max(
                            bounds.top(),
                            std::min(top, bounds.bottom() -
                                                  gridPopup->height() + 1));
                const int right =
                        m_adjustmentPanel
                                ->mapToGlobal(
                                        QPoint(m_adjustmentPanel->width(), 0))
                                .x();
                gridPopup->move(right - 1, top);
                gridPopup->show();
                gridPopup->arrowY = m_gridColorCombo->geometry().center().y();
                const int actualTop = gridPopup->mapToGlobal(QPoint()).y();
                int offset = anchor.y() - actualTop - gridPopup->arrowY;
                if (screen)
                    offset = std::max(
                            bounds.top() - actualTop,
                            std::min(offset, bounds.bottom() + 1 -
                                                     gridPopup->height() -
                                                     actualTop));
                gridPopup->move(gridPopup->x(), gridPopup->y() + offset);
                gridPopup->update();
            });
    applyGrid();
    adjustmentLayout->addWidget(adjustmentContent);
    adjustmentLayout->addLayout(adjustmentHeader);
    m_opacityValue->setText(QStringLiteral("100%"));
    m_brightnessValue->setText(QStringLiteral("1.00"));
    m_contrastValue->setText(QStringLiteral("1.00"));
    connect(m_opacitySlider, &QSlider::valueChanged, this, [this](int value) {
        m_opacityValue->setText(QStringLiteral("%1%").arg(value));
        m_canvas->setShapeOpacity(value);
    });
    m_canvas->setMaskOpacity(m_defaultMaskOpacity);
    m_canvas->setShapeOpacity(m_defaultShapeOpacity);
    m_canvas->setMagicWandOptions(m_magicDefaultThreshold,
                                  m_magicDragSensitivity,
                                  m_magicLuminanceWeight);
    m_canvas->setMagicWandOpacity(m_magicOpacity);
    m_canvas->setMagicWandSimplifyEpsilon(m_magicSimplifyEpsilon);
    m_canvas->setShapeStyle(m_shapePointSize, m_shapeLineWidth);
    m_canvas->setHitEpsilon(m_canvasEpsilon);
    m_canvas->setCrosshair(m_crosshairVisible, m_crosshairWidth,
                           m_crosshairColor, m_crosshairOpacity);
    m_canvas->setDoubleClickClose(m_doubleClickClose);
    m_canvas->setDoubleClickEditLabel(m_doubleClickEditLabel);
    m_canvas->setWheelRectangleEditing(m_wheelRectangleEditing,
                                       m_wheelAdjustStep, m_wheelScaleStep);
    m_canvas->setWheelNavigationMode(m_wheelNavigationMode);
    m_canvas->setBrushPointDistance(m_brushPointDistance);
    m_canvas->setBrushHistoryLimits(m_brushMaxUndoSteps,
                                    m_brushMaxUndoMemoryMb);
    m_canvas->setRotationIncrements(m_rotationLargeIncrement,
                                    m_rotationSmallIncrement);
    m_canvas->setResetOutOfBoundsRotation(m_resetOutOfBoundsRotation);
    const QJsonArray depth =
            annotationConfig::jsonValue(
                    QStringLiteral("canvas/cuboid/default_depth_vector"))
                    .toArray();
    m_canvas->setCuboidDefaults(
            QPointF(depth.at(0).toDouble(), depth.at(1).toDouble()),
            m_cuboidMinDepth);
    m_adjustmentTimer = new QTimer(this);
    m_adjustmentTimer->setSingleShot(true);
    m_adjustmentTimer->setInterval(33);
    connect(m_adjustmentTimer, &QTimer::timeout, this, [this]() {
        m_canvas->setBrightnessContrast(m_brightnessSlider->value(),
                                        m_contrastSlider->value());
    });
    connect(m_brightnessSlider, &QSlider::valueChanged, this,
            [this](int value) {
                m_brightnessValue->setText(
                        QString::number(value / 50.0, 'f', 2));
                if (!m_adjustmentTimer->isActive()) m_adjustmentTimer->start();
                if (!m_imagePath.isEmpty())
                    m_displayAdjustments.insert(
                            m_imagePath, qMakePair(m_brightnessSlider->value(),
                                                   m_contrastSlider->value()));
            });
    connect(m_contrastSlider, &QSlider::valueChanged, this, [this](int value) {
        m_contrastValue->setText(QString::number(value / 50.0, 'f', 2));
        if (!m_adjustmentTimer->isActive()) m_adjustmentTimer->start();
        if (!m_imagePath.isEmpty())
            m_displayAdjustments.insert(m_imagePath,
                                        qMakePair(m_brightnessSlider->value(),
                                                  m_contrastSlider->value()));
    });
    connect(m_adjustmentToggle, &QToolButton::clicked, this,
            [this, adjustmentContent, gridPopup]() {
                gridPopup->hide();
                const bool show = !adjustmentContent->isVisible();
                adjustmentContent->setVisible(show);
                m_adjustmentPanel->setProperty("collapsed", !show);
                m_adjustmentPanel->style()->unpolish(m_adjustmentPanel);
                m_adjustmentPanel->style()->polish(m_adjustmentPanel);
                m_adjustmentToggle->setIcon(
                        QIcon(iconPath(show ? QStringLiteral("caret-down.svg")
                                            : QStringLiteral("caret-up.svg"))));
                m_adjustmentToggle->setToolTip(show ? tr("Collapse adjustments")
                                                    : tr("Expand adjustments"));
                m_adjustmentPanel->adjustSize();
                m_adjustmentPanel->move(
                        10,
                        std::max(0, m_canvas->height() -
                                            m_adjustmentPanel->height() - 10));
            });
    m_adjustmentPanel->adjustSize();
    m_adjustmentPanel->hide();

    m_navigator = new AnnotationNavigator(this);
    m_navigatorDock = new QDockWidget(tr("Navigator"), this);
    m_navigatorDock->setObjectName(QStringLiteral("Navigator"));
    m_navigatorDock->setWidget(m_navigator);
    m_navigatorDock->setAllowedAreas(Qt::LeftDockWidgetArea |
                                     Qt::RightDockWidgetArea |
                                     Qt::BottomDockWidgetArea);
    addDockWidget(Qt::LeftDockWidgetArea, m_navigatorDock);
    m_navigatorDock->hide();

    // Upstream widgets/compare_view.py:CompareViewSlider, an inline strip in
    // the central layout between the canvas panel and the image tags.
    m_compareBar = new QWidget(central);
    m_compareBar->setObjectName(QStringLiteral("CompareViewSlider"));
    auto* compareLayout = new QHBoxLayout(m_compareBar);
    compareLayout->setContentsMargins(5, 2, 5, 2);
    auto* compareOriginal = new QLabel(tr("Original"), m_compareBar);
    compareOriginal->setStyleSheet(
            QStringLiteral("color: #666; font-size: 11px;"));
    compareLayout->addWidget(compareOriginal);
    m_compareSlider = new QSlider(Qt::Horizontal, m_compareBar);
    m_compareSlider->setRange(0, 100);
    m_compareSlider->setValue(50);
    m_compareSlider->setMinimumWidth(200);
    m_compareSlider->setToolTip(tr("Reference image split"));
    compareLayout->addWidget(m_compareSlider, 1);
    auto* compareTarget = new QLabel(tr("Compare"), m_compareBar);
    compareTarget->setStyleSheet(
            QStringLiteral("color: #666; font-size: 11px;"));
    compareLayout->addWidget(compareTarget);
    m_compareValue = new QLabel(tr("50%"), m_compareBar);
    m_compareValue->setMinimumWidth(40);
    compareLayout->addWidget(m_compareValue);
    auto* compareClose = new QToolButton(m_compareBar);
    compareClose->setObjectName(QStringLiteral("CompareViewCloseButton"));
    compareClose->setText(QString(QChar(0x00d7)));
    compareClose->setToolTip(tr("Close Compare View"));
    compareClose->setFixedSize(20, 20);
    connect(compareClose, &QToolButton::clicked, this,
            [this]() { closeCompareView(); });
    compareLayout->addWidget(compareClose);
    centralLayout->addWidget(m_compareBar);
    m_compareBar->setVisible(false);

    auto* filePanel = new QWidget(this);
    auto* fileLayout = new QVBoxLayout(filePanel);
    fileLayout->setContentsMargins(4, 4, 4, 4);
    m_fileFilter = new QLineEdit(filePanel);
    m_fileFilter->setPlaceholderText(tr("Search files..."));
    auto* fileSearchRow = new QHBoxLayout;
    fileSearchRow->setContentsMargins(0, 0, 0, 0);
    m_settingsButton = new QToolButton(filePanel);
    m_settingsButton->setObjectName(QStringLiteral("AnnotationSettingsButton"));
    m_settingsButton->setIcon(QIcon(iconPath(QStringLiteral("settings.svg"))));
    m_settingsButton->setToolTip(tr("Settings"));
    m_settingsButton->setIconSize(QSize(18, 18));
    m_settingsButton->setFixedSize(26, 26);
    m_settingsButton->setFocusPolicy(Qt::NoFocus);
    connect(m_settingsButton, &QToolButton::clicked, this,
            [this]() { openSettings(); });
    // Upstream moves the settings button into the toolbar utility tail
    // (createActions); the file search row keeps the filter plus a hover
    // check that shows/hides the file list (widgets/panel.py files_checkbox).
    fileSearchRow->addWidget(m_fileFilter);
    auto* filesVisibility = new PanelCheckBox(filePanel);
    filesVisibility->setObjectName(QStringLiteral("AnnotationFilesVisibility"));
    filesVisibility->setFixedSize(22, 22);
    filesVisibility->setCursor(Qt::PointingHandCursor);
    filesVisibility->setFocusPolicy(Qt::TabFocus);
    filesVisibility->setToolTip(tr("Show/hide file list"));
    filesVisibility->setChecked(true);
    fileSearchRow->addWidget(filesVisibility);
    m_files = new QListWidget(filePanel);
    m_files->setObjectName(QStringLiteral("AnnotationFiles"));
    m_files->setIconSize(QSize(12, 12));
    fileLayout->addLayout(fileSearchRow);
    fileLayout->addWidget(m_files);
    auto* filesDock = new QDockWidget(tr("Files"), this);
    filesDock->setObjectName(QStringLiteral("Files"));
    filesDock->setFeatures(QDockWidget::NoDockWidgetFeatures);
    filesDock->setWidget(filePanel);
    connect(filesVisibility, &QCheckBox::toggled, filesDock,
            &QWidget::setVisible);

    auto* descriptionPanel = new QWidget(this);
    auto* descriptionLayout = new QVBoxLayout(descriptionPanel);
    descriptionLayout->setContentsMargins(0, 0, 0, 0);
    m_descriptionTitle = new QLabel(tr("Image Description"), descriptionPanel);
    m_description = new QPlainTextEdit(descriptionPanel);
    m_description->setObjectName(QStringLiteral("AnnotationDescription"));
    descriptionLayout->addWidget(m_descriptionTitle);
    descriptionLayout->addWidget(m_description);
    auto* descriptionDock = new QDockWidget(tr("Description"), this);
    descriptionDock->setObjectName(QStringLiteral("Description"));
    descriptionDock->setFeatures(QDockWidget::NoDockWidgetFeatures);
    descriptionDock->setWidget(descriptionPanel);
    descriptionLayout->removeWidget(m_descriptionTitle);
    m_descriptionTitle->setParent(nullptr);
    connect(m_description, &QPlainTextEdit::textChanged, this, [this]() {
        if (m_updating || m_imagePath.isEmpty()) return;
        const QSet<int> selected = m_canvas->selectedIndices();
        const int selectedIndex =
                selected.size() == 1 ? *selected.constBegin() : -1;
        if (selectedIndex >= 0 && selectedIndex < m_canvas->shapes().size()) {
            m_canvas->setShapeDescription(selectedIndex,
                                          m_description->toPlainText());
        } else {
            m_document.insert(QStringLiteral("description"),
                              m_description->toPlainText());
        }
        setDirty(true);
    });

    m_objects = new QListWidget(this);
    m_objects->setObjectName(QStringLiteral("AnnotationObjects"));
    m_objects->setSelectionMode(QAbstractItemView::ExtendedSelection);
    // Upstream 289befba/8f092a58: the shapes panel header carries bulk
    // visibility and lock toggles. They are created here and inserted into
    // the sidebar section header by addSidebarSection (extraControls).
    m_objectsVisibilityButton = new QToolButton(this);
    m_objectsVisibilityButton->setObjectName(
            QStringLiteral("AnnotationShapesVisibilityToggle"));
    m_objectsVisibilityButton->setIcon(
            QIcon(iconPath(QStringLiteral("eye.svg"))));
    m_objectsVisibilityButton->setAutoRaise(true);
    m_objectsVisibilityButton->setCheckable(true);
    m_objectsVisibilityButton->setToolTip(tr("Show/hide all shapes"));
    connect(m_objectsVisibilityButton, &QToolButton::clicked, this,
            &AnnotationWindow::toggleAllShapesVisibility);
    m_objectsLockButton = new QToolButton(this);
    m_objectsLockButton->setObjectName(
            QStringLiteral("AnnotationShapesLockToggle"));
    m_objectsLockButton->setIcon(QIcon(iconPath(QStringLiteral("lock.svg"))));
    m_objectsLockButton->setAutoRaise(true);
    m_objectsLockButton->setCheckable(true);
    m_objectsLockButton->setToolTip(tr("Lock/unlock all shapes"));
    connect(m_objectsLockButton, &QToolButton::clicked, this,
            &AnnotationWindow::toggleAllShapesLock);
    auto* objectsDock = new QDockWidget(tr("Objects"), this);
    objectsDock->setObjectName(QStringLiteral("Objects"));
    objectsDock->setFeatures(QDockWidget::NoDockWidgetFeatures);
    objectsDock->setWidget(m_objects);

    m_labels = new QListWidget(this);
    // Upstream label_widget.py: the Labels header carries bulk visibility and
    // lock toggles scoped to the listed labels, mirroring the Shapes header.
    m_labelsVisibilityButton = new QToolButton(this);
    m_labelsVisibilityButton->setObjectName(
            QStringLiteral("AnnotationLabelsVisibilityToggle"));
    m_labelsVisibilityButton->setIcon(
            QIcon(iconPath(QStringLiteral("eye.svg"))));
    m_labelsVisibilityButton->setAutoRaise(true);
    m_labelsVisibilityButton->setCheckable(true);
    m_labelsVisibilityButton->setToolTip(tr("Show/hide all labels"));
    connect(m_labelsVisibilityButton, &QToolButton::clicked, this,
            &AnnotationWindow::toggleAllLabelsVisibility);
    m_labelsLockButton = new QToolButton(this);
    m_labelsLockButton->setObjectName(
            QStringLiteral("AnnotationLabelsLockToggle"));
    m_labelsLockButton->setIcon(QIcon(iconPath(QStringLiteral("lock.svg"))));
    m_labelsLockButton->setAutoRaise(true);
    m_labelsLockButton->setCheckable(true);
    m_labelsLockButton->setToolTip(tr("Lock/unlock all labels"));
    connect(m_labelsLockButton, &QToolButton::clicked, this,
            &AnnotationWindow::toggleAllLabelsLock);
    auto* labelsDock = new QDockWidget(tr("Labels"), this);
    labelsDock->setObjectName(QStringLiteral("Labels"));
    labelsDock->setFeatures(QDockWidget::NoDockWidgetFeatures);
    labelsDock->setWidget(m_labels);

    m_modelPanel = new QWidget(this);
    m_modelPanel->setObjectName(QStringLiteral("AIModel"));
    auto* modelPanel = m_modelPanel;
    auto* flagsPanel = new QWidget(this);
    auto* flagsLayout = new QVBoxLayout(flagsPanel);
    flagsLayout->setContentsMargins(4, 4, 4, 4);
    flagsLayout->setSpacing(3);
    m_flags = new QListWidget(flagsPanel);
    m_flags->setObjectName(QStringLiteral("AnnotationImageFlags"));
    flagsLayout->addWidget(m_flags);
    m_flagsDock = new QDockWidget(tr("Flags"), this);
    m_flagsDock->setObjectName(QStringLiteral("ImageFlags"));
    m_flagsDock->setFeatures(QDockWidget::NoDockWidgetFeatures);
    m_flagsDock->setWidget(flagsPanel);

    // The upstream application presents these panels as a single sidebar
    // inside the labeling workspace. Keep QDockWidget instances for the
    // existing API/tests, but use them as ordinary embedded panels here.
    m_rightSidebar = new QWidget(m_workspace);
    m_rightSidebar->setObjectName(QStringLiteral("AnnotationRightSidebar"));
    m_rightSidebarLayout = new QVBoxLayout(m_rightSidebar);
    m_rightSidebarLayout->setContentsMargins(0, 0, 0, 0);
    m_rightSidebarLayout->setSpacing(4);
    auto addSidebarSection = [this](const QString& title, QDockWidget* dock,
                                    bool checkable, int stretch,
                                    QLabel* titleLabel = nullptr,
                                    bool showHeader = true,
                                    const QList<QWidget*>& extraControls = {}) {
        auto* section = new AnnotationRoundedPanel(m_rightSidebar);
        section->setObjectName(QStringLiteral("AnnotationSidebarSection"));
        section->setFrameShape(QFrame::NoFrame);
        auto* sectionLayout = new QVBoxLayout(section);
        sectionLayout->setContentsMargins(0, 0, 0, 0);
        sectionLayout->setSpacing(0);

        if (showHeader) {
            // Upstream widgets/panel.py:PanelHeader -- a centered title with a
            // fixed-width control cluster on the right; an equal left spacer
            // keeps the title visually centered.
            QList<QWidget*> controls = extraControls;
            if (checkable) {
                auto* visibility = new PanelCheckBox(section);
                visibility->setObjectName(
                        QStringLiteral("Annotation%1Visibility")
                                .arg(dock->objectName()));
                visibility->setChecked(true);
                visibility->setToolTip(tr("Show %1 panel").arg(title));
                connect(visibility, &QCheckBox::toggled, dock,
                        &QWidget::setVisible);
                controls.append(visibility);
            }
            auto* header = new QWidget(section);
            auto* headerLayout = new QHBoxLayout(header);
            headerLayout->setContentsMargins(4, 2, 4, 2);
            headerLayout->setSpacing(0);
            auto* actions = new QWidget(header);
            auto* actionsLayout = new QHBoxLayout(actions);
            actionsLayout->setContentsMargins(0, 0, 0, 0);
            actionsLayout->setSpacing(2);
            int controlsWidth = 0;
            for (QWidget* control : controls) {
                control->setFixedSize(22, 22);
                control->setCursor(Qt::PointingHandCursor);
                control->setFocusPolicy(Qt::TabFocus);
                if (auto* button = qobject_cast<QToolButton*>(control)) {
                    button->setIconSize(QSize(14, 14));
                    button->setStyleSheet(QStringLiteral(
                            "QToolButton { background: transparent; border: "
                            "none; border-radius: 6px; padding: 0; }"
                            "QToolButton:checked { background: transparent; }"
                            "QToolButton:hover { background: "
                            "rgba(128, 128, 128, 40); }"
                            "QToolButton:pressed { background: "
                            "rgba(128, 128, 128, 70); }"));
                }
                control->setParent(actions);
                actionsLayout->addWidget(control);
                controlsWidth += 22;
            }
            controlsWidth += qMax(0, controls.size() - 1) * 2;
            actions->setFixedWidth(controlsWidth);
            headerLayout->addSpacing(controlsWidth);
            auto* label = titleLabel ? titleLabel : new QLabel(title, header);
            if (titleLabel) {
                titleLabel->setParent(header);
                titleLabel->setText(title);
            }
            label->setAlignment(Qt::AlignCenter);
            headerLayout->addWidget(label, 1);
            headerLayout->addWidget(actions);
            sectionLayout->addWidget(header);
            // Upstream HoverControl: controls fade in only while the pointer
            // is inside the panel, or while the control holds keyboard focus.
            for (QWidget* control : controls)
                new HoverControl(section, control);
        }
        auto* emptyTitleBar = new QWidget(dock);
        emptyTitleBar->setFixedHeight(0);
        dock->setTitleBarWidget(emptyTitleBar);
        sectionLayout->addWidget(dock);
        m_rightSidebarLayout->addWidget(section, stretch);
        return section;
    };
    // Upstream label_widget.py L2729-2742: a hidden thumbnail preview strip
    // sits above the sidebar sections and appears when a render preview
    // exists for the current image.
    m_thumbnailContainer = new QWidget(m_rightSidebar);
    m_thumbnailContainer->setObjectName(QStringLiteral("ThumbnailContainer"));
    auto* thumbnailLayout = new QVBoxLayout(m_thumbnailContainer);
    thumbnailLayout->setContentsMargins(2, 2, 2, 2);
    m_thumbnailLabel = new QLabel(m_thumbnailContainer);
    m_thumbnailLabel->setObjectName(QStringLiteral("ThumbnailImageLabel"));
    m_thumbnailLabel->setAlignment(Qt::AlignCenter);
    m_thumbnailLabel->setCursor(Qt::PointingHandCursor);
    m_thumbnailLabel->installEventFilter(this);
    thumbnailLayout->addWidget(m_thumbnailLabel);
    m_thumbnailContainer->hide();
    m_rightSidebarLayout->addWidget(m_thumbnailContainer);
    addSidebarSection(tr("Description"), descriptionDock, true, 0,
                      m_descriptionTitle);
    // The source embeds the flag dock directly and hides the whole dock when
    // no template is configured; there is no persistent empty "Flags" header.
    addSidebarSection(tr("Flags"), m_flagsDock, false, 0, nullptr, false);
    m_flagsDock->hide();
    // Relation filter widget (for RelateAnything triplets)
    m_relationFilter = new RelationFilterWidget;
    m_relationFilterDock = new QDockWidget(tr("Relation Filter"), this);
    m_relationFilterDock->setWidget(m_relationFilter);
    m_relationFilterDock->setObjectName("RelationFilterDock");
    connect(m_relationFilter, &RelationFilterWidget::relationSelected, this,
            &AnnotationWindow::onRelationSelected);
    connect(m_relationFilter, &RelationFilterWidget::filterChanged, this,
            [this](const QJsonArray& visible) {
                m_canvas->setRelations(visible);
            });
    addSidebarSection(tr("Relation Filter"), m_relationFilterDock, true, 0);
    m_relationFilterDock
            ->hide();  // Hidden until RelateAnything inference result available
    m_relationFilterDock->parentWidget()->hide();

    addSidebarSection(tr("Labels"), labelsDock, true, 0, nullptr, true,
                      {m_labelsVisibilityButton, m_labelsLockButton});
    addSidebarSection(tr("Shapes"), objectsDock, true, 0, nullptr, true,
                      {m_objectsVisibilityButton, m_objectsLockButton});
    // Upstream places the file search row directly after Objects without a
    // separate Files heading; its hover check lives in the search row.
    auto* filesSection =
            addSidebarSection(tr("Files"), filesDock, false, 1, nullptr, false);
    new HoverControl(filesSection, filesVisibility);

    m_workspaceSplitter = new QSplitter(Qt::Horizontal, m_workspace);
    m_workspaceSplitter->setObjectName(
            QStringLiteral("AnnotationWorkspaceSplitter"));
    m_workspaceSplitter->setChildrenCollapsible(false);
    m_workspaceSplitter->addWidget(central);
    m_workspaceSplitter->addWidget(m_rightSidebar);
    m_workspaceSplitter->setStretchFactor(0, 1);
    m_workspaceSplitter->setStretchFactor(1, 0);
    m_rightSidebar->ensurePolished();
    m_sidebarBaseWidth = m_rightSidebar->sizeHint().width();
    m_rightSidebarWidth = m_sidebarBaseWidth;
    m_rightSidebar->setMinimumWidth(m_sidebarBaseWidth);
    m_rightSidebar->setMaximumWidth(m_sidebarBaseWidth * 2);
    m_workspaceSplitter->setSizes(
            {central->sizeHint().width(), m_sidebarBaseWidth});
    connect(m_workspaceSplitter, &QSplitter::splitterMoved, this,
            [this](int, int) {
                const int available = m_workspaceSplitter->width() -
                                      m_workspaceSplitter->handleWidth();
                if (available > 0 && !m_rightSidebar->isHidden())
                    m_sidebarWidthRatio =
                            qreal(m_rightSidebar->width()) / available;
            });
    connect(m_sidebarToggle, &QToolButton::clicked, this, [this]() {
        if (!m_rightSidebar || !m_workspaceSplitter) return;
        const bool show = m_rightSidebar->isHidden();
        if (!show) m_rightSidebarWidth = m_rightSidebar->width();
        m_rightSidebar->setVisible(show);
        if (show) {
            const int available = m_workspaceSplitter->width() -
                                  m_workspaceSplitter->handleWidth();
            m_workspaceSplitter->setSizes(
                    {qMax(1, available - m_rightSidebarWidth),
                     m_rightSidebarWidth});
        }
        m_sidebarToggle->setIcon(
                QIcon(iconPath(show ? QStringLiteral("panel-right.svg")
                                    : QStringLiteral("panel-left.svg"))));
    });
    workspaceLayout->addWidget(m_workspaceSplitter, 1);
    setCentralWidget(m_workspace);

    // Upstream widgets/image_tags_widget.py:ImageTagsWidget -- a flow of
    // rounded chips with inline round add/batch/copy buttons.  The widget
    // owns the add/edit/batch state machine; the window supplies per-tag
    // colors (shape color first, matching _get_rgb_by_image_tag) and
    // persists tagsChanged into the sidecar.
    m_tagsPanel = new AnnotationImageTags(
            [this](const QString& tag) {
                QJsonObject extra;
                for (const AnnotationShape& shape : m_canvas->shapes()) {
                    if (shape.label == tag) {
                        extra = shape.extra;
                        break;
                    }
                }
                return annotationShapeColor(tag, extra);
            },
            central);
    centralLayout->addWidget(m_tagsPanel);
    // The source enables the image-tags panel by default (v4.2.1); the
    // user can still hide it through the View toggle.
    m_tagsVisibilityExplicit = false;
    connect(m_tagsPanel, &AnnotationImageTags::tagsChanged, this,
            [this](const QStringList&) { syncTagsToDocument(); });
    connect(m_tagsPanel, &AnnotationImageTags::statusMessage, this,
            [this](const QString& message) { m_status->setText(message); });

    auto* modelLayout = new QVBoxLayout(modelPanel);
    modelLayout->setContentsMargins(0, 2, 2, 2);
    modelLayout->setSpacing(5);
    m_modelControlsScroll = new QScrollArea(modelPanel);
    m_modelControlsScroll->setObjectName(
            QStringLiteral("model_selection_scroll_area"));
    m_modelControlsScroll->setFrameShape(QFrame::NoFrame);
    m_modelControlsScroll->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    m_modelControlsScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    m_modelControlsScroll->setWidgetResizable(true);
    m_modelControlsScroll->setSizePolicy(QSizePolicy::Expanding,
                                         QSizePolicy::Fixed);
    auto* modelControls = new QWidget(m_modelControlsScroll);
    auto* modelRow = new QHBoxLayout(modelControls);
    modelRow->setContentsMargins(0, 0, 0, 0);
    modelRow->setSpacing(6);
    m_modelControlsScroll->setWidget(modelControls);
    modelControls->installEventFilter(this);
    connect(m_modelControlsScroll->horizontalScrollBar(),
            &QScrollBar::rangeChanged, this,
            &AnnotationWindow::updateModelControlsHeight);
    m_model = new QComboBox(modelPanel);
    m_model->setObjectName(QStringLiteral("AnnotationModelFamily"));
    auto* browseModels = new QPushButton(tr("Browse models..."), modelPanel);
    browseModels->setObjectName(QStringLiteral("AnnotationModelBrowse"));
    browseModels->setToolTip(
            tr("Search supported AICore tasks and GGUF model files"));
    connect(browseModels, &QPushButton::clicked, this, [this]() {
        QDialog dialog(this);
        dialog.setObjectName(QStringLiteral("AnnotationModelPicker"));
        dialog.setWindowTitle(tr("Select an AICore model or service"));
        dialog.resize(620, 520);
        auto* layout = new QVBoxLayout(&dialog);
        auto* search = new QLineEdit(&dialog);
        search->setObjectName(QStringLiteral("AnnotationModelSearch"));
        search->setPlaceholderText(
                tr("Search task, model family, or GGUF filename"));
        search->setClearButtonEnabled(true);
        auto* favoritesOnly = new QCheckBox(tr("Favorites only"), &dialog);
        favoritesOnly->setObjectName(
                QStringLiteral("AnnotationModelFavoritesOnly"));
        auto* tree = new QTreeWidget(&dialog);
        tree->setObjectName(QStringLiteral("AnnotationModelCatalog"));
        tree->setColumnCount(3);
        tree->setHeaderLabels({tr("AICore task, model, or service"),
                               tr("Local cache"), tr("Favorite")});
        tree->setColumnWidth(1, 132);
        tree->setColumnWidth(2, 72);
        tree->setSelectionMode(QAbstractItemView::SingleSelection);
        tree->setUniformRowHeights(true);
        auto* noResults = new QLabel(tr("No models found."), &dialog);
        noResults->setObjectName(QStringLiteral("AnnotationModelEmpty"));
        noResults->setAlignment(Qt::AlignCenter);
        noResults->setStyleSheet(
                QStringLiteral("color: %1; font-size: 14px; padding: 20px;")
                        .arg(palette().color(QPalette::Window).lightness() < 128
                                     ? "#aeaeb2"
                                     : "#86868b"));
        const QStringList favorites =
                QSettings()
                        .value(QStringLiteral(
                                "qAnyLabeling/annotationModelFavorites"))
                        .toStringList();
        QHash<QString, QTreeWidgetItem*> taskItems;
        QHash<QString, QTreeWidgetItem*> familyItems;
        QHash<QString, QString> modelCacheDirectories;
        QSet<QString> seen;
        const auto keyFor = [](const Model& model) {
            QString key = model.task;
            key += QLatin1Char('\n');
            key += model.filename;
            if (!model.localPath.isEmpty())
                key += QLatin1Char('\n') + model.localPath + QLatin1Char('\n') +
                       model.templateFamily;
            return key;
        };
        for (const Model& model : m_models) {
            if (model.family.isEmpty() || model.filename.isEmpty()) continue;
            const QString key = keyFor(model);
            if (seen.contains(key)) continue;
            seen.insert(key);
            auto* task = taskItems.value(model.task, nullptr);
            if (!task) {
                task = new QTreeWidgetItem(tree);
                task->setText(0, tr("Task: %1").arg(model.task));
                task->setFlags(task->flags() & ~Qt::ItemIsSelectable);
                taskItems.insert(model.task, task);
            }
            QString familyKey = model.task;
            familyKey += QLatin1Char('\n');
            familyKey += model.family;
            auto* family = familyItems.value(familyKey, nullptr);
            if (!family) {
                family = new QTreeWidgetItem(task);
                family->setText(0, model.family);
                family->setFlags(family->flags() & ~Qt::ItemIsSelectable);
                familyItems.insert(familyKey, family);
            }
            auto* variant = new QTreeWidgetItem(family);
            variant->setText(0,
                             model.localPath.isEmpty()
                                     ? model.filename
                                     : QFileInfo(model.localPath).fileName());
            variant->setToolTip(0, model.localPath.isEmpty() ? model.filename
                                                             : model.localPath);
            variant->setData(0, Qt::UserRole, model.filename);
            variant->setData(0, Qt::UserRole + 1, model.family);
            variant->setData(0, Qt::UserRole + 2, model.task);
            variant->setData(0, Qt::UserRole + 3, key);
            const bool service =
                    model.task == QStringLiteral("remote-server") ||
                    model.task == QStringLiteral("grounding_dino_api");
            if (!service && !modelCacheDirectories.contains(model.task))
                modelCacheDirectories.insert(model.task,
                                             modelCacheDirectory(model.task));
            const QString directory = modelCacheDirectories.value(model.task);
            const QString path =
                    !model.localPath.isEmpty() ? model.localPath
                    : directory.isEmpty()
                            ? QString()
                            : QDir(directory).filePath(model.filename);
            QString cacheStatus;
            QString cacheDetails;
            if (service) {
                cacheStatus = tr("Service");
                cacheDetails = tr("Uses a configured inference service.");
            } else if (path.isEmpty()) {
                cacheStatus = tr("Unavailable");
                cacheDetails = tr("AICore did not provide a model cache path.");
            } else if (!QFileInfo::exists(path)) {
                cacheStatus = !model.localPath.isEmpty() ? tr("Missing file")
                              : model.url.isEmpty()      ? tr("Convert locally")
                                                         : tr("Not cached");
                cacheDetails = !model.localPath.isEmpty() ? path
                               : model.url.isEmpty()
                                       ? tr("This catalog row has no published "
                                            "download; provide the converted "
                                            "GGUF at the AICore cache path.")
                                       : tr("The model will be downloaded and "
                                            "integrity checked when inference "
                                            "starts.");
            } else {
                const bool gguf = model.filename.endsWith(
                        QStringLiteral(".gguf"), Qt::CaseInsensitive);
                // Display presence without hashing; Run prepares pinned
                // files asynchronously before they reach inference.
                if (ecvAssetIntegrity::isVerified(
                            path, {}, 64 * 1024, gguf,
                            ecvAssetIntegrity::OnMiss::CheapChecksOnly)) {
                    cacheStatus = model.localPath.isEmpty() ? tr("Cached")
                                                            : tr("Custom file");
                    cacheDetails =
                            !model.localPath.isEmpty()
                                    ? tr("User-owned GGUF: %1\nTemplate: %2\n"
                                         "The task checks model compatibility "
                                         "when loading.")
                                              .arg(path, model.templateFamily)
                                    : tr("File is present in the AICore cache "
                                         "and passes the local cache checks. "
                                         "This view does not hash model files; "
                                         "the shared catalog download path "
                                         "checks "
                                         "the pinned digest when fetching.");
                } else {
                    cacheStatus = model.localPath.isEmpty()
                                          ? tr("Invalid cache")
                                          : tr("Invalid file");
                    cacheDetails =
                            !model.localPath.isEmpty()
                                    ? path
                                    : tr("Cached file failed the AICore "
                                         "integrity or format check; inference "
                                         "will replace it when a catalog "
                                         "download "
                                         "is available.");
                }
            }
            variant->setText(1, cacheStatus);
            variant->setToolTip(1, cacheDetails);
            variant->setFlags(variant->flags() | Qt::ItemIsUserCheckable);
            variant->setCheckState(
                    2, favorites.contains(key) ? Qt::Checked : Qt::Unchecked);
            if (model.family == m_model->currentText() &&
                model.filename == m_quant->currentData().toString())
                tree->setCurrentItem(variant);
        }
        auto* help = new QLabel(
                tr("The picker lists AICore task models and supported "
                   "services. Local GGUF files are downloaded and verified "
                   "through their task catalog when you run inference."),
                &dialog);
        help->setWordWrap(true);
        auto* buttons = new QDialogButtonBox(
                QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
        auto* files = new QHBoxLayout;
        auto* importModel = new QPushButton(tr("Import GGUF..."), &dialog);
        importModel->setObjectName(QStringLiteral("AnnotationModelImport"));
        importModel->setToolTip(
                tr("Select a catalog model as the task template, then choose a "
                   "compatible GGUF."));
        auto* openFolder = new QPushButton(tr("Open folder"), &dialog);
        openFolder->setObjectName(QStringLiteral("AnnotationModelFolder"));
        auto* removeModel = new QPushButton(&dialog);
        removeModel->setObjectName(QStringLiteral("AnnotationModelRemove"));
        files->addWidget(importModel);
        files->addWidget(openFolder);
        files->addWidget(removeModel);
        files->addStretch();
        QString importedFamily;
        QString importedFilename;
        const auto selectedModel = [this, tree]() -> const Model* {
            const auto* item = tree->currentItem();
            if (!item || item->isHidden()) return nullptr;
            const QString family = item->data(0, Qt::UserRole + 1).toString();
            const QString filename = item->data(0, Qt::UserRole).toString();
            for (const auto& model : m_models)
                if (model.family == family && model.filename == filename)
                    return &model;
            return nullptr;
        };
        buttons->button(QDialogButtonBox::Ok)->setText(tr("Select model"));
        buttons->button(QDialogButtonBox::Ok)->setEnabled(false);
        layout->addWidget(search);
        layout->addWidget(favoritesOnly);
        layout->addWidget(tree, 1);
        layout->addWidget(noResults, 1);
        layout->addWidget(help);
        layout->addLayout(files);
        layout->addWidget(buttons);
        const auto isVariant = [](const QTreeWidgetItem* item) {
            return item && !item->data(0, Qt::UserRole).toString().isEmpty();
        };
        const auto updateSelection = [this, tree, buttons, isVariant,
                                      selectedModel, importModel, openFolder,
                                      removeModel]() {
            buttons->button(QDialogButtonBox::Ok)
                    ->setEnabled(isVariant(tree->currentItem()) &&
                                 !tree->currentItem()->isHidden());
            const Model* model = selectedModel();
            const bool local =
                    model && model->filename.endsWith(QStringLiteral(".gguf"),
                                                      Qt::CaseInsensitive);
            const bool idle = !m_inferenceRunning && !m_batchRunning &&
                              !m_downloader->isBusy();
            importModel->setEnabled(idle && local &&
                                    model->localPath.isEmpty());
            openFolder->setEnabled(local);
            removeModel->setText(model && !model->localPath.isEmpty()
                                         ? tr("Remove reference")
                                         : tr("Delete cached file..."));
            const QString path =
                    !local ? QString()
                    : !model->localPath.isEmpty()
                            ? model->localPath
                            : QDir(modelCacheDirectory(model->task))
                                      .filePath(model->filename);
            removeModel->setEnabled(
                    idle && local &&
                    (!model->localPath.isEmpty() || QFileInfo::exists(path)));
        };
        const auto releaseModelForPath = [this, &dialog](const QString& path) {
            if (!m_worker || !m_thread || !m_thread->isRunning() ||
                !QMetaObject::invokeMethod(m_worker, "releaseModelForPath",
                                           Qt::BlockingQueuedConnection,
                                           Q_ARG(QString, path))) {
                QMessageBox::warning(&dialog, tr("Cannot delete model"),
                                     tr("The cached file is in use or cannot "
                                        "be removed:\n%1")
                                             .arg(path));
                return false;
            }
            return true;
        };
        const auto clearSelectedModel = [this]() {
            ++m_promptRevision;
            ++m_generation;
            clearAutoLabelingMarks();
            m_canvas->setTool(QStringLiteral("edit"));
            m_model->setCurrentIndex(0);
            updateInstruction();
        };
        connect(m_worker, &AnnotationWorker::finished, &dialog,
                [updateSelection](const AnnotationInference&) {
                    updateSelection();
                });
        connect(m_downloader, &ecvModelDownloader::finished, &dialog,
                [updateSelection](bool, const QString&) { updateSelection(); });
        connect(importModel, &QPushButton::clicked, &dialog, [&]() {
            const Model* model = selectedModel();
            if (!model || !importModel->isEnabled()) return;
            // Copy the template before appending can reallocate m_models.
            const QString family = model->family;
            const QString filename = model->filename;
            const QString path = QFileDialog::getOpenFileName(
                    &dialog, tr("Import compatible GGUF"), QString(),
                    tr("Model files (*.gguf *.yaml *.yml)") +
                            QStringLiteral(";;") + tr("GGUF models (*.gguf)"));
            if (path.isEmpty()) return;
            const QString suffix = QFileInfo(path).suffix().toLower();
            if (suffix == QStringLiteral("yaml") ||
                suffix == QStringLiteral("yml")) {
                QString error;
                if (!importCustomModelRecipe(path, &error)) {
                    QMessageBox::warning(&dialog, tr("Cannot import model"),
                                         error);
                    return;
                }
                importedFamily = m_model->currentText();
                importedFilename = m_quant->currentData().toString();
                dialog.accept();
                return;
            }
            if (!QFileInfo(path).isReadable() ||
                !path.endsWith(QStringLiteral(".gguf"), Qt::CaseInsensitive) ||
                !ecvAssetIntegrity::isVerified(
                        path, {}, 64 * 1024, true,
                        ecvAssetIntegrity::OnMiss::CheapChecksOnly)) {
                QMessageBox::warning(
                        &dialog, tr("Cannot import model"),
                        tr("Select a readable GGUF model of at least 64 KiB."));
                return;
            }
            importedFamily = addCustomModel(path, family, filename);
            if (importedFamily.isEmpty()) {
                QMessageBox::warning(
                        &dialog, tr("Cannot import model"),
                        tr("Select a readable GGUF model of at least 64 KiB."));
                return;
            }
            importedFilename = filename;
            saveCustomModels();
            dialog.accept();
        });
        connect(openFolder, &QPushButton::clicked, &dialog, [&]() {
            const Model* model = selectedModel();
            if (!model || !openFolder->isEnabled()) return;
            const QString directory =
                    model->localPath.isEmpty()
                            ? modelCacheDirectory(model->task)
                            : QFileInfo(model->localPath).absolutePath();
            if (QDir().mkpath(directory))
                QDesktopServices::openUrl(QUrl::fromLocalFile(directory));
        });
        connect(removeModel, &QPushButton::clicked, &dialog, [&]() {
            const Model* model = selectedModel();
            if (!model || !removeModel->isEnabled()) return;
            if (!model->localPath.isEmpty()) {
                const QString family = model->family;
                const QString path = model->localPath;
                const bool selected =
                        family == m_model->currentText() &&
                        model->filename == m_quant->currentData().toString();
                if (!releaseModelForPath(path)) return;
                m_models.erase(std::remove_if(m_models.begin(), m_models.end(),
                                              [&](const Model& item) {
                                                  return item.family == family;
                                              }),
                               m_models.end());
                saveCustomModels();
                m_model->removeItem(m_model->findText(family));
                if (selected) clearSelectedModel();
                dialog.reject();
                return;
            }
            const QString directory = modelCacheDirectory(model->task);
            const QString path = QDir(directory).filePath(model->filename);
            if (directory.isEmpty() ||
                QMessageBox::question(
                        &dialog, tr("Delete cached model"),
                        tr("Delete this cached file? Other tasks may use it "
                           "and will need to download it again.\n\n%1")
                                .arg(path),
                        QMessageBox::Yes | QMessageBox::No,
                        QMessageBox::No) != QMessageBox::Yes)
                return;
            // Coordinate with the shared downloader's destination owner.
            QLockFile lock(QDir(QDir(directory).canonicalPath())
                                   .filePath(model->filename +
                                             QStringLiteral(".download.lock")));
            lock.setStaleLockTime(0);
            if (!lock.tryLock(0)) {
                QMessageBox::warning(&dialog, tr("Cannot delete model"),
                                     tr("The cached file is in use or cannot "
                                        "be removed:\n%1")
                                             .arg(path));
                return;
            }
            const bool selected =
                    model->family == m_model->currentText() &&
                    model->filename == m_quant->currentData().toString();
            if (!releaseModelForPath(path)) return;
            if (!QFile::remove(path)) {
                QMessageBox::warning(&dialog, tr("Cannot delete model"),
                                     tr("The cached file is in use or cannot "
                                        "be removed:\n%1")
                                             .arg(path));
                return;
            }
            if (selected) clearSelectedModel();
            tree->currentItem()->setText(1, tr("Not cached"));
            tree->currentItem()->setToolTip(1, path);
            updateSelection();
        });
        connect(tree, &QTreeWidget::currentItemChanged, &dialog,
                [updateSelection](QTreeWidgetItem*, QTreeWidgetItem*) {
                    updateSelection();
                });
        connect(tree, &QTreeWidget::itemChanged, &dialog,
                [](QTreeWidgetItem* item, int column) {
                    if (column != 2 ||
                        item->data(0, Qt::UserRole).toString().isEmpty())
                        return;
                    QStringList updated =
                            QSettings()
                                    .value(QStringLiteral(
                                            "qAnyLabeling/"
                                            "annotationModelFavorites"))
                                    .toStringList();
                    const QString key =
                            item->data(0, Qt::UserRole + 3).toString();
                    if (item->checkState(2) == Qt::Checked) {
                        if (!updated.contains(key)) updated.append(key);
                    } else {
                        updated.removeAll(key);
                    }
                    QSettings().setValue(
                            QStringLiteral(
                                    "qAnyLabeling/annotationModelFavorites"),
                            updated);
                });
        std::function<bool(QTreeWidgetItem*, const QString&, bool)> filterItem;
        filterItem = [&filterItem](QTreeWidgetItem* item, const QString& query,
                                   bool onlyFavorites) {
            const bool variant =
                    !item->data(0, Qt::UserRole).toString().isEmpty();
            bool childVisible = false;
            for (int row = 0; row < item->childCount(); ++row)
                childVisible =
                        filterItem(item->child(row), query, onlyFavorites) ||
                        childVisible;
            bool visible = childVisible;
            if (variant) {
                const bool matchesQuery =
                        AnnotationChatConfig::modelNameMatches(
                                query,
                                item->data(0, Qt::UserRole + 1).toString(),
                                0.7) ||
                        AnnotationChatConfig::modelNameMatches(
                                query, item->text(0), 0.7);
                const bool isFavorite = item->checkState(2) == Qt::Checked;
                visible = matchesQuery && (!onlyFavorites || isFavorite);
            }
            item->setHidden(!visible);
            return visible;
        };
        const auto applyFilter = [&]() {
            const QString query = search->text();
            bool visible = false;
            for (int row = 0; row < tree->topLevelItemCount(); ++row)
                visible = filterItem(tree->topLevelItem(row), query,
                                     favoritesOnly->isChecked()) ||
                          visible;
            tree->setVisible(visible);
            noResults->setVisible(!visible);
            updateSelection();
        };
        connect(search, &QLineEdit::textChanged, &dialog,
                [applyFilter](const QString&) { applyFilter(); });
        connect(favoritesOnly, &QCheckBox::toggled, &dialog,
                [applyFilter](bool) { applyFilter(); });
        connect(tree, &QTreeWidget::itemChanged, &dialog,
                [applyFilter](QTreeWidgetItem*, int) { applyFilter(); });
        connect(tree, &QTreeWidget::itemDoubleClicked, &dialog,
                [&dialog, isVariant](QTreeWidgetItem* item, int) {
                    if (isVariant(item)) dialog.accept();
                });
        connect(buttons, &QDialogButtonBox::accepted, &dialog,
                &QDialog::accept);
        connect(buttons, &QDialogButtonBox::rejected, &dialog,
                &QDialog::reject);
        tree->expandAll();
        applyFilter();
        updateSelection();
        if (dialog.exec() != QDialog::Accepted) return;
        if (importedFamily.isEmpty() && !isVariant(tree->currentItem())) return;
        const QTreeWidgetItem* selected = tree->currentItem();
        const QString family =
                importedFamily.isEmpty()
                        ? selected->data(0, Qt::UserRole + 1).toString()
                        : importedFamily;
        const QString filename =
                importedFamily.isEmpty()
                        ? selected->data(0, Qt::UserRole).toString()
                        : importedFilename;
        const int familyIndex = m_model->findText(family);
        if (familyIndex < 0) return;
        m_model->setCurrentIndex(familyIndex);
        const int variantIndex = m_quant->findData(filename);
        if (variantIndex >= 0) m_quant->setCurrentIndex(variantIndex);
    });
    m_quant = new QComboBox(modelPanel);
    m_quant->setObjectName(QStringLiteral("AnnotationQuantization"));
    m_backend = new QComboBox(modelPanel);
    m_backend->setObjectName(QStringLiteral("AnnotationBackend"));
    m_textModel = new QComboBox(modelPanel);
    m_textModel->setObjectName(QStringLiteral("AnnotationTextEncoder"));
    m_textModel->setToolTip(tr("Text encoder and quantization"));
    m_textModel->setVisible(false);
    m_faceLandmark = new QComboBox(modelPanel);
    m_faceLandmark->setObjectName(QStringLiteral("FaceLandmarkModel"));
    m_faceLandmark->setToolTip(tr("Face landmark model"));
    m_faceLandmark->setVisible(false);
    m_samText = new QLineEdit(modelPanel);
    m_samText->setObjectName(QStringLiteral("SamTextPrompt"));
    m_samText->setPlaceholderText(tr("SAM 3 text prompt"));
    m_samText->setClearButtonEnabled(true);
    m_samText->setMinimumWidth(180);
    m_samText->setVisible(false);
    m_gdMode = new QComboBox(modelPanel);
    m_gdMode->setObjectName(QStringLiteral("GroundingDinoApiMode"));
    m_gdMode->setToolTip(tr("GroundingDINO API model"));
    // Upstream set_groundingdino_mode: the widget key maps to the service
    // model name; the first entry is the upstream default.
    for (const QString& mode : GroundingDinoApiClient::modes())
        m_gdMode->addItem(GroundingDinoApiClient::apiModelName(mode), mode);
    {
        QSettings settings;
        const int saved = m_gdMode->findData(
                settings.value(QStringLiteral("qAnyLabeling/groundingDinoMode"))
                        .toString());
        if (saved >= 0) m_gdMode->setCurrentIndex(saved);
    }
    connect(m_gdMode, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int) {
                QSettings settings;
                settings.setValue(
                        QStringLiteral("qAnyLabeling/groundingDinoMode"),
                        m_gdMode->currentData().toString());
            });
    m_gdTokenButton = new QPushButton(modelPanel);
    m_gdTokenButton->setObjectName(QStringLiteral("GroundingDinoApiToken"));
    // Upstream button_set_api_token.
    connect(m_gdTokenButton, &QPushButton::clicked, this, [this]() {
        QSettings settings;
        const QString tokenKey =
                QStringLiteral("qAnyLabeling/groundingDinoToken");
        const QString current = GroundingDinoApiClient::configuredToken();
        bool ok = false;
        const QString token = QInputDialog::getText(
                this, tr("GroundingDINO API token"), tr("API token:"),
                QLineEdit::Password, current, &ok);
        if (!ok) return;
        settings.setValue(tokenKey, token);
        refreshQuantizations();
    });
    m_gdMode->setVisible(false);
    m_gdTokenButton->setVisible(false);
    m_upnMode = new QComboBox(modelPanel);
    m_upnMode->setObjectName(QStringLiteral("UpnMode"));
    m_upnMode->addItem(tr("Coarse-grained objects"),
                       QStringLiteral("coarse_grained_prompt"));
    m_upnMode->addItem(tr("Fine-grained objects"),
                       QStringLiteral("fine_grained_prompt"));
    m_upnMode->setVisible(false);
    connect(m_upnMode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this] { ++m_promptRevision; });
    m_gkdSupportButton = new QPushButton(tr("Use selected points"), modelPanel);
    m_gkdSupportButton->setObjectName(QStringLiteral("GkdVisualSupport"));
    m_gkdSupportButton->setToolTip(
            tr("Use selected point annotations on this image as a reusable GKD "
               "support example"));
    m_gkdSupportButton->setVisible(false);
    m_wevisoneTask = new QComboBox(modelPanel);
    m_wevisoneTask->setObjectName(QStringLiteral("WeVisOneTask"));
    m_wevisoneTask->setToolTip(tr("WeVisOne-VL task"));
    // Upstream task names of the WeVisOne-VL panel, each carrying the
    // aicore_wevisone_run_image task name.
    const auto taskLabel = [this](const QString& id) {
        if (id == QStringLiteral("detection")) return tr("Object Detection");
        if (id == QStringLiteral("referring"))
            return tr("Referring Localization");
        if (id == QStringLiteral("point")) return tr("Pointing");
        if (id == QStringLiteral("count_box")) return tr("Counting with Boxes");
        if (id == QStringLiteral("count_point"))
            return tr("Counting with Points");
        if (id == QStringLiteral("ocr_grounding")) return tr("Text Grounding");
        if (id == QStringLiteral("segmentation"))
            return tr("Text Segmentation");
        if (id == QStringLiteral("matting")) return tr("Text Matting");
        if (id == QStringLiteral("visual_prompt"))
            return tr("Visual Prompting");
        if (id == QStringLiteral("freeform")) return tr("Freeform");
        return id == QStringLiteral("ocr") ? tr("OCR") : id;
    };
    for (const QString& id : WeVisOneLabeling::taskIds())
        m_wevisoneTask->addItem(taskLabel(id), id);
    m_wevisoneTask->setVisible(false);
    connect(m_wevisoneTask, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this]() {
                ++m_promptRevision;
                ++m_generation;
                updateWeVisOnePrompt();
            });
    m_florenceTask = new QComboBox(modelPanel);
    m_florenceTask->setObjectName(QStringLiteral("Florence2Task"));
    m_florenceTask->setToolTip(tr("Florence-2 task"));
    for (int index = 0; index < aicore_vision_language_task_count(); ++index) {
        const auto* task = aicore_vision_language_task_at(index);
        m_florenceTask->addItem(QString::fromUtf8(task->display_name),
                                QString::fromUtf8(task->id));
    }
    m_florenceTask->setVisible(false);
    connect(m_florenceTask, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this]() {
                ++m_promptRevision;
                ++m_generation;
                const auto* task = aicore_vision_language_task_at(
                        m_florenceTask->currentIndex());
                m_samText->setEnabled(task &&
                                      task->input_kind ==
                                              AICORE_VISION_LANGUAGE_TEXT);
                m_samText->setPlaceholderText(tr("Category or expression"));
            });
    m_groundingOutput = new QComboBox(modelPanel);
    m_groundingOutput->setObjectName(
            QStringLiteral("AnnotationGroundingOutput"));
    connect(m_groundingOutput,
            QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this] { ++m_promptRevision; });
    m_groundingKeywords = new QLineEdit(modelPanel);
    m_groundingKeywords->setObjectName(
            QStringLiteral("AnnotationGroundingKeywords"));
    m_groundingKeywords->setPlaceholderText(tr("Keywords (optional)"));
    m_groundingKeywords->setToolTip(
            tr("Comma-separated keywords from the input text"));
    connect(m_groundingKeywords, &QLineEdit::textChanged, this,
            [this] { ++m_promptRevision; });
    m_confidence = new QDoubleSpinBox(modelPanel);
    m_confidence->setObjectName(QStringLiteral("AnnotationConfidence"));
    m_iou = new QDoubleSpinBox(modelPanel);
    m_iou->setObjectName(QStringLiteral("AnnotationIou"));
    m_iou->setToolTip(tr("IoU threshold"));
    m_iou->setRange(0.0, 1.0);
    m_iou->setSingleStep(0.05);
    m_iou->setDecimals(2);
    m_iou->setValue(0.7);
    m_model->setToolTip(tr("Model family"));
    m_quant->setToolTip(tr("Weight quantization"));
    m_backend->setToolTip(tr("Inference backend"));
    m_confidence->setToolTip(tr("Confidence threshold"));
    m_confidence->setRange(0.0, 1.0);
    m_confidence->setSingleStep(0.05);
    m_confidence->setValue(0.25);
    m_confidence->setDecimals(2);
    m_slicedDetection = new QCheckBox(tr("Sliced"), modelPanel);
    m_slicedDetection->setObjectName(QStringLiteral("SlicedDetection"));
    m_slicedDetection->setToolTip(tr("SAHI tiled detection for small objects"));
    m_sliceWidth = new QSpinBox(modelPanel);
    m_sliceHeight = new QSpinBox(modelPanel);
    for (QSpinBox* spin : {m_sliceWidth, m_sliceHeight}) {
        spin->setRange(128, 4096);
        spin->setSingleStep(32);
        spin->setValue(512);
        spin->setSuffix(tr(" px"));
        spin->setVisible(false);
    }
    m_sliceWidth->setToolTip(tr("SAHI slice width"));
    m_sliceHeight->setToolTip(tr("SAHI slice height"));
    m_sliceOverlap = new QDoubleSpinBox(modelPanel);
    m_sliceOverlap->setRange(0.0, 0.9);
    m_sliceOverlap->setSingleStep(0.05);
    m_sliceOverlap->setValue(0.2);
    m_sliceOverlap->setDecimals(2);
    m_sliceOverlap->setToolTip(tr("SAHI overlap ratio"));
    m_sliceOverlap->setVisible(false);
    // Upstream mask_fineness_slider: the Douglas-Peucker tolerance factor of
    // the mask contours (default 10 -> 0.001); the models declaring the
    // slider show it (see annotationHasMaskFineness).
    m_maskFineness = new QSlider(Qt::Horizontal, modelPanel);
    m_maskFineness->setObjectName(QStringLiteral("AnnotationMaskFineness"));
    m_maskFineness->setToolTip(
            tr("Adjust mask fineness: lower=finer, higher=coarser [Default: "
               "0.001]"));
    m_maskFineness->setRange(1, 100);
    m_maskFineness->setValue(10);
    m_maskFineness->setVisible(false);
    m_maskFinenessLabel = new QLabel(modelPanel);
    m_maskFinenessLabel->setObjectName(
            QStringLiteral("AnnotationMaskFinenessValue"));
    m_maskFinenessLabel->setVisible(false);
    connect(m_maskFineness, &QSlider::valueChanged, m_maskFinenessLabel,
            [this] {
                m_maskFinenessLabel->setText(
                        QString::number(maskEpsilon(), 'f', 4));
            });
    m_maskFinenessLabel->setText(QString::number(maskEpsilon(), 'f', 4));
    m_automaticMasks = new QPushButton(tr("AMG"), modelPanel);
    m_automaticMasks->setObjectName(
            QStringLiteral("AnnotationSegmentEverything"));
    m_automaticMasks->setToolTip(
            tr("Segment everything with a 32 x 32 point grid"));
    m_automaticMasks->setVisible(false);
    connect(m_automaticMasks, &QPushButton::clicked, this, [this] {
        if (m_inferenceRunning) {
            m_worker->cancel();
            m_status->setText(tr("Cancelling automatic segmentation..."));
            return;
        }
        if (m_image.isNull() || m_batchRunning || m_downloader->isBusy())
            return;
        if (!m_automaticMasksConfirmed) {
            if (QMessageBox::warning(
                        this, tr("AMG"),
                        tr("AMG may take a long time to process the current "
                           "image. Do you want to continue?"),
                        QMessageBox::Yes | QMessageBox::No,
                        QMessageBox::No) != QMessageBox::Yes)
                return;
            m_automaticMasksConfirmed = true;
        }
        m_automaticMasksRequested = true;
        runDetection();
        if (!m_inferenceRunning && !m_downloader->isBusy())
            m_automaticMasksRequested = false;
    });
    m_groundingCrop = new QPushButton(tr("Cropping"), modelPanel);
    m_groundingCrop->setObjectName(QStringLiteral("AnnotationGroundingCrop"));
    m_groundingCrop->setCheckable(true);
    m_groundingCrop->setToolTip(
            tr("Segment the prompt box with 20% padding and restore image "
               "coordinates"));
    m_groundingCrop->setVisible(false);
    connect(m_groundingCrop, &QPushButton::toggled, this,
            [this] { ++m_promptRevision; });
    // Upstream toggle_preserve_existing_annotations: checked (Replace (Off))
    // appends the new shapes instead of overwriting the canvas.
    m_replaceToggle = new QPushButton(modelPanel);
    m_replaceToggle->setObjectName(QStringLiteral("AnnotationReplaceToggle"));
    m_replaceToggle->setCheckable(true);
    m_replaceToggle->setVisible(false);
    connect(m_replaceToggle, &QPushButton::toggled, this,
            &AnnotationWindow::updateReplaceToggle);
    updateReplaceToggle(false);
    m_resetTracker = new QPushButton(tr("Reset Tracker"), modelPanel);
    m_resetTracker->setObjectName(QStringLiteral("AnnotationResetTracker"));
    m_resetTracker->setVisible(false);
    connect(m_resetTracker, &QPushButton::clicked, this, [this] {
        if (m_quant->currentData() == QStringLiteral("remote-server")) {
            if (m_remoteClient) m_remoteClient->setResetTracker();
        } else if (m_worker) {
            QMetaObject::invokeMethod(m_worker, "resetTracker",
                                      Qt::QueuedConnection);
        }
    });
    m_classesFilterButton = new QPushButton(tr("Classes"), modelPanel);
    m_classesFilterButton->setObjectName(
            QStringLiteral("AnnotationClassesFilter"));
    m_classesFilterButton->setVisible(false);
    connect(m_classesFilterButton, &QPushButton::clicked, this, [this]() {
        const bool remote =
                m_quant->currentData() == QStringLiteral("remote-server");
        QStringList vocabulary;
        QStringList selected;
        if (remote) {
            if (!m_remoteClient) return;
            const auto info = m_remoteClient->modelInfo();
            const auto classes = info.value(QStringLiteral("classes"));
            if (classes.isArray()) {
                for (const auto& value : classes.toArray())
                    vocabulary.append(value.toString());
            } else {
                const auto object = classes.toObject();
                for (auto it = object.constBegin(); it != object.constEnd();
                     ++it)
                    vocabulary.append(it.value().toString());
            }
            if (vocabulary.isEmpty()) return;
            const auto raw = m_remoteClient->filterClasses().toArray();
            for (const auto& value : raw) {
                if (value.isDouble() && classes.isArray()) {
                    const int index = value.toInt(-1);
                    if (index >= 0 && index < vocabulary.size())
                        selected.append(vocabulary[index]);
                } else
                    selected.append(value.toString());
            }
        } else {
            const auto model = std::find_if(
                    m_models.cbegin(), m_models.cend(),
                    [this](const Model& item) {
                        return item.family == m_model->currentText() &&
                               item.filename ==
                                       m_quant->currentData().toString();
                    });
            if (model == m_models.cend()) return;
            const QString path =
                    model->localPath.isEmpty()
                            ? QDir(modelCacheDirectory(model->task))
                                      .filePath(model->filename)
                            : model->localPath;
            const auto readNames =
                    model->task.startsWith(QLatin1String("dfine-"))
                            ? aicore_dfine_model_class_names
                    : model->task.startsWith(QLatin1String("rfdetr-"))
                            ? aicore_rfdetr_model_class_names
                            : aicore_yolo_model_class_names;
            const int count = readNames(
                    path.toUtf8().constData(),
                    [](void* list, int32_t, const char* name) {
                        if (*name)
                            static_cast<QStringList*>(list)->append(
                                    QString::fromUtf8(name));
                    },
                    &vocabulary);
            if (count <= 0 || vocabulary.isEmpty()) {
                m_status->setText(
                        tr("Prepare the selected model before filtering "
                           "its classes"));
                return;
            }
            selected = m_filterClasses;
        }
        if (!vocabulary.isEmpty()) {
            QDialog dialog(this);
            dialog.setObjectName(
                    QStringLiteral("AnnotationClassesFilterDialog"));
            dialog.setWindowTitle(tr("Filter Classes"));
            dialog.setMinimumSize(520, 400);
            const bool dark =
                    palette().color(QPalette::Window).lightness() < 128;
            dialog.setStyleSheet(chatStyle("workspace_dialog", dark) +
                                 chatStyle("classes_filter_list", dark));
            auto* layout = new QVBoxLayout(&dialog);
            layout->setContentsMargins(16, 16, 16, 16);
            layout->setSpacing(10);
            auto* search = new QLineEdit(&dialog);
            search->setObjectName(QStringLiteral("AnnotationClassSearch"));
            search->setPlaceholderText(tr("Search classes..."));
            search->setFixedHeight(32);
            search->setStyleSheet(chatStyle("classes_filter_search", dark));
            auto* icon = new QLabel(search);
            icon->setPixmap(newIcon(QStringLiteral("search")).pixmap(16, 16));
            icon->setFixedSize(16, 16);
            icon->move(10, 8);
            icon->setStyleSheet(
                    QStringLiteral("background-color: transparent;"));
            layout->addWidget(search);
            auto* list = new QListWidget(&dialog);
            list->setObjectName(QStringLiteral("AnnotationFilterClasses"));
            list->setUniformItemSizes(true);
            list->setSelectionMode(QAbstractItemView::NoSelection);
            for (const auto& name : vocabulary) {
                auto* item = new QListWidgetItem(name, list);
                item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
                item->setCheckState(selected.isEmpty() ||
                                                    selected.contains(name)
                                            ? Qt::Checked
                                            : Qt::Unchecked);
                item->setSizeHint(QSize(0, 28));
            }
            layout->addWidget(list);
            auto* buttons = new QHBoxLayout;
            buttons->setContentsMargins(0, 4, 0, 0);
            buttons->setSpacing(8);
            auto* toggle = new QPushButton(&dialog);
            toggle->setObjectName(QStringLiteral("AnnotationToggleClasses"));
            toggle->setStyleSheet(chatStyle("workspace_cancel_btn", dark));
            const auto allVisibleChecked = [list] {
                for (int i = 0; i < list->count(); ++i)
                    if (!list->item(i)->isHidden() &&
                        list->item(i)->checkState() != Qt::Checked)
                        return false;
                return true;
            };
            const auto updateToggle = [this, toggle, allVisibleChecked] {
                toggle->setText(allVisibleChecked() ? tr("Deselect All")
                                                    : tr("Select All"));
            };
            connect(list, &QListWidget::itemChanged, &dialog, updateToggle);
            connect(toggle, &QPushButton::clicked, &dialog, [=] {
                const auto state =
                        allVisibleChecked() ? Qt::Unchecked : Qt::Checked;
                const QSignalBlocker blocker(list);
                for (int i = 0; i < list->count(); ++i)
                    if (!list->item(i)->isHidden())
                        list->item(i)->setCheckState(state);
                updateToggle();
            });
            // The source refreshes this caption only on a checkbox change.
            connect(search, &QLineEdit::textChanged, &dialog,
                    [list](const QString& text) {
                        const auto query = text.trimmed().toLower();
                        for (int i = 0; i < list->count(); ++i)
                            list->item(i)->setHidden(
                                    !query.isEmpty() &&
                                    !list->item(i)->text().toLower().contains(
                                            query));
                    });
            buttons->addWidget(toggle);
            buttons->addStretch();
            auto* cancel = new QPushButton(tr("Cancel"), &dialog);
            auto* confirm = new QPushButton(tr("Confirm"), &dialog);
            cancel->setObjectName(QStringLiteral("AnnotationCancelClasses"));
            confirm->setObjectName(QStringLiteral("AnnotationConfirmClasses"));
            cancel->setStyleSheet(chatStyle("workspace_cancel_btn", dark));
            confirm->setStyleSheet(chatStyle("workspace_ok_btn", dark));
            buttons->addWidget(cancel);
            buttons->addWidget(confirm);
            layout->addLayout(buttons);
            connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
            connect(confirm, &QPushButton::clicked, &dialog, &QDialog::accept);
            updateToggle();
            if (dialog.exec() != QDialog::Accepted) return;
            selected.clear();
            for (int i = 0; i < list->count(); ++i)
                if (list->item(i)->checkState() == Qt::Checked)
                    selected.append(list->item(i)->text());
            if (remote)
                m_remoteClient->setFilterClasses(selected);
            else
                m_filterClasses = selected;
            ++m_promptRevision;
            ++m_generation;
            return;
        }
    });
    m_sliceMergeThreshold = new QDoubleSpinBox(modelPanel);
    m_sliceMergeThreshold->setRange(0.01, 1.0);
    m_sliceMergeThreshold->setSingleStep(0.05);
    m_sliceMergeThreshold->setValue(0.45);
    m_sliceMergeThreshold->setDecimals(2);
    m_sliceMergeThreshold->setToolTip(tr("SAHI IOS merge threshold"));
    m_sliceMergeThreshold->setVisible(false);
    auto* runButton = new QPushButton(tr("Run (i)"), modelPanel);
    runButton->setObjectName(QStringLiteral("AnnotationRunModel"));
    runButton->setIcon(newIcon(QStringLiteral("auto-run")));
    runButton->setToolTip(
            tr("Selected boxes become SAM3 prompts when no point, box, or text "
               "prompt is set"));
    m_remoteModel = new QComboBox(modelPanel);
    m_remoteModel->setObjectName(QStringLiteral("AnnotationRemoteModel"));
    m_remoteTask = new QComboBox(modelPanel);
    m_remoteTask->setObjectName(QStringLiteral("AnnotationRemoteTask"));
    m_relateOptionsButton = new QPushButton(tr("Options..."), modelPanel);
    m_relateOptionsButton->setObjectName(
            QStringLiteral("AnnotationRelateOptions"));
    m_relateOptionsButton->setToolTip(
            tr("RelateAnything thresholds, edge caps and custom predicates"));
    m_relateOptionsButton->setVisible(false);
    m_objectTagger = new QComboBox(modelPanel);
    m_objectTagger->setObjectName(QStringLiteral("AnnotationObjectTagger"));
    m_objectTagger->setToolTip(tr("Describe each detected object with RAM"));
    m_objectTagger->addItem(tr("Object descriptions: off"), QString());
    m_objectTagger->setVisible(false);
    connect(m_objectTagger, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this]() {
                ++m_promptRevision;
                ++m_generation;
            });
    connect(m_relateOptionsButton, &QPushButton::clicked, this,
            &AnnotationWindow::openRelateOptions);
    m_ramOptionsButton = new QPushButton(tr("Tag options..."), modelPanel);
    m_ramOptionsButton->setObjectName(QStringLiteral("AnnotationRamOptions"));
    connect(m_ramOptionsButton, &QPushButton::clicked, this, [this]() {
        QDialog dialog(this);
        dialog.setObjectName(QStringLiteral("AnnotationRamOptionsDialog"));
        dialog.setWindowTitle(tr("RAM tag options"));
        auto* form = new QFormLayout(&dialog);
        auto* language = new QComboBox(&dialog);
        language->setObjectName(QStringLiteral("RamTagMode"));
        language->addItem(tr("English"), QStringLiteral("en"));
        language->addItem(tr("Chinese"), QStringLiteral("zh"));
        language->setCurrentIndex(language->findData(m_ramTagMode));
        auto* deleted = new QPlainTextEdit(&dialog);
        deleted->setObjectName(QStringLiteral("RamDeleteTags"));
        deleted->setPlainText(m_ramDeleteTags.join(QLatin1Char('\n')));
        auto* retained = new QPlainTextEdit(&dialog);
        retained->setObjectName(QStringLiteral("RamFilterTags"));
        retained->setPlainText(m_ramFilterTags.join(QLatin1Char('\n')));
        form->addRow(tr("Tag language"), language);
        form->addRow(tr("Delete tags (English, one per line)"), deleted);
        form->addRow(tr("Keep only tags (English, one per line)"), retained);
        auto* hint = new QLabel(
                tr("Delete tags takes precedence when both lists are set."),
                &dialog);
        hint->setWordWrap(true);
        form->addRow(hint);
        auto* buttons = new QDialogButtonBox(
                QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
        form->addRow(buttons);
        connect(buttons, &QDialogButtonBox::rejected, &dialog,
                &QDialog::reject);
        connect(buttons, &QDialogButtonBox::accepted, &dialog, [&]() {
            const auto lines = [](const QString& text) {
                QStringList result;
                for (const auto& line : text.split(QLatin1Char('\n'))) {
                    const QString name = line.trimmed();
                    if (!name.isEmpty() && !result.contains(name))
                        result.append(name);
                }
                return result;
            };
            const QStringList remove = lines(deleted->toPlainText());
            for (const auto& name : remove) {
                if (!annotationRamTranslations().contains(name)) {
                    QMessageBox::warning(
                            &dialog, tr("Invalid tag"),
                            tr("Unknown English RAM tag: %1").arg(name));
                    return;
                }
            }
            m_ramTagMode = language->currentData().toString();
            m_ramDeleteTags = remove;
            m_ramFilterTags = lines(retained->toPlainText());
            QSettings settings;
            settings.setValue(QStringLiteral("qAnyLabeling/ramTagMode"),
                              m_ramTagMode);
            settings.setValue(QStringLiteral("qAnyLabeling/ramDeleteTags"),
                              m_ramDeleteTags);
            settings.setValue(QStringLiteral("qAnyLabeling/ramFilterTags"),
                              m_ramFilterTags);
            ++m_promptRevision;
            ++m_generation;
            dialog.accept();
        });
        dialog.exec();
    });
    m_ocrLayout = new QComboBox(modelPanel);
    m_ocrLayout->setObjectName(QStringLiteral("AnnotationOcrLayout"));
    m_ocrLayout->addItem(tr("Layout: off"), QString());
    m_ocrAngleClassifier = new QCheckBox(tr("Text orientation"), modelPanel);
    m_ocrAngleClassifier->setObjectName(
            QStringLiteral("AnnotationOcrAngleClassifier"));
    m_ocrAngleClassifier->setChecked(true);
    connect(m_ocrAngleClassifier, &QCheckBox::toggled, this,
            [this] { ++m_promptRevision; });
    connect(m_ocrLayout, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this]() {
                ++m_promptRevision;
                ++m_generation;
            });
    m_ocrSkipButton = new QPushButton(tr("Skip Det (Off)"), modelPanel);
    auto* skipDetButton = m_ocrSkipButton;
    skipDetButton->setObjectName(QStringLiteral("AnnotationOcrSkipDetection"));
    skipDetButton->setCheckable(true);
    skipDetButton->setToolTip(
            tr("Skip detection model and use existing annotations as detection "
               "boxes"));
    connect(skipDetButton, &QPushButton::toggled, this,
            [this, skipDetButton](bool checked) {
                skipDetButton->setText(checked ? tr("Skip Det (On)")
                                               : tr("Skip Det (Off)"));
                skipDetButton->setStyleSheet(
                        checked ? QStringLiteral(
                                          "QPushButton { background-color: "
                                          "#90EE90; }")
                                : QString());
            });
    modelRow->addWidget(m_model);
    modelRow->addWidget(browseModels);
    modelRow->addWidget(m_quant);
    modelRow->addWidget(m_backend);
    const auto addRemoteLabel = [&](const char* name, const char* text) {
        auto* label = new QLabel(tr(text), modelControls);
        label->setObjectName(QStringLiteral("AnnotationRemote_") + name);
        label->setProperty("remoteWidget", name);
        modelRow->addWidget(label);
    };
    addRemoteLabel("output_label", QT_TR_NOOP("Output"));
    modelRow->addWidget(m_groundingOutput);
    modelRow->addWidget(m_textModel);
    modelRow->addWidget(m_faceLandmark);
    modelRow->addWidget(m_wevisoneTask);
    modelRow->addWidget(m_florenceTask);
    modelRow->addWidget(m_gdMode);
    modelRow->addWidget(m_upnMode);
    modelRow->addWidget(m_remoteModel);
    modelRow->addWidget(m_remoteTask);
    auto* modelSeparator = new QFrame(modelControls);
    modelSeparator->setFrameShape(QFrame::VLine);
    modelRow->addWidget(modelSeparator);
    modelRow->addWidget(runButton);
    modelRow->addWidget(m_samText);
    struct RemoteControl {
        const char* name;
        const char* text;
        const char* tool;
        bool deferred;
    };
    for (const auto& control :
         {RemoteControl{"button_send", QT_TR_NOOP("Send"), "", false},
          RemoteControl{"button_add_point", QT_TR_NOOP("Point (q)"),
                        "sam_point", false},
          RemoteControl{"button_remove_point", QT_TR_NOOP("Point (e)"),
                        "sam_negative_point", false},
          RemoteControl{"button_add_rect", QT_TR_NOOP("+Rect"),
                        "sam_positive_boxes", false},
          RemoteControl{"add_pos_rect", QT_TR_NOOP("+Rect"),
                        "sam_positive_boxes", true},
          RemoteControl{"add_neg_rect", QT_TR_NOOP("-Rect"),
                        "sam_negative_boxes", true},
          RemoteControl{"button_clear", QT_TR_NOOP("Clear (b)"), "", false},
          RemoteControl{"button_run_rect", QT_TR_NOOP("Run Rect"), "", false},
          RemoteControl{"button_finish_object", QT_TR_NOOP("Finish (f)"), "",
                        false}}) {
        auto* button = new QPushButton(tr(control.text), modelPanel);
        const QString name = QString::fromLatin1(control.name);
        const QString tool = QString::fromLatin1(control.tool);
        button->setObjectName(QStringLiteral("AnnotationRemote_") + name);
        button->setProperty("remoteWidget", name);
        button->hide();
        modelRow->addWidget(button);
        if (name == QLatin1String("button_send")) {
            addRemoteLabel("input_conf", QT_TR_NOOP("Confidence"));
            addRemoteLabel("input_box_thres", QT_TR_NOOP("Box threshold"));
            modelRow->addWidget(m_confidence);
            addRemoteLabel("input_iou", QT_TR_NOOP("IoU"));
            modelRow->addWidget(m_iou);
        }
        connect(button, &QPushButton::clicked, this,
                [this, name, tool, deferred = control.deferred] {
                    if (name == QLatin1String("button_clear"))
                        clearAutoLabelingMarks();
                    else if (name == QLatin1String("button_finish_object"))
                        finishAutoLabelingObject();
                    else if (tool.isEmpty())
                        runDetection();
                    else {
                        const bool deselect =
                                deferred && m_canvas->tool() == tool;
                        m_skipRemotePrediction = deferred && !deselect;
                        m_canvas->setTool(deselect ? QStringLiteral("edit")
                                                   : tool);
                        updateInstruction();
                    }
                });
    }
    auto* autoDecode = new QPushButton(QStringLiteral("AMD"), modelPanel);
    autoDecode->setObjectName(QStringLiteral("AnnotationAutoDecode"));
    autoDecode->setCheckable(true);
    modelRow->addWidget(autoDecode);
    connect(autoDecode, &QPushButton::toggled, m_canvas,
            &AnnotationCanvas::setAutoDecode);
    connect(m_canvas, &AnnotationCanvas::autoDecodeChanged, this,
            [this, autoDecode](bool enabled) {
                autoDecode->setChecked(enabled);
                autoDecode->setStyleSheet(
                        enabled ? QStringLiteral("QPushButton { "
                                                 "background-color: #87CEEB; }")
                                : QString());
                if (!enabled) {
                    ++m_generation;
                    m_pendingPromptGeneration = 0;
                    if (m_worker) m_worker->cancel();
                }
            });
    modelRow->addWidget(m_automaticMasks);
    modelRow->addWidget(skipDetButton);
    modelRow->addWidget(m_groundingKeywords);
    modelRow->addWidget(m_groundingCrop);
    modelRow->addWidget(m_gdTokenButton);
    modelRow->addWidget(m_gkdSupportButton);
    modelRow->addWidget(m_slicedDetection);
    modelRow->addWidget(m_sliceWidth);
    modelRow->addWidget(m_sliceHeight);
    modelRow->addWidget(m_sliceOverlap);
    modelRow->addWidget(m_sliceMergeThreshold);
    modelRow->addWidget(m_relateOptionsButton);
    modelRow->addWidget(m_objectTagger);
    modelRow->addWidget(m_ramOptionsButton);
    modelRow->addWidget(m_ocrLayout);
    modelRow->addWidget(m_ocrAngleClassifier);
    modelRow->addWidget(m_replaceToggle);
    modelRow->addWidget(m_classesFilterButton);
    modelRow->addWidget(m_resetTracker);
    modelRow->addWidget(m_maskFineness);
    modelRow->addWidget(m_maskFinenessLabel);
    modelLayout->addWidget(m_modelControlsScroll);
    m_downloadRow = new QWidget(modelPanel);
    m_downloadRow->setObjectName(QStringLiteral("AnnotationDownloadRow"));
    auto* downloadLayout = new QHBoxLayout(m_downloadRow);
    downloadLayout->setContentsMargins(0, 0, 0, 2);
    m_downloadLabel = new QLabel(m_downloadRow);
    m_downloadLabel->setObjectName(QStringLiteral("AnnotationDownloadLabel"));
    m_downloadProgress = new QProgressBar(m_downloadRow);
    m_downloadProgress->setObjectName(
            QStringLiteral("AnnotationDownloadProgress"));
    m_downloadProgress->setTextVisible(false);
    auto* cancelDownload = new QPushButton(tr("Cancel"), m_downloadRow);
    cancelDownload->setObjectName(QStringLiteral("AnnotationDownloadCancel"));
    downloadLayout->addWidget(m_downloadProgress, 1);
    downloadLayout->addWidget(m_downloadLabel);
    downloadLayout->addWidget(cancelDownload);
    modelLayout->addWidget(m_downloadRow);
    m_downloadRow->hide();
    connect(cancelDownload, &QPushButton::clicked, this, [this] {
        m_runAfterDownload = false;
        m_pendingPromptGeneration = 0;
        m_automaticMasksRequested = false;
        if (m_batchRunning) m_batchCancelRequested = true;
        m_downloader->cancel();
    });

    connect(m_canvas, &AnnotationCanvas::toolChanged, this,
            &AnnotationWindow::updatePromptButtonStyles);
    // The upstream workbench embeds the auto-labeling controls directly
    // between the instruction row and the canvas as a plain child widget:
    // no dock chrome, no floating, no title bar.  The "AIModel" object name
    // set above remains the visible/test handle.
    m_modelPanel->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Maximum);
    // The scroll area lives inside the RoundedPanel card, so anchor the
    // insertion on the panel itself.
    const int canvasIndex = centralLayout->indexOf(m_canvasPanel);
    centralLayout->insertWidget(
            canvasIndex < 0 ? centralLayout->count() : canvasIndex,
            m_modelPanel);
    m_modelPanel->hide();

    // Upstream has no permanent status-bar checkbox: the review state rides
    // the toggle_annotation_checked action, the file-list icons and the
    // window title instead.
    m_status = new QLabel(tr("Open an image or folder"), this);
    m_status->setObjectName(QStringLiteral("AnnotationStatus"));
    statusBar()->addWidget(m_status, 1);

    connect(m_fileFilter, &QLineEdit::textChanged, this,
            [this](const QString& text) {
                for (int i = 0; i < m_files->count(); ++i)
                    m_files->item(i)->setHidden(
                            !m_files->item(i)->text().contains(
                                    text, Qt::CaseInsensitive));
            });
    connect(m_files, &QListWidget::currentItemChanged, this,
            [this](QListWidgetItem* item) {
                if (item && item->data(Qt::UserRole).toString() != m_imagePath)
                    openFile(item->data(Qt::UserRole).toString());
            });
    connect(m_objects, &QListWidget::itemSelectionChanged, this, [this]() {
        QVector<int> rows;
        for (QListWidgetItem* item : m_objects->selectedItems())
            rows.append(m_objects->row(item));
        m_canvas->setSelectedShapes(rows);
    });
    connect(m_objects, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem*) { editSelectedLabel(); });
    m_objects->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_objects, &QListWidget::customContextMenuRequested, this,
            [this](const QPoint& position) {
                QListWidgetItem* item = m_objects->itemAt(position);
                if (!item) return;
                if (!item->isSelected()) {
                    m_objects->clearSelection();
                    item->setSelected(true);
                }
                const int index = m_objects->row(item);
                if (index < 0 || index >= m_canvas->shapes().size()) return;
                const AnnotationShape current = m_canvas->shapes()[index];
                QMenu menu(this);
                QAction* visibility = menu.addAction(
                        current.visible ? tr("Hide") : tr("Show"));
                QAction* lock = menu.addAction(current.locked ? tr("Unlock")
                                                              : tr("Lock"));
                QAction* remove = menu.addAction(tr("Delete"));
                menu.addSeparator();
                QAction* group = menu.addAction(tr("Set group ID"));
                QAction* ungroup = menu.addAction(tr("Ungroup"));
                remove->setEnabled(!current.locked);
                QAction* chosen = menu.exec(m_objects->mapToGlobal(position));
                if (!chosen) return;
                if (chosen == group || chosen == ungroup) {
                    int groupId = 0;
                    if (chosen == group) {
                        bool accepted = false;
                        groupId = QInputDialog::getInt(
                                this, tr("Set group ID"), tr("Group ID"),
                                current.extra.value(QStringLiteral("group_id"))
                                        .toInt(),
                                0, std::numeric_limits<int>::max(), 1,
                                &accepted);
                        if (!accepted) return;
                    }
                    snapshot();
                    QVector<AnnotationShape> shapes = m_canvas->shapes();
                    for (QListWidgetItem* selected :
                         m_objects->selectedItems()) {
                        const int row = m_objects->row(selected);
                        if (row < 0 || row >= shapes.size() ||
                            shapes[row].locked)
                            continue;
                        shapes[row].extra.insert(QStringLiteral("group_id"),
                                                 chosen == group
                                                         ? QJsonValue(groupId)
                                                         : QJsonValue::Null);
                    }
                    m_canvas->setShapes(shapes);
                    updateObjects();
                    setDirty(true);
                    return;
                }
                m_canvas->selectShape(index);
                if (chosen == remove) {
                    m_canvas->deleteSelected();
                    return;
                }
                snapshot();
                QVector<AnnotationShape> shapes = m_canvas->shapes();
                if (chosen == visibility)
                    shapes[index].visible = !shapes[index].visible;
                else if (chosen == lock)
                    shapes[index].locked = !shapes[index].locked;
                m_canvas->setShapes(shapes);
                m_canvas->selectShape(index);
                updateObjects();
                setDirty(true);
            });
    connect(m_canvas, &AnnotationCanvas::shapeSelected, this,
            [this](int index) {
                ++m_promptRevision;
                const QSignalBlocker blocked(m_objects);
                m_objects->clearSelection();
                for (int row : m_canvas->selectedIndices())
                    if (row >= 0 && row < m_objects->count())
                        m_objects->item(row)->setSelected(true);
                m_objects->setCurrentRow(index, QItemSelectionModel::NoUpdate);
                if (m_brushTarget && index >= 0 &&
                    index < m_canvas->shapes().size()) {
                    const QString label = m_canvas->shapes()[index].label;
                    const QSignalBlocker blockedTarget(m_brushTarget);
                    m_brushTarget->setEditText(label);
                    m_canvas->setBrushLabel(label);
                    m_canvas->setBrushClassId(
                            m_canvas->shapes()[index]
                                    .extra.value(QStringLiteral("class_id"))
                                    .toInt(-1));
                }
                updateDescriptionEditor();
            });
    connect(m_canvas, &AnnotationCanvas::promptChanged, this, [this]() {
        ++m_promptRevision;
        ++m_generation;
        m_pendingPromptGeneration = m_generation;
        runPromptPreview();
    });
    connect(m_canvas, &AnnotationCanvas::viewChanged, this,
            &AnnotationWindow::updateNavigator);
    connect(m_compareSlider, &QSlider::valueChanged, this, [this](int value) {
        m_compareValue->setText(tr("%1%").arg(value));
        m_canvas->setCompareSplit(value / 100.0);
    });
    connect(m_navigator, &AnnotationNavigator::navigationRequested, m_canvas,
            &AnnotationCanvas::navigateTo);
    // Source on_navigator_zoom_changed: a wheel zoom on the navigator keeps
    // the image point under the cursor fixed; the slider and the input zoom
    // around the viewport center.
    connect(m_navigator, &AnnotationNavigator::zoomChanged, this,
            [this](int value) {
                if (m_canvas) m_canvas->setZoomFactor(value / 100.0);
            });
    connect(m_navigator, &AnnotationNavigator::zoomChangedAt, this,
            [this](int value, const QPointF& imageRatio) {
                if (!m_canvas) return;
                m_canvas->setZoomFactor(
                        value / 100.0,
                        QPointF(imageRatio.x() * m_image.width(),
                                imageRatio.y() * m_image.height()));
            });
    connect(m_canvas, &AnnotationCanvas::editStarted, this,
            &AnnotationWindow::snapshot);
    connect(m_canvas, &AnnotationCanvas::creationCanceled, this, [this]() {
        if (!m_undo.isEmpty()) m_undo.removeLast();
        m_undoAction->setEnabled(!m_undo.isEmpty());
    });
    connect(m_canvas, &AnnotationCanvas::shapesChanged, this, [this]() {
        ++m_promptRevision;
        clearRelationOverlay();
        // Saved relations outlive shape edits like upstream's repaint path; a
        // transient inference table is still dropped.
        if (m_document.contains(QStringLiteral("relations"))) syncRelations();
        if (m_ignoreNextChange) {
            m_ignoreNextChange = false;
            updateObjects();
            return;
        }
        setDirty(true);
        updateObjects();
    });
    connect(m_canvas, &AnnotationCanvas::shapeFinished, this,
            [this](int index) {
                bool accepted = true;
                QString label;
                QJsonObject chosenFlags;
                QString createdReview;
                AnnotationLabelContext createdContext;
                bool usedLabelPopup = false;
                if (m_autoUseLastLabel &&
                    !m_canvas->currentLabel().trimmed().isEmpty()) {
                    label = m_canvas->currentLabel().trimmed();
                } else if (!m_displayLabelPopup) {
                    // The source keeps the drawn shape unlabeled-optional when
                    // the label popup is disabled.
                    label = m_canvas->currentLabel().trimmed();
                } else {
                    usedLabelPopup = true;
                    // Upstream edit_label on the fresh shape: the popup
                    // starts from whatever the shape already carries.
                    const AnnotationLabelContext initialContext =
                            index >= 0 && index < m_canvas->shapes().size()
                                    ? labelContextFromExtra(m_canvas->shapes()
                                                                    .at(index)
                                                                    .extra)
                                    : AnnotationLabelContext{};
                    label = openLabelDialog(QString(), &accepted, &chosenFlags,
                                            {}, QStringLiteral("pending"),
                                            &createdReview, initialContext,
                                            &createdContext);
                    if (accepted && !createdReview.isEmpty() &&
                        createdReview != QStringLiteral("pending"))
                        m_createdReviewStatus = createdReview;
                }
                if (accepted && !label.isEmpty() && index >= 0 &&
                    index < m_canvas->shapes().size()) {
                    QVector<AnnotationShape> shapes = m_canvas->shapes();
                    label = resetShapeAttributes(label, shapes[index].extra);
                    m_lastLabel = label;
                    shapes[index].label = label;
                    if (!chosenFlags.isEmpty())
                        shapes[index].extra.insert(QStringLiteral("flags"),
                                                   chosenFlags);
                    // Upstream 02c8bd91: a fresh shape carries the review
                    // state chosen in the creation popup (default pending,
                    // which stays implicit in the sidecar).
                    if (!m_createdReviewStatus.isEmpty()) {
                        shapes[index].extra.insert(
                                QStringLiteral("review_status"),
                                m_createdReviewStatus);
                        m_createdReviewStatus.clear();
                    }
                    if (usedLabelPopup)
                        applyLabelContext(shapes[index].extra, createdContext);
                    m_canvas->setShapes(shapes);
                    m_canvas->setCurrentLabel(label);
                    updateObjects();
                } else {
                    m_canvas->discardLastShape();
                    if (!m_undo.isEmpty()) m_undo.removeLast();
                    m_undoAction->setEnabled(!m_undo.isEmpty());
                    m_ignoreNextChange = true;
                }
            });
    connect(m_labels, &QListWidget::currentTextChanged, m_canvas,
            &AnnotationCanvas::setCurrentLabel);
    connect(m_flags, &QListWidget::itemChanged, this,
            [this](QListWidgetItem* item) {
                if (m_updating) return;
                QJsonObject flags =
                        m_document.value(QStringLiteral("flags")).toObject();
                flags.insert(item->text(), item->checkState() == Qt::Checked);
                m_document.insert(QStringLiteral("flags"), flags);
                setDirty(true);
            });
    connect(m_model, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            &AnnotationWindow::refreshQuantizations);
    for (QComboBox* selector :
         {m_model, m_quant, m_backend, m_textModel, m_faceLandmark}) {
        connect(selector, QOverload<int>::of(&QComboBox::currentIndexChanged),
                this, [this]() {
                    m_canvas->setAutoDecode(false);
                    ++m_generation;
                });
    }
    connect(m_iou, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [this](double) { ++m_generation; });
    connect(m_confidence, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this]() { ++m_generation; });
    connect(m_slicedDetection, &QCheckBox::toggled, this, [this](bool enabled) {
        for (QWidget* widget : {static_cast<QWidget*>(m_sliceWidth),
                                static_cast<QWidget*>(m_sliceHeight),
                                static_cast<QWidget*>(m_sliceOverlap),
                                static_cast<QWidget*>(m_sliceMergeThreshold)})
            widget->setEnabled(enabled);
        ++m_generation;
    });
    connect(m_sliceWidth, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [this]() { ++m_generation; });
    connect(m_sliceHeight, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [this]() { ++m_generation; });
    connect(m_sliceOverlap,
            QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [this]() { ++m_generation; });
    connect(m_sliceMergeThreshold,
            QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [this]() { ++m_generation; });
    connect(m_samText, &QLineEdit::textChanged, this, [this]() {
        ++m_promptRevision;
        ++m_generation;
    });
    connect(m_samText, &QLineEdit::returnPressed, this,
            &AnnotationWindow::runDetection);
    connect(m_gkdSupportButton, &QPushButton::clicked, this, [this]() {
        if (!m_gkdSupportImage.isNull()) {
            m_gkdSupportImage = QImage();
            m_gkdSupportPoints.clear();
            m_gkdSupportButton->setText(tr("Use selected points"));
            m_status->setText(tr("GKD visual support cleared"));
        } else {
            QVector<int> selected =
                    m_canvas->selectedIndices().values().toVector();
            std::sort(selected.begin(), selected.end());
            QVector<QPointF> points;
            for (int index : selected) {
                if (index < 0 || index >= m_canvas->shapes().size()) continue;
                const AnnotationShape& shape = m_canvas->shapes().at(index);
                if (shape.visible && shape.type == QStringLiteral("point") &&
                    shape.points.size() == 1 &&
                    std::isfinite(shape.points.first().x()) &&
                    std::isfinite(shape.points.first().y()))
                    points.append(shape.points.first());
            }
            if (points.isEmpty()) {
                m_status->setText(
                        tr("Select visible point annotations for GKD visual "
                           "support"));
                return;
            }
            m_gkdSupportImage = m_image;
            m_gkdSupportPoints = points;
            m_gkdSupportButton->setText(tr("Clear visual support"));
            m_status->setText(
                    tr("GKD visual support: %1 points").arg(points.size()));
        }
        ++m_promptRevision;
        ++m_generation;
    });
    connect(runButton, &QPushButton::clicked, this,
            &AnnotationWindow::runDetection);
    connect(m_remoteModel, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this]() {
                ++m_generation;
                ++m_promptRevision;
                m_remoteModelId = m_remoteModel->currentData().toString();
                m_remoteTaskId.clear();
                m_skipRemotePrediction = false;
                clearAutoLabelingMarks();
                m_canvas->setTool(QStringLiteral("edit"));
                updateInstruction();
                updateRemoteControls();
            });
    connect(m_remoteTask, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this]() {
                ++m_generation;
                ++m_promptRevision;
                m_remoteTaskId = m_remoteTask->currentData().toString();
                updateRemoteControls();
            });
}

void AnnotationWindow::updateNavigator() {
    if (!m_navigator || !m_canvas) return;
    m_navigator->setImage(m_image);
    m_navigator->setShapes(m_canvas->shapes());
    m_navigator->setViewport(m_canvas->viewportImageRect());
    m_navigator->setZoomValue(qRound(m_canvas->zoomFactor() * 100.0));
}

void AnnotationWindow::toggleCompareView() {
    if (!m_compareDirectory.isEmpty()) {
        closeCompareView();
        return;
    }
    if (m_imagePath.isEmpty()) {
        m_status->setText(tr("Open an image before enabling compare view"));
        return;
    }
    const QString directory = QFileDialog::getExistingDirectory(
            this, tr("Open compare folder"), m_directory,
            QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (directory.isEmpty()) return;
    openCompareDirectory(directory);
}

bool AnnotationWindow::openCompareDirectory(const QString& directory) {
    QHash<QString, QString> files;
    QDirIterator iterator(directory, kImageFilters, QDir::Files,
                          QDirIterator::Subdirectories);
    while (iterator.hasNext()) {
        const QFileInfo info(iterator.next());
        const QString key = info.completeBaseName().toLower();
        if (!files.contains(key)) files.insert(key, info.absoluteFilePath());
    }
    if (files.isEmpty()) {
        m_status->setText(tr("No matching images in compare folder"));
        return false;
    }
    m_compareDirectory = directory;
    m_compareFiles = files;
    m_compareAction->setChecked(true);
    m_compareBar->setVisible(true);
    loadCompareImage();
    return true;
}

void AnnotationWindow::closeCompareView() { closeCompareView(true); }

void AnnotationWindow::closeCompareView(bool confirm) {
    if (confirm && !m_compareDirectory.isEmpty() &&
        QMessageBox::question(this, tr("Close Compare View"),
                              tr("Close the compare view?"),
                              QMessageBox::Yes | QMessageBox::No,
                              QMessageBox::No) != QMessageBox::Yes) {
        return;
    }
    m_compareDirectory.clear();
    m_compareFiles.clear();
    m_canvas->clearCompareImage();
    m_compareBar->setVisible(false);
    if (m_compareAction) m_compareAction->setChecked(false);
}

void AnnotationWindow::loadCompareImage() {
    if (m_compareDirectory.isEmpty() || m_imagePath.isEmpty()) return;
    const QString key = QFileInfo(m_imagePath).completeBaseName().toLower();
    const QString path = m_compareFiles.value(key);
    if (path.isEmpty()) {
        m_canvas->clearCompareImage();
        m_status->setText(tr("No compare image for %1")
                                  .arg(QFileInfo(m_imagePath).fileName()));
        return;
    }
    QImageReader reader(path);
    reader.setAutoTransform(true);
    const QImage image = reader.read();
    if (image.isNull() || image.size() != m_image.size()) {
        m_canvas->clearCompareImage();
        m_status->setText(tr("Compare image size mismatch for %1")
                                  .arg(QFileInfo(m_imagePath).fileName()));
        return;
    }
    m_canvas->setCompareImage(image);
    m_status->setText(
            tr("Comparing %1").arg(QFileInfo(m_imagePath).fileName()));
}

void AnnotationWindow::configureDigitShortcuts() {
    // Upstream label_dialog.py DigitShortcutDialog contract.
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Digit Shortcut Manager"));
    dialog.setMinimumSize(520, 560);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(20, 20, 20, 20);
    layout->setSpacing(16);
    auto* header = new QLabel(
            tr("Configure digit keys (0-9) for quick shape creation:"),
            &dialog);
    header->setStyleSheet(
            QStringLiteral("font-weight: bold; font-size: 14px;"));
    layout->addWidget(header);
    auto* table = new QTableWidget(10, 3, &dialog);
    table->setHorizontalHeaderLabels(
            {tr("Digit"), tr("Drawing Mode"), tr("Label")});
    table->setSelectionMode(QAbstractItemView::NoSelection);
    table->setFocusPolicy(Qt::NoFocus);
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->verticalHeader()->setVisible(false);
    table->verticalHeader()->setDefaultSectionSize(44);
    table->horizontalHeader()->setSectionResizeMode(
            0, QHeaderView::ResizeToContents);
    table->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
    table->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    const QStringList modes = {
            QStringLiteral("polygon"),  QStringLiteral("rectangle"),
            QStringLiteral("rotation"), QStringLiteral("quadrilateral"),
            QStringLiteral("circle"),   QStringLiteral("line"),
            QStringLiteral("point"),    QStringLiteral("linestrip"),
            QStringLiteral("cuboid")};
    const QStringList modeLabels = {
            tr("Polygon"),       tr("Rectangle"),  tr("Rotation"),
            tr("Quadrilateral"), tr("Circle"),     tr("Line"),
            tr("Point"),         tr("Line strip"), tr("Cuboid")};
    const auto cellContainer = [&dialog](QWidget* inner) {
        auto* container = new QWidget(&dialog);
        auto* box = new QHBoxLayout(container);
        box->setContentsMargins(6, 0, 6, 0);
        box->setAlignment(Qt::AlignVCenter);
        box->addWidget(inner);
        return container;
    };
    for (int digit = 0; digit < 10; ++digit) {
        auto* digitItem = new QTableWidgetItem(QString::number(digit));
        digitItem->setTextAlignment(Qt::AlignCenter);
        table->setItem(digit, 0, digitItem);
        auto* combo = new QComboBox(table);
        combo->setFixedHeight(30);
        combo->addItem(tr("None"));
        for (int i = 0; i < modes.size(); ++i)
            combo->addItem(modeLabels.at(i), modes.at(i));
        const auto configured = m_digitShortcuts.constFind(digit);
        if (configured != m_digitShortcuts.constEnd()) {
            const int modeIndex = combo->findData(configured.value().first);
            if (modeIndex >= 0) combo->setCurrentIndex(modeIndex);
        }
        table->setCellWidget(digit, 1, cellContainer(combo));
        auto* label = new QLineEdit(table);
        label->setFixedHeight(30);
        if (configured != m_digitShortcuts.constEnd())
            label->setText(configured.value().second);
        const bool hasMode = combo->currentIndex() != 0;
        label->setEnabled(hasMode);
        label->setPlaceholderText(hasMode ? tr("Required") : QString());
        table->setCellWidget(digit, 2, cellContainer(label));
        connect(combo, QOverload<int>::of(&QComboBox::currentIndexChanged),
                label, [label](int index) {
                    const bool enabled = index != 0;
                    label->setEnabled(enabled);
                    if (!enabled) {
                        label->clear();
                        label->setPlaceholderText(QString());
                    } else {
                        label->setPlaceholderText(QObject::tr("Required"));
                    }
                    label->setStyleSheet(QString());
                });
    }
    layout->addWidget(table);
    auto* buttonRow = new QHBoxLayout;
    buttonRow->setSpacing(8);
    auto* reset = new QPushButton(tr("Reset"), &dialog);
    auto* cancel = new QPushButton(tr("Cancel"), &dialog);
    auto* ok = new QPushButton(tr("OK"), &dialog);
    ok->setStyleSheet(
            QStringLiteral("background-color: %1; color: white;")
                    .arg(palette().color(QPalette::Highlight).name()));
    buttonRow->addWidget(reset);
    buttonRow->addStretch();
    buttonRow->addWidget(cancel);
    buttonRow->addWidget(ok);
    layout->addLayout(buttonRow);
    connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
    connect(reset, &QPushButton::clicked, &dialog, [&dialog, table]() {
        if (QMessageBox::warning(
                    &dialog, QObject::tr("Confirm Reset"),
                    QObject::tr("Are you sure you want to reset all shortcuts? "
                                "This cannot be undone."),
                    QMessageBox::Yes | QMessageBox::No,
                    QMessageBox::No) != QMessageBox::Yes)
            return;
        for (int digit = 0; digit < 10; ++digit) {
            auto* combo = table->cellWidget(digit, 1)->findChild<QComboBox*>();
            auto* label = table->cellWidget(digit, 2)->findChild<QLineEdit*>();
            if (combo) combo->setCurrentIndex(0);
            if (label) {
                label->clear();
                label->setEnabled(false);
            }
        }
    });
    connect(ok, &QPushButton::clicked, &dialog, [&dialog, table]() {
        bool hasError = false;
        for (int digit = 0; digit < 10; ++digit) {
            auto* combo = table->cellWidget(digit, 1)->findChild<QComboBox*>();
            auto* label = table->cellWidget(digit, 2)->findChild<QLineEdit*>();
            if (!combo || !label) continue;
            label->setStyleSheet(QString());
            if (combo->currentIndex() != 0 &&
                label->text().trimmed().isEmpty()) {
                hasError = true;
                label->setStyleSheet(
                        QStringLiteral("border: 2px solid #FF453A;"));
            }
        }
        if (hasError) {
            QMessageBox::warning(
                    &dialog, QObject::tr("Validation Error"),
                    QObject::tr("Please provide a label for each enabled "
                                "drawing mode."));
            return;
        }
        dialog.accept();
    });
    if (dialog.exec() != QDialog::Accepted) return;

    QHash<int, QPair<QString, QString>> updated;
    for (int digit = 0; digit < 10; ++digit) {
        auto* combo = table->cellWidget(digit, 1)->findChild<QComboBox*>();
        auto* label = table->cellWidget(digit, 2)->findChild<QLineEdit*>();
        if (!combo || !label || combo->currentIndex() == 0) continue;
        const QString text = label->text().trimmed();
        updated.insert(digit, qMakePair(combo->currentData().toString(), text));
    }
    m_digitShortcuts = updated;
    QJsonObject serialized;
    for (auto it = m_digitShortcuts.constBegin();
         it != m_digitShortcuts.constEnd(); ++it)
        serialized.insert(
                QString::number(it.key()),
                QJsonObject{{QStringLiteral("mode"), it.value().first},
                            {QStringLiteral("label"), it.value().second}});
    QSettings settings;
    settings.beginGroup(QStringLiteral("qAnyLabeling"));
    settings.setValue(QStringLiteral("digitShortcuts"),
                      QJsonDocument(serialized).toJson(QJsonDocument::Compact));
    settings.endGroup();
}

void AnnotationWindow::activateDigitShortcut(int digit) {
    const auto configured = m_digitShortcuts.constFind(digit);
    if (configured == m_digitShortcuts.constEnd()) return;
    m_canvas->setCurrentLabel(configured.value().second);
    for (QAction* action : m_tools->actions()) {
        if (action->data().toString() == configured.value().first) {
            action->trigger();
            break;
        }
    }
    m_status->setText(
            tr("Digit %1: %2 (%3)")
                    .arg(digit)
                    .arg(configured.value().second, configured.value().first));
}

void AnnotationWindow::openVideoTracking() {
    if (!m_videoDialog) {
        auto* dialog = new QDialog(this);
        dialog->setAttribute(Qt::WA_DeleteOnClose);
        dialog->setWindowTitle(tr("SAM3 video tracking"));
        dialog->resize(1100, 780);
        auto* layout = new QVBoxLayout(dialog);
        layout->setContentsMargins(0, 0, 0, 0);
        auto* tab = new VideoTab(dialog);
        tab->setAppInterface(m_app);
        tab->setStandaloneDeviceControlsVisible(true);
        layout->addWidget(tab);
        m_videoDialog = dialog;
    }
    m_videoDialog->show();
    m_videoDialog->raise();
    m_videoDialog->activateWindow();
}

void AnnotationWindow::openPointCloudAnnotation() {
    if (!m_pointCloudWindow) {
        m_pointCloudWindow = new PointCloudWindow(this);
        m_pointCloudWindow->setAttribute(Qt::WA_DeleteOnClose);
    }
    // Upstream open_pointcloud: restore a minimized window instead of showing
    // it again, then raise and activate. m_pointCloudWindow is a QPointer, so
    // a destroyed workspace (WA_DeleteOnClose) auto-clears and reopens fresh.
    if (m_pointCloudWindow->isMinimized())
        m_pointCloudWindow->showNormal();
    else
        m_pointCloudWindow->show();
    m_pointCloudWindow->raise();
    m_pointCloudWindow->activateWindow();
}

void AnnotationWindow::saveCroppedImage() {
    if (m_image.isNull() || m_canvas->shapes().isEmpty()) return;
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Save Cropped Image"));
    auto* form = new QFormLayout(&dialog);
    auto* directory = new QLineEdit(QDir(QFileInfo(m_imagePath).absolutePath())
                                            .filePath(QStringLiteral("crops")),
                                    &dialog);
    auto* browse = new QPushButton(tr("Browse..."), &dialog);
    auto* directoryRow = new QWidget(&dialog);
    auto* directoryLayout = new QHBoxLayout(directoryRow);
    directoryLayout->setContentsMargins(0, 0, 0, 0);
    directoryLayout->addWidget(directory);
    directoryLayout->addWidget(browse);
    form->addRow(tr("Output directory"), directoryRow);
    auto* minimumWidth = new QSpinBox(&dialog);
    minimumWidth->setRange(1, 100000);
    minimumWidth->setValue(1);
    auto* minimumHeight = new QSpinBox(&dialog);
    minimumHeight->setRange(1, 100000);
    minimumHeight->setValue(1);
    form->addRow(tr("Minimum width"), minimumWidth);
    form->addRow(tr("Minimum height"), minimumHeight);
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    form->addRow(buttons);
    connect(browse, &QPushButton::clicked, &dialog, [&]() {
        const QString selected = QFileDialog::getExistingDirectory(
                &dialog, tr("Select output directory"), directory->text());
        if (!selected.isEmpty()) directory->setText(selected);
    });
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return;
    QDir output(directory->text());
    if (!output.mkpath(QStringLiteral("."))) {
        QMessageBox::warning(
                this, tr("Save Cropped Image"),
                tr("Unable to create %1").arg(output.absolutePath()));
        return;
    }
    const QRect imageRect = m_image.rect();
    const QString stem = QFileInfo(m_imagePath).completeBaseName();
    int saved = 0;
    const auto isClosedShape = [](const QString& type) {
        return type == QStringLiteral("polygon") ||
               type == QStringLiteral("rectangle") ||
               type == QStringLiteral("rotation") ||
               type == QStringLiteral("quadrilateral") ||
               type == QStringLiteral("circle") ||
               type == QStringLiteral("cuboid");
    };
    for (const AnnotationShape& shape : m_canvas->shapes()) {
        if (!shape.visible || shape.points.size() < 2 ||
            !isClosedShape(shape.type))
            continue;
        const QRect bounds = QPolygonF(shape.points)
                                     .boundingRect()
                                     .toAlignedRect()
                                     .intersected(imageRect);
        if (bounds.width() < minimumWidth->value() ||
            bounds.height() < minimumHeight->value())
            continue;
        QString label = shape.label.trimmed();
        if (label.isEmpty()) label = QStringLiteral("unlabeled");
        for (const QChar forbidden : {QChar('/'), QChar('\\'), QChar(':')})
            label.replace(forbidden, QChar('_'));
        const QDir labelDirectory(output.filePath(label));
        if (!labelDirectory.mkpath(QStringLiteral("."))) continue;
        const QString filename = QStringLiteral("%1_%2-%3.jpg")
                                         .arg(stem)
                                         .arg(++saved, 4, 10, QChar('0'))
                                         .arg(shape.type);
        if (!m_image.copy(bounds)
                     .convertToFormat(QImage::Format_RGB888)
                     .save(labelDirectory.filePath(filename), "JPG"))
            --saved;
    }
    m_status->setText(tr("Saved %1 cropped image(s)").arg(saved));
}

void AnnotationWindow::saveVisualizationImage() {
    if (m_image.isNull()) return;
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Save Visualization Image"));
    auto* form = new QFormLayout(&dialog);
    auto* output = new QLineEdit(
            QDir(QFileInfo(m_imagePath).absolutePath())
                    .filePath(QFileInfo(m_imagePath).completeBaseName() +
                              QStringLiteral("_visualization.png")),
            &dialog);
    auto* browse = new QPushButton(tr("Browse..."), &dialog);
    auto* outputRow = new QWidget(&dialog);
    auto* outputLayout = new QHBoxLayout(outputRow);
    outputLayout->setContentsMargins(0, 0, 0, 0);
    outputLayout->addWidget(output);
    outputLayout->addWidget(browse);
    form->addRow(tr("Output image"), outputRow);
    auto* saveLabels = new QCheckBox(tr("Labels"), &dialog);
    auto* saveScores = new QCheckBox(tr("Scores"), &dialog);
    auto* saveGroups = new QCheckBox(tr("Group IDs"), &dialog);
    auto* saveTexts = new QCheckBox(tr("Texts"), &dialog);
    auto* saveMasks = new QCheckBox(tr("Semi-transparent masks"), &dialog);
    saveLabels->setChecked(m_canvas->showLabels());
    saveScores->setChecked(m_canvas->showScores());
    saveGroups->setChecked(m_canvas->showGroups());
    saveTexts->setChecked(m_canvas->showTexts());
    saveMasks->setChecked(m_canvas->showMasks());
    auto* options = new QHBoxLayout;
    options->addWidget(saveLabels);
    options->addWidget(saveScores);
    options->addWidget(saveGroups);
    options->addWidget(saveTexts);
    options->addWidget(saveMasks);
    auto* optionsWidget = new QWidget(&dialog);
    optionsWidget->setLayout(options);
    form->addRow(tr("Overlay options"), optionsWidget);
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    form->addRow(buttons);
    connect(browse, &QPushButton::clicked, &dialog, [&]() {
        const QString selected = QFileDialog::getSaveFileName(
                &dialog, tr("Save visualization image"), output->text(),
                tr("PNG image (*.png);;JPEG image (*.jpg *.jpeg)"));
        if (!selected.isEmpty()) output->setText(selected);
    });
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return;
    const bool oldLabels = m_canvas->showLabels();
    const bool oldScores = m_canvas->showScores();
    const bool oldGroups = m_canvas->showGroups();
    const bool oldTexts = m_canvas->showTexts();
    const bool oldMasks = m_canvas->showMasks();
    m_canvas->setShowLabels(saveLabels->isChecked());
    m_canvas->setShowScores(saveScores->isChecked());
    m_canvas->setShowGroups(saveGroups->isChecked());
    m_canvas->setShowTexts(saveTexts->isChecked());
    m_canvas->setShowMasks(saveMasks->isChecked());
    const QImage rendered =
            m_canvas->renderVisualizationImage(m_canvas->shapes());
    m_canvas->setShowLabels(oldLabels);
    m_canvas->setShowScores(oldScores);
    m_canvas->setShowGroups(oldGroups);
    m_canvas->setShowTexts(oldTexts);
    m_canvas->setShowMasks(oldMasks);
    if (rendered.isNull() || !rendered.save(output->text())) {
        QMessageBox::warning(this, tr("Save Visualization Image"),
                             tr("Unable to write %1").arg(output->text()));
        return;
    }
    m_status->setText(tr("Saved visualization image: %1")
                              .arg(QFileInfo(output->text()).fileName()));
}

void AnnotationWindow::saveVisualizationVideo() {
    if (m_imagePath.isEmpty() || m_inferenceRunning || m_batchRunning ||
        !confirmSave())
        return;
    QStringList files;
    for (int i = 0; i < m_files->count(); ++i)
        files.append(m_files->item(i)->data(Qt::UserRole).toString());
    if (files.isEmpty()) files.append(m_imagePath);
    const QFileInfo firstFrame(files.first());
    const QString exportBase = m_files->count()
                                       ? firstFrame.absoluteDir().dirName()
                                       : firstFrame.completeBaseName();
    const QString defaultPath =
            QDir::cleanPath(firstFrame.absoluteDir().filePath(
                                    QStringLiteral("../visualizations/")) +
                            exportBase + QStringLiteral("_visualization.mp4"));
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("AnnotationVisualizationVideo"));
    dialog.setWindowTitle(tr("Visualization Video Options"));
    dialog.setMinimumWidth(520);
    const bool dark = palette().color(QPalette::Window).lightness() < 128;
    dialog.setStyleSheet(chatStyle("workspace_export_option", dark));
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(24, 24, 24, 24);
    layout->setSpacing(16);
    auto* pathTitle = new QLabel(tr("Save Path"), &dialog);
    pathTitle->setObjectName(QStringLiteral("VisualizationVideoPathTitle"));
    layout->addWidget(pathTitle);
    auto* output = new QLineEdit(defaultPath, &dialog);
    output->setObjectName(QStringLiteral("VisualizationVideoPath"));
    output->setPlaceholderText(tr("Select Save File"));
    auto* browse = new QPushButton(tr("Browse"), &dialog);
    browse->setStyleSheet(chatStyle("workspace_cancel_btn", dark));
    auto* pathLayout = new QHBoxLayout;
    pathLayout->setSpacing(8);
    pathLayout->addWidget(output);
    pathLayout->addWidget(browse);
    layout->addLayout(pathLayout);
    auto* videoGrid = new QGridLayout;
    videoGrid->setHorizontalSpacing(12);
    videoGrid->setVerticalSpacing(12);
    videoGrid->setColumnStretch(0, 1);
    auto* fpsLabel = new QLabel(tr("FPS:"), &dialog);
    fpsLabel->setObjectName(QStringLiteral("VisualizationVideoFpsTitle"));
    auto* fps = new QSpinBox(&dialog);
    fps->setObjectName(QStringLiteral("VisualizationVideoFps"));
    fps->setRange(1, 120);
    fps->setValue(25);
    fps->setStyleSheet(chatStyle("workspace_spinbox", dark));
    videoGrid->addWidget(fpsLabel, 0, 0);
    videoGrid->addWidget(fps, 0, 1);
    layout->addLayout(videoGrid);
    auto* shapeTypesTitle = new QLabel(tr("Shape Types"), &dialog);
    shapeTypesTitle->setObjectName(
            QStringLiteral("VisualizationVideoShapeTypesTitle"));
    layout->addWidget(shapeTypesTitle);
    auto* typeLayout = new QGridLayout;
    typeLayout->setObjectName(QStringLiteral("VisualizationVideoShapeGrid"));
    typeLayout->setHorizontalSpacing(12);
    typeLayout->setVerticalSpacing(8);
    QVector<QCheckBox*> types;
    for (const QString& type :
         {QStringLiteral("polygon"), QStringLiteral("rectangle"),
          QStringLiteral("rotation"), QStringLiteral("quadrilateral"),
          QStringLiteral("point"), QStringLiteral("line"),
          QStringLiteral("circle"), QStringLiteral("linestrip"),
          QStringLiteral("cuboid")}) {
        auto* box = new QCheckBox(type, &dialog);
        box->setObjectName(QStringLiteral("VisualizationType_") + type);
        typeLayout->addWidget(box, types.size() / 3, types.size() % 3);
        types.append(box);
    }
    layout->addLayout(typeLayout);
    auto* optionsTitle = new QLabel(tr("Visualization Options"), &dialog);
    optionsTitle->setObjectName(
            QStringLiteral("VisualizationVideoOptionsTitle"));
    layout->addWidget(optionsTitle);
    auto* optionsLayout = new QGridLayout;
    optionsLayout->setObjectName(
            QStringLiteral("VisualizationVideoOptionGrid"));
    optionsLayout->setHorizontalSpacing(12);
    optionsLayout->setVerticalSpacing(8);
    auto options = m_canvas->visualizationOptions();
    const QStringList optionNames{tr("Save Labels"), tr("Save Scores"),
                                  tr("Save Group IDs"), tr("Save Texts"),
                                  tr("Save Semi-transparent Masks")};
    const bool defaults[]{options.showLabels, options.showScores,
                          options.showGroups, options.showTexts,
                          options.showMasks};
    QVector<QCheckBox*> toggles;
    for (int i = 0; i < optionNames.size(); ++i) {
        auto* box = new QCheckBox(optionNames[i], &dialog);
        box->setChecked(defaults[i]);
        box->setObjectName(QStringLiteral("VisualizationOption_%1").arg(i));
        optionsLayout->addWidget(box, i / 2, i % 2);
        toggles.append(box);
    }
    auto* skipEmpty = new QCheckBox(tr("Skip Empty Files"), &dialog);
    skipEmpty->setObjectName(QStringLiteral("VisualizationSkipEmpty"));
    optionsLayout->addWidget(skipEmpty, toggles.size() / 2, toggles.size() % 2);
    layout->addLayout(optionsLayout);
    auto* buttons = new QHBoxLayout;
    buttons->setContentsMargins(0, 8, 0, 0);
    buttons->setSpacing(8);
    auto* cancel = new QPushButton(tr("Cancel"), &dialog);
    cancel->setObjectName(QStringLiteral("VisualizationVideoCancel"));
    cancel->setStyleSheet(chatStyle("workspace_cancel_btn", dark));
    auto* ok = new QPushButton(tr("OK"), &dialog);
    ok->setObjectName(QStringLiteral("VisualizationVideoOk"));
    ok->setStyleSheet(chatStyle("workspace_ok_btn", dark));
    buttons->addStretch();
    buttons->addWidget(cancel);
    buttons->addWidget(ok);
    layout->addLayout(buttons);
    connect(browse, &QPushButton::clicked, &dialog, [&]() {
        QString path = QFileDialog::getSaveFileName(
                &dialog, tr("Save Visualization Video"), output->text(),
                tr("MP4 Video (*.mp4);;All Files (*)"), nullptr,
                QFileDialog::DontUseNativeDialog);
        if (!path.isEmpty() &&
            !path.endsWith(QStringLiteral(".mp4"), Qt::CaseInsensitive))
            path += QStringLiteral(".mp4");
        if (!path.isEmpty()) output->setText(path);
    });
    connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
    connect(ok, &QPushButton::clicked, &dialog, [&]() {
        if (std::none_of(types.cbegin(), types.cend(),
                         [](QCheckBox* box) { return box->isChecked(); })) {
            QMessageBox message(&dialog);
            message.setIcon(QMessageBox::Warning);
            message.setWindowTitle(tr("Shape Types Required"));
            message.setText(
                    tr("No shape types selected. Please select at least "
                       "one shape type before exporting."));
            message.setStyleSheet(chatStyle("workspace_msg_box", dark));
            message.exec();
            return;
        }
        dialog.accept();
    });
    if (dialog.exec() != QDialog::Accepted) return;
    // Export pumps events; keep the accepted dialog's local controls alive
    // even if the workspace is closed by an external command during export.
    dialog.setParent(nullptr);
    QString path = output->text().trimmed();
    if (path.isEmpty()) return;
    if (!path.endsWith(QStringLiteral(".mp4"), Qt::CaseInsensitive))
        path += QStringLiteral(".mp4");
    if (QFileInfo::exists(path) &&
        QMessageBox::question(this, tr("Save Visualization Video"),
                              tr("Overwrite %1?").arg(path)) !=
                QMessageBox::Yes)
        return;
    if (!QDir().mkpath(QFileInfo(path).absolutePath())) {
        QMessageBox::warning(this, tr("Save Visualization Video"),
                             tr("Unable to create output folder"));
        return;
    }
    QSet<QString> selectedTypes;
    for (auto* box : types)
        if (box->isChecked()) selectedTypes.insert(box->text());
    options.showLabels = toggles[0]->isChecked();
    options.showScores = toggles[1]->isChecked();
    options.showGroups = toggles[2]->isChecked();
    options.showTexts = toggles[3]->isChecked();
    options.showMasks = toggles[4]->isChecked();
    // The source renders on a fresh canvas: workspace shape visibility does
    // not hide the explicitly selected export types.
    options.showShapes = true;
    const QString outputDirectory = m_outputDir;
    const bool autoTransform = m_exifScanEnabled;
    const auto filter = [&](const QJsonObject& document) {
        QVector<AnnotationShape> shapes;
        for (const auto& value :
             document.value(QStringLiteral("shapes")).toArray()) {
            auto shape = AnnotationShape::fromJson(value.toObject());
            if (!selectedTypes.contains(shape.type)) continue;
            const int minimum = shape.type == QStringLiteral("polygon") ? 3
                                : shape.type == QStringLiteral("quadrilateral")
                                        ? 4
                                : shape.type == QStringLiteral("point")  ? 1
                                : shape.type == QStringLiteral("cuboid") ? 8
                                                                         : 2;
            if (shape.points.size() < minimum) continue;
            shape.visible = true;
            if (!options.showGroups)
                shape.extra.remove(QStringLiteral("group_id"));
            shapes.append(shape);
        }
        return shapes;
    };
    // Keep only file names between passes; decoded images and masks remain
    // bounded by one frame. The export never switches the active document.
    QPointer<AnnotationWindow> owner(this);
    const quint64 generation = m_generation;
    QProgressDialog progress(tr("Preparing..."), tr("Cancel"), 0, files.size());
    progress.setWindowModality(Qt::ApplicationModal);
    progress.setMinimumDuration(0);
    const auto advance = [&](int done, int total) {
        progress.setMaximum(total);
        progress.setValue(done);
        QApplication::processEvents();
        return owner && owner->m_generation == generation &&
               !progress.wasCanceled();
    };
    QString error;
    QStringList selectedFiles;
    QSize size;
    for (int i = 0; i < files.size(); ++i) {
        if (!advance(i, files.size())) return;
        const auto document = loadAnnotationDocument(files[i], outputDirectory,
                                                     autoTransform);
        if (!document.error.isEmpty()) {
            error = document.error;
            break;
        }
        if (i == 0) size = document.image.size();
        if (document.image.size() != size) {
            error = tr("All video frames must have the same dimensions");
            break;
        }
        if (!skipEmpty->isChecked() || !filter(document.json).isEmpty())
            selectedFiles.append(files[i]);
    }
    if (error.isEmpty() && selectedFiles.isEmpty())
        error = tr("No files to export.");
    bool saved = false;
    if (error.isEmpty()) {
        progress.reset();
        progress.setLabelText(tr("Exporting..."));
        saved = exportVisualizationVideo(
                path, fps->value(), selectedFiles.size(),
                [&](int index, QString* renderError) {
                    if (!owner) return QImage();
                    const auto document = loadAnnotationDocument(
                            selectedFiles[index], outputDirectory,
                            autoTransform);
                    if (!document.error.isEmpty()) {
                        *renderError = document.error;
                        return QImage();
                    }
                    return owner->m_canvas->renderVisualizationImage(
                            document.image, filter(document.json), options);
                },
                advance, &error);
    }
    const bool cancelled = progress.wasCanceled();
    progress.close();
    if (!owner || owner->m_generation != generation || cancelled) return;
    if (saved)
        m_status->setText(tr("Saved visualization video: %1")
                                  .arg(QFileInfo(path).fileName()));
    else
        QMessageBox::warning(this, tr("Save Visualization Video"), error);
}

void AnnotationWindow::openShapeConverter() {
    const QStringList types = {
            QStringLiteral("polygon"),  QStringLiteral("rectangle"),
            QStringLiteral("rotation"), QStringLiteral("line"),
            QStringLiteral("circle"),   QStringLiteral("quadrilateral")};
    const QHash<QString, QStringList> targets = {
            {QStringLiteral("polygon"),
             {QStringLiteral("rectangle"), QStringLiteral("rotation")}},
            {QStringLiteral("rectangle"),
             {QStringLiteral("rotation"), QStringLiteral("polygon"),
              QStringLiteral("circle"), QStringLiteral("quadrilateral")}},
            {QStringLiteral("rotation"),
             {QStringLiteral("rectangle"), QStringLiteral("quadrilateral"),
              QStringLiteral("polygon"), QStringLiteral("circle")}},
            {QStringLiteral("line"), {QStringLiteral("linestrip")}},
            {QStringLiteral("circle"),
             {QStringLiteral("rectangle"), QStringLiteral("rotation"),
              QStringLiteral("quadrilateral"), QStringLiteral("polygon")}},
            {QStringLiteral("quadrilateral"), {QStringLiteral("polygon")}}};
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Shape Converter"));
    auto* form = new QFormLayout(&dialog);
    auto* source = new QComboBox(&dialog);
    source->addItems(types);
    auto* target = new QComboBox(&dialog);
    auto refreshTargets = [&]() {
        target->clear();
        target->addItems(targets.value(source->currentText()));
    };
    refreshTargets();
    connect(source, &QComboBox::currentTextChanged, &dialog, refreshTargets);
    form->addRow(tr("Source type"), source);
    form->addRow(tr("Target type"), target);
    auto* selectedOnly = new QCheckBox(tr("Selected shapes only"), &dialog);
    selectedOnly->setChecked(!m_canvas->selectedIndices().isEmpty());
    form->addRow(QString(), selectedOnly);
    auto* sides = new QSpinBox(&dialog);
    sides->setRange(3, 128);
    sides->setValue(32);
    form->addRow(tr("Circle polygon sides"), sides);
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    form->addRow(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return;
    const QString from = source->currentText();
    const QString to = target->currentText();
    if (from.isEmpty() || to.isEmpty()) return;
    const QSet<int> selected = m_canvas->selectedIndices();
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    const auto axisBox = [](const QVector<QPointF>& points) {
        if (points.isEmpty()) return QVector<QPointF>();
        QRectF bounds = QPolygonF(points).boundingRect();
        return QVector<QPointF>{bounds.topLeft(), bounds.topRight(),
                                bounds.bottomRight(), bounds.bottomLeft()};
    };
    const auto circleData = [](const QVector<QPointF>& points, QPointF* center,
                               double* radius) {
        if (points.size() != 2) return false;
        *center = points[0];
        *radius = QLineF(points[0], points[1]).length();
        return *radius > 0.0;
    };
    const auto rotateCircleBox = [](const QPointF& center, double radius) {
        const int left = qRound(center.x() - radius);
        const int right = qRound(center.x() + radius);
        const int top = qRound(center.y() - radius);
        const int bottom = qRound(center.y() + radius);
        return QVector<QPointF>{QPointF(left, top), QPointF(right, top),
                                QPointF(right, bottom), QPointF(left, bottom)};
    };
    int converted = 0;
    snapshot();
    for (int index = 0; index < shapes.size(); ++index) {
        AnnotationShape& shape = shapes[index];
        if (shape.locked || shape.type != from ||
            (selectedOnly->isChecked() && !selected.contains(index)))
            continue;
        QVector<QPointF> convertedPoints;
        if (to == QStringLiteral("rectangle") ||
            to == QStringLiteral("rotation")) {
            if (from == QStringLiteral("circle")) {
                QPointF center;
                double radius = 0.0;
                if (!circleData(shape.points, &center, &radius)) continue;
                convertedPoints = rotateCircleBox(center, radius);
            } else {
                convertedPoints = axisBox(shape.points);
            }
        } else if (to == QStringLiteral("polygon")) {
            if (from == QStringLiteral("circle")) {
                QPointF center;
                double radius = 0.0;
                if (!circleData(shape.points, &center, &radius)) continue;
                for (int i = 0; i < sides->value(); ++i) {
                    const double angle =
                            2.0 * 3.141592653589793 * i / sides->value();
                    convertedPoints.append(center +
                                           QPointF(radius * std::cos(angle),
                                                   radius * std::sin(angle)));
                }
            } else {
                convertedPoints = shape.points;
                if (from == QStringLiteral("rectangle"))
                    convertedPoints = axisBox(convertedPoints);
            }
        } else if (to == QStringLiteral("quadrilateral")) {
            convertedPoints = from == QStringLiteral("circle")
                                      ? QVector<QPointF>()
                                      : (from == QStringLiteral("rectangle")
                                                 ? axisBox(shape.points)
                                                 : shape.points);
            if (convertedPoints.isEmpty() && from == QStringLiteral("circle")) {
                QPointF center;
                double radius = 0.0;
                if (!circleData(shape.points, &center, &radius)) continue;
                convertedPoints = rotateCircleBox(center, radius);
            }
        } else if (to == QStringLiteral("circle")) {
            QPointF center;
            double radius = 0.0;
            if (from == QStringLiteral("rectangle")) {
                convertedPoints = axisBox(shape.points);
                if (convertedPoints.size() == 4) {
                    center = (convertedPoints[0] + convertedPoints[2]) / 2.0;
                    radius = std::min(QLineF(convertedPoints[0],
                                             convertedPoints[1])
                                              .length(),
                                      QLineF(convertedPoints[1],
                                             convertedPoints[2])
                                              .length()) /
                             2.0;
                }
            } else if (from == QStringLiteral("rotation") &&
                       shape.points.size() == 4) {
                center = (shape.points[0] + shape.points[1] + shape.points[2] +
                          shape.points[3]) /
                         4.0;
                radius = std::numeric_limits<double>::max();
                for (int i = 0; i < 4; ++i)
                    radius = std::min(radius, QLineF(shape.points[i],
                                                     shape.points[(i + 1) % 4])
                                                              .length() /
                                                      2.0);
            }
            if (radius <= 0.0 || radius == std::numeric_limits<double>::max())
                continue;
            convertedPoints = {center, center + QPointF(radius, 0.0)};
        } else if (to == QStringLiteral("linestrip") &&
                   from == QStringLiteral("line")) {
            convertedPoints = shape.points;
        }
        if (convertedPoints.isEmpty()) continue;
        shape.points = convertedPoints;
        shape.type = to;
        shape.extra.remove(QStringLiteral("direction"));
        if (to == QStringLiteral("rotation"))
            shape.extra.insert(QStringLiteral("direction"), 0);
        ++converted;
    }
    if (converted == 0) return;
    m_canvas->setShapes(shapes);
    m_canvas->setSelectedShapes(selected.values().toVector());
    updateObjects();
    setDirty(true);
    m_status->setText(tr("Converted %1 shape(s) from %2 to %3")
                              .arg(converted)
                              .arg(from, to));
}

void AnnotationWindow::editLabels() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;

    QStringList imageFiles;
    if (m_files) {
        for (int i = 0; i < m_files->count(); ++i) {
            const QString path =
                    m_files->item(i)->data(Qt::UserRole).toString();
            if (!path.isEmpty()) imageFiles.append(path);
        }
    }
    if (imageFiles.isEmpty()) imageFiles.append(m_imagePath);
    if (!imageFiles.contains(m_imagePath)) imageFiles.append(m_imagePath);

    const auto sidecarPath = [this](const QString& image) {
        return sidecarCandidates(image).first();
    };
    QSet<QString> labels;
    QHash<QString, QColor> labelColors;
    QSet<QString> explicitColors;
    for (const QString& image : imageFiles) {
        QFile input(sidecarPath(image));
        if (!input.exists()) continue;
        if (!input.open(QIODevice::ReadOnly)) {
            QMessageBox::warning(this, tr("Label change manager"),
                                 tr("Unable to read %1").arg(input.fileName()));
            return;
        }
        QJsonParseError parseError;
        const QJsonDocument document =
                QJsonDocument::fromJson(input.readAll(), &parseError);
        if (parseError.error != QJsonParseError::NoError ||
            !document.isObject()) {
            QMessageBox::warning(
                    this, tr("Label change manager"),
                    tr("Cannot parse %1: %2")
                            .arg(input.fileName(), parseError.errorString()));
            return;
        }
        if (document.object().value(QStringLiteral("type")).toString() ==
            QStringLiteral("video_classification"))
            continue;
        for (const QJsonValue& value :
             document.object().value(QStringLiteral("shapes")).toArray()) {
            if (value.isObject()) {
                const QString label = value.toObject()
                                              .value(QStringLiteral("label"))
                                              .toString();
                if (!label.isEmpty()) {
                    labels.insert(label);
                    const bool hasColor = value.toObject().contains(
                            QStringLiteral("acloudviewer_color"));
                    if (!labelColors.contains(label) ||
                        (hasColor && !explicitColors.contains(label)))
                        labelColors.insert(
                                label,
                                annotationShapeColor(label, value.toObject()));
                    if (hasColor) explicitColors.insert(label);
                }
            }
        }
    }
    if (labels.isEmpty()) {
        QMessageBox::information(this, tr("Label change manager"),
                                 tr("No labels were found in this folder."));
        return;
    }

    // Upstream LabelModifyDialog: the Lock column reflects the session
    // label lock state and applies to the canvas independent of the range.
    QSet<QString> sessionLocked;
    for (const AnnotationShape& shape : m_canvas->shapes())
        if (shape.locked) sessionLocked.insert(shape.label);
    QHash<QString, bool> lockChanges;

    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("AnnotationLabelManager"));
    dialog.setWindowTitle(tr("Label Change Manager"));
    dialog.setWindowFlags(dialog.windowFlags() | Qt::WindowMinimizeButtonHint |
                          Qt::WindowMaximizeButtonHint);
    dialog.resize(700, 400);

    auto* table = new QTableWidget(&dialog);
    table->setObjectName(QStringLiteral("AnnotationLabelTable"));
    table->setColumnCount(6);
    table->setHorizontalHeaderLabels({tr("Category"), tr("Delete"),
                                      tr("New Value"), tr("Visible"),
                                      tr("Lock"), tr("Color")});
    table->setSelectionMode(QAbstractItemView::NoSelection);
    table->setFocusPolicy(Qt::NoFocus);
    table->verticalHeader()->setDefaultSectionSize(40);
    table->horizontalHeader()->setSectionResizeMode(
            0, QHeaderView::ResizeToContents);
    table->horizontalHeader()->setSectionResizeMode(
            1, QHeaderView::ResizeToContents);
    table->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    table->horizontalHeader()->setSectionResizeMode(
            3, QHeaderView::ResizeToContents);
    table->horizontalHeader()->setSectionResizeMode(
            4, QHeaderView::ResizeToContents);
    table->horizontalHeader()->setSectionResizeMode(
            5, QHeaderView::ResizeToContents);
    table->horizontalHeaderItem(4)->setToolTip(
            tr("Session-only category lock; independent of the file range"));

    const auto checkboxCell = [&dialog](bool checked) {
        auto* cell = new QWidget(&dialog);
        auto* layout = new QHBoxLayout(cell);
        layout->setContentsMargins(0, 0, 0, 0);
        auto* checkbox = new QCheckBox(cell);
        checkbox->setChecked(checked);
        layout->addWidget(checkbox, 0, Qt::AlignCenter);
        return cell;
    };
    QStringList sortedLabels = labels.values();
    std::sort(sortedLabels.begin(), sortedLabels.end(),
              [](const QString& left, const QString& right) {
                  return left.toCaseFolded() < right.toCaseFolded();
              });
    table->setRowCount(sortedLabels.size());
    for (int row = 0; row < sortedLabels.size(); ++row) {
        const QString& label = sortedLabels.at(row);
        auto* category = new QTableWidgetItem(label);
        category->setFlags(category->flags() & ~Qt::ItemIsEditable);
        category->setToolTip(tr("Double-click to copy label text"));
        table->setItem(row, 0, category);
        table->setCellWidget(row, 1, checkboxCell(false));
        auto* replacement = new QLineEdit(table);
        replacement->setObjectName(
                QStringLiteral("AnnotationLabelReplacement"));
        table->setCellWidget(row, 2, replacement);
        table->setCellWidget(row, 3, checkboxCell(true));
        auto* lockCell = checkboxCell(sessionLocked.contains(label));
        connect(lockCell->findChild<QCheckBox*>(), &QCheckBox::toggled, &dialog,
                [&lockChanges, label](bool locked) {
                    lockChanges.insert(label, locked);
                });
        table->setCellWidget(row, 4, lockCell);
        const QColor color =
                labelColors.value(label, annotationShapeColor(label, {}));
        auto* swatch = new QPushButton(table);
        swatch->setObjectName(QStringLiteral("AnnotationLabelColorButton"));
        swatch->setFixedSize(28, 28);
        swatch->setProperty("labelColor", color);
        swatch->setProperty("originalColor", color);
        const auto showColor = [swatch](const QColor& value) {
            swatch->setToolTip(QObject::tr("Change color: %1")
                                       .arg(value.name(QColor::HexArgb)));
            swatch->setStyleSheet(
                    QStringLiteral(
                            "background-color:%1; border:1px solid #555; "
                            "border-radius:14px;")
                            .arg(value.name(QColor::HexRgb)));
        };
        showColor(color);
        connect(swatch, &QPushButton::clicked, &dialog,
                [&dialog, swatch, showColor]() {
                    const QColor selected = QColorDialog::getColor(
                            swatch->property("labelColor").value<QColor>(),
                            &dialog, QObject::tr("Label color"),
                            QColorDialog::ShowAlphaChannel |
                                    QColorDialog::DontUseNativeDialog);
                    if (!selected.isValid()) return;
                    swatch->setProperty("labelColor", selected);
                    showColor(selected);
                });
        table->setCellWidget(row, 5, swatch);
    }
    connect(table, &QTableWidget::itemDoubleClicked, &dialog,
            [](QTableWidgetItem* item) {
                if (item && item->column() == 0)
                    QApplication::clipboard()->setText(item->text());
            });
    table->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(table, &QTableWidget::customContextMenuRequested, &dialog,
            [&dialog, table](const QPoint& point) {
                const int column = table->columnAt(point.x());
                if (column != 3 && column != 4) return;
                QMenu menu(&dialog);
                QAction* selectAll = menu.addAction(QObject::tr("Select All"));
                QAction* deselectAll =
                        menu.addAction(QObject::tr("Deselect All"));
                QAction* selected =
                        menu.exec(table->viewport()->mapToGlobal(point));
                if (selected != selectAll && selected != deselectAll) return;
                for (int row = 0; row < table->rowCount(); ++row)
                    table->cellWidget(row, column)
                            ->findChild<QCheckBox*>()
                            ->setChecked(selected == selectAll);
            });

    auto* fromLabel = new QLabel(tr("From:"), &dialog);
    auto* from = new QSpinBox(&dialog);
    from->setObjectName(QStringLiteral("AnnotationLabelFrom"));
    from->setRange(1, std::max(1, qtCompatSizeInt(imageFiles)));
    from->setValue(1);
    auto* toLabel = new QLabel(tr("To:"), &dialog);
    auto* to = new QSpinBox(&dialog);
    to->setObjectName(QStringLiteral("AnnotationLabelTo"));
    to->setRange(1, std::max(1, qtCompatSizeInt(imageFiles)));
    to->setValue(std::max(1, qtCompatSizeInt(imageFiles)));
    auto* go = new QPushButton(tr("Go"), &dialog);
    go->setObjectName(QStringLiteral("AnnotationLabelApplyRange"));
    auto* rangeLayout = new QHBoxLayout;
    rangeLayout->addStretch(1);
    rangeLayout->addWidget(fromLabel);
    rangeLayout->addWidget(from);
    rangeLayout->addWidget(toLabel);
    rangeLayout->addWidget(to);
    rangeLayout->addWidget(go);
    rangeLayout->addStretch(1);

    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    buttons->setObjectName(QStringLiteral("AnnotationLabelButtons"));
    auto* layout = new QVBoxLayout(&dialog);
    layout->addWidget(table);
    layout->addLayout(rangeLayout);
    layout->addWidget(buttons);

    struct LabelRule {
        QString replacement;
        bool remove = false;
        bool visible = true;
        QColor color;
        bool colorChanged = false;
    };
    const auto collectRules = [table, &sortedLabels]() {
        QHash<QString, LabelRule> rules;
        for (int row = 0; row < sortedLabels.size(); ++row) {
            const auto* deleteCell = table->cellWidget(row, 1);
            const auto* visibleCell = table->cellWidget(row, 3);
            const auto* deleteBox = deleteCell->findChild<QCheckBox*>();
            const auto* visibleBox = visibleCell->findChild<QCheckBox*>();
            const auto* replacement =
                    qobject_cast<QLineEdit*>(table->cellWidget(row, 2));
            LabelRule rule;
            rule.remove = deleteBox && deleteBox->isChecked();
            rule.visible = !visibleBox || visibleBox->isChecked();
            rule.replacement =
                    replacement ? replacement->text().trimmed() : QString();
            const auto* swatch =
                    qobject_cast<QPushButton*>(table->cellWidget(row, 5));
            if (swatch) {
                rule.color = swatch->property("labelColor").value<QColor>();
                rule.colorChanged =
                        rule.color !=
                        swatch->property("originalColor").value<QColor>();
            }
            rules.insert(sortedLabels.at(row), rule);
        }
        return rules;
    };

    const auto applyChanges = [this, &dialog, &imageFiles, &sidecarPath, from,
                               to, collectRules, &sessionLocked,
                               &lockChanges]() {
        if (from->value() > to->value()) {
            QMessageBox::warning(
                    &dialog, tr("Label change manager"),
                    tr("The start file must not be after the end file."));
            return false;
        }
        const QHash<QString, LabelRule> rules = collectRules();
        // Upstream validate_label parity: under "exact" every replacement
        // label must already exist in the unique label list, checked before
        // any file is touched.
        if (m_validateLabel == QStringLiteral("exact")) {
            for (auto rule = rules.constBegin(); rule != rules.constEnd();
                 ++rule) {
                if (rule->replacement.isEmpty() ||
                    validateLabel(rule->replacement))
                    continue;
                QMessageBox::warning(
                        &dialog, tr("Label change manager"),
                        tr("Label \"%1\" is not in the unique label list "
                           "(exact validation).")
                                .arg(rule->replacement));
                return false;
            }
        }
        struct PendingWrite {
            QString path;
            QByteArray data;
        };
        QVector<PendingWrite> pending;
        for (int index = from->value() - 1; index < to->value(); ++index) {
            const QString path = sidecarPath(imageFiles.at(index));
            QFile input(path);
            if (!input.exists()) continue;
            if (!input.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(&dialog, tr("Label change manager"),
                                     tr("Unable to read %1").arg(path));
                return false;
            }
            QJsonParseError parseError;
            const QJsonDocument document =
                    QJsonDocument::fromJson(input.readAll(), &parseError);
            if (parseError.error != QJsonParseError::NoError ||
                !document.isObject()) {
                QMessageBox::warning(
                        &dialog, tr("Label change manager"),
                        tr("Cannot parse %1: %2")
                                .arg(path, parseError.errorString()));
                return false;
            }
            QJsonObject object = document.object();
            QJsonArray updatedShapes;
            bool changed = false;
            for (const QJsonValue& value :
                 object.value(QStringLiteral("shapes")).toArray()) {
                if (!value.isObject()) {
                    updatedShapes.append(value);
                    continue;
                }
                QJsonObject shape = value.toObject();
                const QString label =
                        shape.value(QStringLiteral("label")).toString();
                const auto rule = rules.constFind(label);
                if (rule == rules.constEnd()) {
                    updatedShapes.append(shape);
                    continue;
                }
                const bool locked =
                        shape.value(QStringLiteral("locked")).toBool();
                if (rule->remove && !locked && !sessionLocked.contains(label)) {
                    changed = true;
                    continue;
                }
                if (!rule->replacement.isEmpty() &&
                    rule->replacement != label) {
                    shape.insert(QStringLiteral("label"), rule->replacement);
                    changed = true;
                }
                if (shape.value(QStringLiteral("visible")).toBool(true) !=
                    rule->visible) {
                    shape.insert(QStringLiteral("visible"), rule->visible);
                    changed = true;
                }
                if (rule->colorChanged && rule->color.isValid()) {
                    const QColor color = rule->color;
                    shape.insert(QStringLiteral("acloudviewer_color"),
                                 QJsonArray{color.red(), color.green(),
                                            color.blue(), color.alpha()});
                    const QByteArray encoded =
                            shape.value(QStringLiteral("acloudviewer_mask_png"))
                                    .toString()
                                    .toLatin1();
                    if (!encoded.isEmpty()) {
                        QImage mask =
                                QImage::fromData(
                                        QByteArray::fromBase64(encoded), "PNG")
                                        .convertToFormat(QImage::Format_ARGB32);
                        if (mask.isNull()) {
                            QMessageBox::warning(
                                    &dialog, tr("Label change manager"),
                                    tr("Cannot decode a mask in %1").arg(path));
                            return false;
                        }
                        for (int y = 0; y < mask.height(); ++y) {
                            auto* pixels =
                                    reinterpret_cast<QRgb*>(mask.scanLine(y));
                            for (int x = 0; x < mask.width(); ++x) {
                                const int alpha = qAlpha(pixels[x]);
                                if (alpha)
                                    pixels[x] =
                                            qRgba(color.red(), color.green(),
                                                  color.blue(), alpha);
                            }
                        }
                        QByteArray bytes;
                        QBuffer buffer(&bytes);
                        if (!buffer.open(QIODevice::WriteOnly) ||
                            !mask.save(&buffer, "PNG")) {
                            QMessageBox::warning(
                                    &dialog, tr("Label change manager"),
                                    tr("Cannot encode a mask in %1").arg(path));
                            return false;
                        }
                        shape.insert(QStringLiteral("acloudviewer_mask_png"),
                                     QString::fromLatin1(bytes.toBase64()));
                    }
                    changed = true;
                }
                updatedShapes.append(shape);
            }
            if (!changed) continue;
            object.insert(QStringLiteral("shapes"), updatedShapes);
            pending.append({path, QJsonDocument(object).toJson(
                                          QJsonDocument::Indented)});
        }
        for (const PendingWrite& write : pending) {
            QSaveFile output(write.path);
            if (!output.open(QIODevice::WriteOnly) ||
                output.write(write.data) != write.data.size() ||
                !output.commit()) {
                QMessageBox::warning(
                        &dialog, tr("Label change manager"),
                        tr("Unable to save %1: %2")
                                .arg(write.path, output.errorString()));
                return false;
            }
        }
        m_dirty = false;
        if (!m_imagePath.isEmpty()) openFile(m_imagePath);
        // Upstream confirm_changes: lock toggles are session-only and hit
        // the current canvas shapes of the (possibly renamed) label.
        if (!lockChanges.isEmpty()) {
            QVector<AnnotationShape> next = m_canvas->shapes();
            bool lockApplied = false;
            for (auto change = lockChanges.constBegin();
                 change != lockChanges.constEnd(); ++change) {
                const auto rule = rules.constFind(change.key());
                if (rule != rules.constEnd() && rule->remove) continue;
                const QString target =
                        rule != rules.constEnd() && !rule->replacement.isEmpty()
                                ? rule->replacement
                                : change.key();
                for (AnnotationShape& shape : next)
                    if (shape.label == target &&
                        shape.locked != change.value()) {
                        shape.locked = change.value();
                        lockApplied = true;
                    }
            }
            if (lockApplied) {
                snapshot();
                m_canvas->setShapes(next);
                updateObjects();
                setDirty(true);
            }
        }
        m_status->setText(tr("Labels modified successfully"));
        return true;
    };
    const auto applyAndAccept = [applyChanges, &dialog]() {
        if (applyChanges()) dialog.accept();
    };
    connect(buttons, &QDialogButtonBox::accepted, &dialog, applyAndAccept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    connect(go, &QPushButton::clicked, &dialog, applyAndAccept);
    dialog.exec();
}

void AnnotationWindow::editGroupIds() {
    // Upstream label_dialog.py GroupIDModifyDialog contract: cross-file
    // group ID remap/delete with a From/To range and a single Go action.
    if (m_imagePath.isEmpty() || !confirmSave()) return;

    QStringList imageFiles;
    if (m_files) {
        for (int i = 0; i < m_files->count(); ++i) {
            const QString path =
                    m_files->item(i)->data(Qt::UserRole).toString();
            if (!path.isEmpty()) imageFiles.append(path);
        }
    }
    if (imageFiles.isEmpty()) imageFiles.append(m_imagePath);
    if (!imageFiles.contains(m_imagePath)) imageFiles.append(m_imagePath);
    const auto sidecarPath = [this](const QString& image) {
        return sidecarCandidates(image).first();
    };
    QSet<int> groupIds;
    for (const QString& image : imageFiles) {
        QFile input(sidecarPath(image));
        if (!input.exists() || !input.open(QIODevice::ReadOnly)) continue;
        QJsonParseError parseError;
        const QJsonDocument document =
                QJsonDocument::fromJson(input.readAll(), &parseError);
        if (parseError.error != QJsonParseError::NoError ||
            !document.isObject())
            continue;
        for (const QJsonValue& value :
             document.object().value(QStringLiteral("shapes")).toArray()) {
            const QJsonValue group =
                    value.toObject().value(QStringLiteral("group_id"));
            if (group.isDouble()) groupIds.insert(group.toInt());
        }
    }
    if (groupIds.isEmpty()) {
        QMessageBox::information(this, tr("Group ID Change Manager"),
                                 tr("No group IDs were found in this folder."));
        return;
    }
    QList<int> sortedIds = groupIds.values();
    std::sort(sortedIds.begin(), sortedIds.end());

    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("AnnotationGroupManager"));
    dialog.setWindowTitle(tr("Group ID Change Manager"));
    dialog.setWindowFlags(dialog.windowFlags() | Qt::WindowMinimizeButtonHint |
                          Qt::WindowMaximizeButtonHint);
    dialog.resize(960, 480);
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(24, 24, 24, 24);
    layout->setSpacing(20);
    auto* table = new QTableWidget(&dialog);
    table->setObjectName(QStringLiteral("AnnotationGroupTable"));
    table->setColumnCount(3);
    table->setHorizontalHeaderLabels(
            {tr("Ori Group-ID"), tr("New Group-ID"), tr("Delete Group by ID")});
    table->setSelectionMode(QAbstractItemView::NoSelection);
    table->setFocusPolicy(Qt::NoFocus);
    table->horizontalHeader()->setStretchLastSection(true);
    table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Fixed);
    for (int column = 0; column < 3; ++column)
        table->setColumnWidth(column, 260);
    table->verticalHeader()->setDefaultSectionSize(50);
    table->verticalHeader()->setFixedWidth(50);
    table->setRowCount(sortedIds.size());
    for (int row = 0; row < sortedIds.size(); ++row) {
        auto* original =
                new QTableWidgetItem(QString::number(sortedIds.at(row)));
        original->setTextAlignment(Qt::AlignCenter);
        original->setFlags(original->flags() & ~Qt::ItemIsEditable);
        table->setItem(row, 0, original);
        auto* edit = new QLineEdit(table);
        edit->setValidator(new QIntValidator(0, 9999, edit));
        edit->setPlaceholderText(tr("Enter new ID"));
        edit->setAlignment(Qt::AlignCenter);
        edit->setFixedHeight(28);
        auto* editCell = new QWidget(table);
        auto* editLayout = new QHBoxLayout(editCell);
        editLayout->setContentsMargins(4, 4, 4, 4);
        editLayout->setAlignment(Qt::AlignCenter);
        editLayout->addWidget(edit);
        table->setCellWidget(row, 1, editCell);
        auto* remove = new QCheckBox(table);
        auto* removeCell = new QWidget(table);
        auto* removeLayout = new QHBoxLayout(removeCell);
        removeLayout->setContentsMargins(4, 4, 4, 4);
        removeLayout->setAlignment(Qt::AlignCenter);
        removeLayout->addWidget(remove);
        table->setCellWidget(row, 2, removeCell);
        connect(remove, &QCheckBox::toggled, edit, [edit](bool checked) {
            if (checked) {
                edit->clear();
                edit->setPlaceholderText(QString());
                edit->setReadOnly(true);
            } else {
                edit->setPlaceholderText(QObject::tr("Enter new ID"));
                edit->setReadOnly(false);
            }
        });
        connect(edit, &QLineEdit::textChanged, remove,
                [remove](const QString& text) {
                    remove->setEnabled(text.isEmpty());
                });
    }
    layout->addWidget(table);

    auto* from = new QSpinBox(&dialog);
    from->setObjectName(QStringLiteral("AnnotationGroupFrom"));
    from->setRange(1, std::max(1, qtCompatSizeInt(imageFiles)));
    from->setValue(1);
    auto* to = new QSpinBox(&dialog);
    to->setObjectName(QStringLiteral("AnnotationGroupTo"));
    to->setRange(1, std::max(1, qtCompatSizeInt(imageFiles)));
    to->setValue(std::max(1, qtCompatSizeInt(imageFiles)));
    auto* go = new QPushButton(tr("Go"), &dialog);
    go->setObjectName(QStringLiteral("AnnotationGroupApplyRange"));
    auto* rangeLayout = new QHBoxLayout;
    rangeLayout->addStretch(1);
    rangeLayout->addWidget(new QLabel(tr("From:"), &dialog));
    rangeLayout->addWidget(from);
    rangeLayout->addWidget(new QLabel(tr("To:"), &dialog));
    rangeLayout->addWidget(to);
    rangeLayout->addWidget(go);
    rangeLayout->addStretch(1);
    layout->addLayout(rangeLayout);

    const auto applyChanges = [this, &dialog, &imageFiles, &sidecarPath, from,
                               to, table]() {
        if (from->value() > to->value()) {
            from->setValue(1);
            to->setValue(std::max(1, qtCompatSizeInt(imageFiles)));
            QMessageBox::information(&dialog, tr("Invalid Range"),
                                     tr("Please enter a valid range."));
            return false;
        }
        QHash<int, int> updated;
        QSet<int> deleted;
        for (int row = 0; row < table->rowCount(); ++row) {
            const int oldId = table->item(row, 0)->text().toInt();
            const auto* removeBox =
                    table->cellWidget(row, 2)->findChild<QCheckBox*>();
            if (removeBox && removeBox->isChecked()) {
                deleted.insert(oldId);
                continue;
            }
            const auto* edit =
                    table->cellWidget(row, 1)->findChild<QLineEdit*>();
            const QString text = edit ? edit->text().trimmed() : QString();
            if (!text.isEmpty() && text.toInt() != oldId)
                updated.insert(oldId, text.toInt());
        }
        struct PendingWrite {
            QString path;
            QByteArray data;
        };
        QVector<PendingWrite> pending;
        for (int index = from->value() - 1; index < to->value(); ++index) {
            const QString path = sidecarPath(imageFiles.at(index));
            QFile input(path);
            if (!input.exists()) continue;
            if (!input.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(&dialog, tr("Group ID Change Manager"),
                                     tr("Unable to read %1").arg(path));
                return false;
            }
            QJsonParseError parseError;
            const QJsonDocument document =
                    QJsonDocument::fromJson(input.readAll(), &parseError);
            if (parseError.error != QJsonParseError::NoError ||
                !document.isObject()) {
                QMessageBox::warning(
                        &dialog, tr("Group ID Change Manager"),
                        tr("Cannot parse %1: %2")
                                .arg(path, parseError.errorString()));
                return false;
            }
            QJsonObject object = document.object();
            QJsonArray updatedShapes;
            bool changed = false;
            for (const QJsonValue& value :
                 object.value(QStringLiteral("shapes")).toArray()) {
                if (!value.isObject()) {
                    updatedShapes.append(value);
                    continue;
                }
                QJsonObject shape = value.toObject();
                const QJsonValue group =
                        shape.value(QStringLiteral("group_id"));
                if (group.isDouble()) {
                    const int oldId = group.toInt();
                    // Upstream matches the delete list on the original ID.
                    if (deleted.contains(oldId)) {
                        changed = true;
                        continue;
                    }
                    const auto update = updated.constFind(oldId);
                    if (update != updated.constEnd()) {
                        shape.insert(QStringLiteral("group_id"),
                                     update.value());
                        changed = true;
                    }
                }
                updatedShapes.append(shape);
            }
            if (!changed) continue;
            object.insert(QStringLiteral("shapes"), updatedShapes);
            pending.append({path, QJsonDocument(object).toJson(
                                          QJsonDocument::Indented)});
        }
        for (const PendingWrite& write : pending) {
            QSaveFile output(write.path);
            if (!output.open(QIODevice::WriteOnly) ||
                output.write(write.data) != write.data.size() ||
                !output.commit()) {
                QMessageBox::warning(
                        &dialog, tr("Group ID Change Manager"),
                        tr("Unable to save %1: %2")
                                .arg(write.path, output.errorString()));
                return false;
            }
        }
        m_dirty = false;
        if (!m_imagePath.isEmpty()) openFile(m_imagePath);
        m_status->setText(tr("Group IDs modified successfully"));
        return true;
    };
    connect(go, &QPushButton::clicked, &dialog, [&dialog, applyChanges]() {
        if (applyChanges()) dialog.accept();
    });
    dialog.exec();
}

void AnnotationWindow::restoreShortcuts() {
    auto& registry = ecvKeySequences::instance();
    QMap<QString, QString> legacyIds;
    const QString owner =
            QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling");
    {
        // Registering ~150 commands one-by-one otherwise reconciles every
        // listener on each insert (cubic overall). Batch the burst and let the
        // scope reconcile once; migration below still runs as its own
        // transaction.
        ecvKeySequences::BulkRegistrationScope bulkScope(registry);
        for (QAction* action : findChildren<QAction*>()) {
            const QString source =
                    action->property("qAnyShortcutId").toString();
            if (source.isEmpty() || action->property("shortcutProxy").toBool())
                continue;
            registry.registerPluginCommand(
                    owner, "annotation/" + source, action,
                    tr("Annotation") + " / " +
                            action->property("qAnyShortcutCategory").toString(),
                    tr("X-AnyLabeling Annotation"));
            legacyIds[source] =
                    action->property("shortcutCommandId").toString();
        }
    }
    // Drawing vertices and annotation history are one semantic Undo command.
    // The menu button remains a proxy; it no longer owns a competing Ctrl+Z.
    const QString undoId =
            m_undoAction->property("shortcutCommandId").toString();
    legacyIds[QStringLiteral("undo_last_point")] = undoId;
    m_undoLastPointAction->setProperty("shortcutCommandId", undoId);
    QStringList errors;
    if (!registry.migrateLegacyBindings(
                QStringLiteral("qAnyLabeling/shortcuts"), legacyIds, &errors))
        qWarning("qAnyLabeling: legacy shortcut migration rejected: %s",
                 qPrintable(errors.join("; ")));
    connect(&registry, &ecvKeySequences::commandsChanged, this,
            &AnnotationWindow::updateInstruction);
    updateInstruction();
}

void AnnotationWindow::openSettings(int page) {
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("AnnotationSettingsDialog"));
    dialog.setWindowTitle(tr("Settings"));
    dialog.setModal(true);
    dialog.resize(920, 600);
    // Upstream settings/dialog.py L107-117: 920x600 minimum, frameless
    // translucent shell with a custom header drag instead of a title bar.
    dialog.setMinimumSize(920, 600);
    dialog.setWindowFlags(Qt::Dialog | Qt::FramelessWindowHint |
                          Qt::NoDropShadowWindowHint);
    dialog.setAttribute(Qt::WA_TranslucentBackground);
    dialog.setStyleSheet(QStringLiteral("background: transparent;"));

    // Upstream _build_palette derived from the active workspace theme.
    const bool settingsDark =
            palette().color(QPalette::Window).lightness() < 128;
    const QString leftBg = settingsDark ? QStringLiteral("rgb(44,44,46)")
                                        : QStringLiteral("rgb(225,225,225)");
    const QString leftText = settingsDark ? QStringLiteral("rgb(174,174,178)")
                                          : QStringLiteral("rgb(144,144,144)");
    const QString leftHover = settingsDark ? QStringLiteral("rgb(58,58,60)")
                                           : QStringLiteral("rgb(217,217,220)");
    const QString leftSelected = settingsDark
                                         ? QStringLiteral("rgb(72,72,74)")
                                         : QStringLiteral("rgb(212,212,216)");
    const QString rightBg = settingsDark ? QStringLiteral("rgb(24,24,24)")
                                         : QStringLiteral("rgb(239,238,239)");
    const QString cardBg = settingsDark ? QStringLiteral("rgb(44,44,46)")
                                        : QStringLiteral("rgb(234,234,235)");
    const QString titleText = settingsDark ? QStringLiteral("rgb(245,245,247)")
                                           : QStringLiteral("rgb(0,0,0)");
    const QString descText = settingsDark ? QStringLiteral("rgb(174,174,178)")
                                          : QStringLiteral("rgb(144,144,144)");
    const QString line = settingsDark ? QStringLiteral("rgb(72,72,74)")
                                      : QStringLiteral("rgb(228,228,231)");
    const QString borderLight = settingsDark ? QStringLiteral("#48484a")
                                             : QStringLiteral("#d2d2d7");
    const QString activeText = palette().color(QPalette::Highlight).name();

    auto* dialogRoot = new QVBoxLayout(&dialog);
    dialogRoot->setContentsMargins(0, 0, 0, 0);
    dialogRoot->setSpacing(0);
    auto* shell = new QFrame(&dialog);
    shell->setObjectName(QStringLiteral("settingsShell"));
    auto* shellLayout = new QHBoxLayout(shell);
    shellLayout->setContentsMargins(0, 0, 0, 0);
    shellLayout->setSpacing(0);
    dialogRoot->addWidget(shell);

    auto* sidebar = new QWidget(shell);
    sidebar->setObjectName(QStringLiteral("AnnotationSettingsSidebar"));
    sidebar->setFixedWidth(160);
    sidebar->setStyleSheet(
            QStringLiteral(
                    "QWidget#AnnotationSettingsSidebar { background: %1; "
                    "border-top-left-radius: 11px; "
                    "border-bottom-left-radius: 11px; }")
                    .arg(leftBg));
    auto* sidebarLayout = new QVBoxLayout(sidebar);
    sidebarLayout->setContentsMargins(0, 12, 0, 12);
    sidebarLayout->setSpacing(10);
    auto* brand = new QWidget(sidebar);
    auto* brandLayout = new QHBoxLayout(brand);
    brandLayout->setContentsMargins(16, 0, 8, 0);
    brandLayout->setSpacing(8);
    auto* brandIcon = new QLabel(brand);
    brandIcon->setFixedSize(20, 20);
    brandIcon->setPixmap(newIcon(QStringLiteral("settings")).pixmap(20, 20));
    auto* brandTitle = new QLabel(tr("Settings"), brand);
    brandTitle->setObjectName(QStringLiteral("AnnotationSettingsBrand"));
    brandTitle->setStyleSheet(
            QStringLiteral("color: %1; font-weight: 600; font-size: 14px;")
                    .arg(leftText));
    brandLayout->addWidget(brandIcon);
    brandLayout->addWidget(brandTitle, 1);
    sidebarLayout->addWidget(brand);

    auto* navigation = new QListWidget(sidebar);
    navigation->setObjectName(QStringLiteral("AnnotationSettingsNavigation"));
    navigation->setFrameShape(QFrame::NoFrame);
    navigation->setSpacing(6);
    navigation->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    navigation->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    navigation->setStyleSheet(
            QStringLiteral(
                    "QListWidget { background: transparent; border: none; "
                    "outline: none; }"
                    "QListWidget::item { border-radius: 8px; height: 28px; }"
                    "QListWidget::item:hover { background: %1; }"
                    "QListWidget::item:selected { background: %2; }")
                    .arg(leftHover, leftSelected));
    // Upstream nav rows: a 20px icon plus text inside a 144x28 item widget.
    const auto navPixmap = [this](const QString& name, const QColor& color) {
        QFile svg(iconPath(name + QStringLiteral(".svg")));
        QPixmap pixmap(20, 20);
        pixmap.fill(Qt::transparent);
        if (svg.open(QIODevice::ReadOnly)) {
            QByteArray data = svg.readAll();
            data.replace("currentColor", color.name().toUtf8());
            QSvgRenderer renderer(data);
            QPainter painter(&pixmap);
            painter.setRenderHint(QPainter::Antialiasing);
            renderer.render(&painter);
        }
        return pixmap;
    };
    QVector<QLabel*> navTexts;
    QVector<QLabel*> navIcons;
    QStringList navIconNames;
    const auto addNavItem = [&](const QString& iconName, const QString& text) {
        auto* item = new QListWidgetItem(navigation);
        item->setSizeHint(QSize(144, 28));
        item->setText(text);
        auto* row = new QWidget(navigation);
        auto* rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(16, 0, 8, 0);
        rowLayout->setSpacing(8);
        auto* iconLabel = new QLabel(row);
        iconLabel->setFixedSize(20, 20);
        auto* textLabel = new QLabel(text, row);
        textLabel->setStyleSheet(QStringLiteral("color: %1;").arg(leftText));
        rowLayout->addWidget(iconLabel);
        rowLayout->addWidget(textLabel);
        rowLayout->addStretch(1);
        row->setStyleSheet(QStringLiteral("background: transparent;"));
        navigation->setItemWidget(item, row);
        navTexts.append(textLabel);
        navIcons.append(iconLabel);
        navIconNames.append(iconName);
    };
    addNavItem(QStringLiteral("command"), tr("Shortcuts"));
    addNavItem(QStringLiteral("sliders-horizontal"), tr("General"));
    addNavItem(QStringLiteral("shapes"), tr("Shape"));
    addNavItem(QStringLiteral("frame"), tr("Canvas"));
    navigation->setFixedHeight(4 * (28 + 2 * 6));
    sidebarLayout->addWidget(navigation);
    sidebarLayout->addStretch();
    shellLayout->addWidget(sidebar);

    auto* content = new QWidget(shell);
    content->setObjectName(QStringLiteral("AnnotationSettingsContent"));
    content->setStyleSheet(
            QStringLiteral(
                    "QWidget#AnnotationSettingsContent { background: %1; "
                    "border-left: 1px solid %2; border-top-right-radius: 11px; "
                    "border-bottom-right-radius: 11px; }")
                    .arg(rightBg, line));
    auto* contentLayout = new QVBoxLayout(content);
    contentLayout->setContentsMargins(0, 0, 0, 0);
    contentLayout->setSpacing(0);
    auto* header = new QWidget(content);
    header->setFixedHeight(48);
    auto* headerLayout = new QHBoxLayout(header);
    headerLayout->setContentsMargins(16, 0, 0, 0);
    headerLayout->setSpacing(10);
    auto* title = new QLabel(header);
    title->setObjectName(QStringLiteral("AnnotationSettingsTitle"));
    title->setStyleSheet(
            QStringLiteral("color: %1; font-weight: 700; font-size: 15px;")
                    .arg(titleText));
    auto* settingsClose = new QPushButton(QString(QChar(0x00d7)), header);
    settingsClose->setObjectName(QStringLiteral("AnnotationSettingsClose"));
    settingsClose->setFixedSize(48, 48);
    settingsClose->setCursor(Qt::PointingHandCursor);
    settingsClose->setFocusPolicy(Qt::NoFocus);
    settingsClose->setStyleSheet(
            QStringLiteral(
                    "QPushButton { border: none; background: transparent; "
                    "color: %1; "
                    "font-size: 16px; font-weight: 500; border-radius: 0px; "
                    "outline: none; }"
                    "QPushButton:hover { background: rgb(239,68,68); color: "
                    "white; "
                    "border-top-right-radius: 11px; }")
                    .arg(titleText));
    connect(settingsClose, &QPushButton::clicked, &dialog, &QDialog::reject);
    headerLayout->addWidget(title);
    headerLayout->addStretch(1);
    headerLayout->addWidget(settingsClose);
    auto* headerLine = new QFrame(content);
    headerLine->setFrameShape(QFrame::HLine);
    headerLine->setFrameShadow(QFrame::Plain);
    headerLine->setStyleSheet(QStringLiteral("background: %1; max-height: 1px; "
                                             "min-height: 1px; border: none;")
                                      .arg(line));
    auto* contentArea = new QWidget(content);
    auto* root = new QVBoxLayout(contentArea);
    root->setContentsMargins(16, 16, 16, 12);
    root->setSpacing(8);
    auto* card = new QFrame(contentArea);
    card->setObjectName(QStringLiteral("AnnotationSettingsCard"));
    // Upstream content_card plus editors.py row tokens (padding 5px 8px,
    // radius 6, min-height 24 from utils/style.py:get_spinbox_style).
    card->setStyleSheet(
            QStringLiteral(
                    "QFrame#AnnotationSettingsCard { background: %1; "
                    "border-radius: 12px; }"
                    "QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { "
                    "padding: 5px 8px; border: 1px solid %2; border-radius: "
                    "6px; "
                    "min-height: 24px; selection-background-color: %3; }")
                    .arg(cardBg, borderLight, activeText));
    auto* cardLayout = new QVBoxLayout(card);
    cardLayout->setContentsMargins(0, 0, 0, 0);
    cardLayout->setSpacing(0);
    auto* tabs = new QStackedWidget(card);
    tabs->setObjectName(QStringLiteral("AnnotationSettingsPages"));
    cardLayout->addWidget(tabs);
    root->addWidget(card, 1);
    auto* settingsStatus = new QLabel(contentArea);
    settingsStatus->setObjectName(QStringLiteral("AnnotationSettingsStatus"));
    settingsStatus->setWordWrap(true);
    settingsStatus->setMinimumHeight(32);
    settingsStatus->setMaximumHeight(40);
    settingsStatus->setStyleSheet(QStringLiteral("color: %1;").arg(descText));
    root->addWidget(settingsStatus);
    contentLayout->addWidget(header);
    contentLayout->addWidget(headerLine);
    contentLayout->addWidget(contentArea, 1);
    shellLayout->addWidget(content, 1);
    auto* dragFilter = new SettingsDragFilter(&dialog, &dialog);
    header->installEventFilter(dragFilter);

    auto* general = new QWidget(tabs);
    auto* generalForm = new QFormLayout(general);
    generalForm->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    auto* keepBrightness =
            new QCheckBox(tr("Keep previous brightness"), general);
    auto* keepContrast = new QCheckBox(tr("Keep previous contrast"), general);
    auto* autoLastLabel = new QCheckBox(tr("Auto use last label"), general);
    auto* autoHighlight = new QCheckBox(tr("Auto highlight shape"), general);
    auto* autoSwitchEdit =
            new QCheckBox(tr("Switch to edit mode after drawing"), general);
    auto* exifScan = new QCheckBox(tr("Apply EXIF orientation"), general);
    auto* systemClipboard =
            new QCheckBox(tr("Use system clipboard for objects"), general);
    auto* switchChecked =
            new QCheckBox(tr("Switch to checked image after marking"), general);
    keepBrightness->setChecked(m_keepBrightnessAction &&
                               m_keepBrightnessAction->isChecked());
    keepContrast->setChecked(m_keepContrastAction &&
                             m_keepContrastAction->isChecked());
    autoLastLabel->setChecked(m_autoUseLastLabelAction &&
                              m_autoUseLastLabelAction->isChecked());
    autoHighlight->setChecked(m_autoHighlightShape);
    autoSwitchEdit->setChecked(m_autoSwitchToEditMode);
    exifScan->setChecked(m_exifScanEnabled);
    systemClipboard->setChecked(m_systemClipboard);
    switchChecked->setChecked(m_switchToChecked);
    generalForm->addRow(tr("Behavior"), keepBrightness);
    generalForm->addRow(QString(), keepContrast);
    generalForm->addRow(QString(), autoLastLabel);
    generalForm->addRow(QString(), autoHighlight);
    generalForm->addRow(QString(), autoSwitchEdit);
    generalForm->addRow(QString(), exifScan);
    generalForm->addRow(QString(), systemClipboard);
    generalForm->addRow(QString(), switchChecked);
    auto* displayLabelPopup = new QCheckBox(tr("Display label popup"), general);
    displayLabelPopup->setChecked(m_displayLabelPopup);
    auto* fileListEditable =
            new QCheckBox(tr("File list checkbox editable"), general);
    fileListEditable->setObjectName(
            QStringLiteral("AnnotationSettingsFileListEditable"));
    fileListEditable->setChecked(m_fileListCheckboxEditable);
    generalForm->addRow(QString(), displayLabelPopup);
    generalForm->addRow(QString(), fileListEditable);
    auto* sortLabels = new QCheckBox(tr("Sort labels"), general);
    sortLabels->setChecked(m_sortLabels);
    auto* showLabelTextField =
            new QCheckBox(tr("Show label text field"), general);
    showLabelTextField->setChecked(m_showLabelTextField);
    auto* labelCompletion = new QComboBox(general);
    labelCompletion->addItems(
            {QStringLiteral("startswith"), QStringLiteral("contains")});
    labelCompletion->setCurrentText(m_labelCompletion);
    auto* moveMode = new QComboBox(general);
    moveMode->addItems({QStringLiteral("auto"), QStringLiteral("center")});
    moveMode->setCurrentText(m_moveMode);
    auto* fitColumn = new QCheckBox(tr("Fit to content column"), general);
    fitColumn->setChecked(m_fitToContentColumn);
    auto* fitRow = new QCheckBox(tr("Fit to content row"), general);
    fitRow->setChecked(m_fitToContentRow);
    auto* fontCombo = new QFontComboBox(general);
    if (!m_fontFamily.isEmpty()) fontCombo->setCurrentFont(QFont(m_fontFamily));
    generalForm->addRow(tr("Label Dialog"), sortLabels);
    generalForm->addRow(QString(), showLabelTextField);
    generalForm->addRow(tr("Label completion"), labelCompletion);
    generalForm->addRow(tr("Move mode"), moveMode);
    generalForm->addRow(QString(), fitColumn);
    generalForm->addRow(QString(), fitRow);
    generalForm->addRow(tr("Application font"), fontCombo);
    auto* validateLabelMode = new QComboBox(general);
    validateLabelMode->setObjectName(
            QStringLiteral("AnnotationSettingsValidateLabel"));
    validateLabelMode->addItems(
            {QStringLiteral("(none)"), QStringLiteral("exact")});
    validateLabelMode->setCurrentText(m_validateLabel.isEmpty()
                                              ? QStringLiteral("(none)")
                                              : m_validateLabel);
    auto* loggerLevel = new QComboBox(general);
    loggerLevel->setObjectName(QStringLiteral("AnnotationSettingsLoggerLevel"));
    loggerLevel->addItems({QStringLiteral("info"), QStringLiteral("warning"),
                           QStringLiteral("error")});
    loggerLevel->setCurrentText(m_loggerLevel);
    generalForm->addRow(tr("Validate label"), validateLabelMode);
    generalForm->addRow(tr("Logger level"), loggerLevel);
    tabs->addWidget(general);

    auto* shape = new QWidget(tabs);
    auto* shapeForm = new QFormLayout(shape);
    auto* radius = new QSpinBox(shape);
    radius->setObjectName(QStringLiteral("AnnotationSettingsBrushRadius"));
    radius->setRange(1, 200);
    radius->setSuffix(tr(" px"));
    radius->setValue(m_brushRadius ? m_brushRadius->value()
                                   : m_defaultBrushRadius);
    auto* operation = new QComboBox(shape);
    operation->setObjectName(QStringLiteral("AnnotationSettingsBrushMode"));
    operation->addItem(tr("Paint"), 0);
    operation->addItem(tr("Erase"), 1);
    operation->addItem(tr("Invert"), 2);
    if (m_brushMode) operation->setCurrentIndex(m_brushMode->currentIndex());
    shapeForm->addRow(tr("Brush radius"), radius);
    shapeForm->addRow(tr("Brush operation"), operation);
    auto* magicThreshold = new QSpinBox(shape);
    magicThreshold->setObjectName(
            QStringLiteral("AnnotationSettingsMagicThreshold"));
    magicThreshold->setRange(0, 255);
    magicThreshold->setValue(m_magicDefaultThreshold);
    auto* magicSensitivity = new QDoubleSpinBox(shape);
    magicSensitivity->setObjectName(
            QStringLiteral("AnnotationSettingsMagicSensitivity"));
    magicSensitivity->setRange(0.1, 100.0);
    magicSensitivity->setDecimals(2);
    magicSensitivity->setValue(m_magicDragSensitivity);
    auto* magicLuminance = new QDoubleSpinBox(shape);
    magicLuminance->setObjectName(
            QStringLiteral("AnnotationSettingsMagicLuminance"));
    magicLuminance->setRange(0.0, 1.0);
    magicLuminance->setDecimals(2);
    magicLuminance->setValue(m_magicLuminanceWeight);
    shapeForm->addRow(tr("Magic wand threshold"), magicThreshold);
    shapeForm->addRow(tr("Magic wand drag sensitivity"), magicSensitivity);
    shapeForm->addRow(tr("Magic wand luminance weight"), magicLuminance);
    auto* pointSize = new QSpinBox(shape);
    pointSize->setObjectName(
            QStringLiteral("AnnotationSettingsShapePointSize"));
    pointSize->setRange(1, 64);
    pointSize->setValue(m_shapePointSize);
    auto* lineWidth = new QDoubleSpinBox(shape);
    lineWidth->setObjectName(
            QStringLiteral("AnnotationSettingsShapeLineWidth"));
    lineWidth->setRange(0.5, 32.0);
    lineWidth->setDecimals(1);
    lineWidth->setValue(m_shapeLineWidth);
    auto* magicSimplify = new QDoubleSpinBox(shape);
    magicSimplify->setRange(0.0, 100.0);
    magicSimplify->setDecimals(2);
    magicSimplify->setValue(m_magicSimplifyEpsilon);
    auto* magicOpacity = new QDoubleSpinBox(shape);
    magicOpacity->setRange(0.0, 1.0);
    magicOpacity->setDecimals(2);
    magicOpacity->setValue(m_magicOpacity);
    shapeForm->addRow(tr("Point size"), pointSize);
    shapeForm->addRow(tr("Line width"), lineWidth);
    shapeForm->addRow(tr("Magic wand simplify"), magicSimplify);
    shapeForm->addRow(tr("Magic wand preview opacity"), magicOpacity);
    auto* brushPointDistance = new QDoubleSpinBox(shape);
    brushPointDistance->setRange(0.0, 500.0);
    brushPointDistance->setDecimals(1);
    brushPointDistance->setValue(m_brushPointDistance);
    auto* brushSimplify = new QDoubleSpinBox(shape);
    brushSimplify->setRange(0.0, 100.0);
    brushSimplify->setDecimals(2);
    brushSimplify->setValue(m_brushSimplifyEpsilon);
    auto* brushUndoSteps = new QSpinBox(shape);
    brushUndoSteps->setRange(1, 1000);
    brushUndoSteps->setValue(m_brushMaxUndoSteps);
    auto* brushUndoMemory = new QSpinBox(shape);
    brushUndoMemory->setRange(1, 4096);
    brushUndoMemory->setSuffix(tr(" MB"));
    brushUndoMemory->setValue(m_brushMaxUndoMemoryMb);
    shapeForm->addRow(tr("Brush point distance"), brushPointDistance);
    shapeForm->addRow(tr("Brush simplify"), brushSimplify);
    shapeForm->addRow(tr("Brush undo steps"), brushUndoSteps);
    shapeForm->addRow(tr("Brush undo memory"), brushUndoMemory);
    // Source shape.* color group. Colors persist as hex strings and feed the
    // canvas render path through the same defaults as the source config.
    const auto colorButton = [](QWidget* parent, const QColor& initial) {
        auto* button = new QPushButton(initial.name(QColor::HexArgb), parent);
        QObject::connect(button, &QPushButton::clicked, button, [button]() {
            const QColor chosen = QColorDialog::getColor(
                    QColor(button->text()), button, QObject::tr("Shape color"));
            if (chosen.isValid()) button->setText(chosen.name(QColor::HexArgb));
        });
        return button;
    };
    const QSettings shapeStyleSettings;
    auto* strategy = new QComboBox(shape);
    strategy->addItem(tr("Auto (per label)"), QStringLiteral("auto"));
    strategy->addItem(tr("Manual"), QStringLiteral("manual"));
    strategy->setCurrentIndex(
            shapeStyleSettings.value(QStringLiteral(
                                             "qAnyLabeling/shapeColorStrategy"),
                                     QStringLiteral("auto"))
                                    .toString() == QStringLiteral("manual")
                    ? 1
                    : 0);
    auto* defaultColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral(
                                          "qAnyLabeling/defaultShapeColor"),
                                  QStringLiteral("#00ff00"))
                           .toString()));
    auto* shiftColor = new QSpinBox(shape);
    shiftColor->setRange(-5, 5);
    shiftColor->setValue(
            shapeStyleSettings
                    .value(QStringLiteral("qAnyLabeling/shiftAutoShapeColor"),
                           annotationConfig::value("shift_auto_shape_color"))
                    .toInt());
    auto* lineColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral("qAnyLabeling/shapeLineColor"),
                                  QStringLiteral("#8000ff00"))
                           .toString()));
    auto* fillColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral("qAnyLabeling/shapeFillColor"),
                                  QStringLiteral("#96dcdcdc"))
                           .toString()));
    auto* vertexColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral(
                                          "qAnyLabeling/shapeVertexFillColor"),
                                  QStringLiteral("#ff00ff00"))
                           .toString()));
    auto* selectLineColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral(
                                          "qAnyLabeling/shapeSelectLineColor"),
                                  QStringLiteral("#ffffffff"))
                           .toString()));
    auto* selectFillColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral(
                                          "qAnyLabeling/shapeSelectFillColor"),
                                  QStringLiteral("#9b00ff00"))
                           .toString()));
    auto* hoverVertexColor = colorButton(
            shape,
            QColor(shapeStyleSettings
                           .value(QStringLiteral("qAnyLabeling/"
                                                 "shapeHoverVertexFillColor"),
                                  QStringLiteral("#ffffffff"))
                           .toString()));
    shapeForm->addRow(tr("Shape color strategy"), strategy);
    shapeForm->addRow(tr("Default shape color"), defaultColor);
    shapeForm->addRow(tr("Auto color shift"), shiftColor);
    shapeForm->addRow(tr("Line color"), lineColor);
    shapeForm->addRow(tr("Fill color"), fillColor);
    shapeForm->addRow(tr("Vertex fill color"), vertexColor);
    shapeForm->addRow(tr("Select line color"), selectLineColor);
    shapeForm->addRow(tr("Select fill color"), selectFillColor);
    shapeForm->addRow(tr("Hover vertex fill color"), hoverVertexColor);
    auto* shapeScroll = new QScrollArea(tabs);
    shapeScroll->setWidgetResizable(true);
    shapeScroll->setFrameShape(QFrame::NoFrame);
    shapeScroll->setWidget(shape);
    tabs->addWidget(shapeScroll);

    auto* canvas = new QWidget(tabs);
    auto* canvasForm = new QFormLayout(canvas);
    auto* opacity = new QSlider(Qt::Horizontal, canvas);
    opacity->setObjectName(QStringLiteral("AnnotationSettingsMaskOpacity"));
    opacity->setRange(0, 255);
    opacity->setValue(m_canvas->maskOpacity());
    auto* shapeOpacity = new QSlider(Qt::Horizontal, canvas);
    shapeOpacity->setObjectName(
            QStringLiteral("AnnotationSettingsShapeOpacity"));
    shapeOpacity->setRange(0, 100);
    shapeOpacity->setValue(m_canvas->shapeOpacity());
    auto* showShapes = new QCheckBox(tr("Show shapes"), canvas);
    auto* showMasks = new QCheckBox(tr("Show masks"), canvas);
    auto* showLabels = new QCheckBox(tr("Show labels"), canvas);
    auto* showScores = new QCheckBox(tr("Show scores"), canvas);
    showScores->setObjectName(QStringLiteral("AnnotationSettingsShowScores"));
    auto* showGroups = new QCheckBox(tr("Show groups"), canvas);
    auto* showTexts = new QCheckBox(tr("Show descriptions"), canvas);
    auto* showAttributes = new QCheckBox(tr("Show attributes"), canvas);
    auto* showDegrees = new QCheckBox(tr("Show rotation degrees"), canvas);
    auto* showLinking = new QCheckBox(tr("Show KIE linking"), canvas);
    auto* epsilon = new QDoubleSpinBox(canvas);
    epsilon->setObjectName(QStringLiteral("AnnotationSettingsCanvasEpsilon"));
    epsilon->setRange(0.5, 100.0);
    epsilon->setDecimals(1);
    epsilon->setValue(m_canvasEpsilon);
    auto* doubleClickClose =
            new QCheckBox(tr("Double-click closes polygon"), canvas);
    doubleClickClose->setChecked(m_doubleClickClose);
    auto* doubleClickLabel =
            new QCheckBox(tr("Double-click edits label"), canvas);
    doubleClickLabel->setChecked(m_doubleClickEditLabel);
    auto* backups = new QSpinBox(canvas);
    backups->setRange(1, 1000);
    backups->setValue(m_numBackups);
    auto* wheelEdit =
            new QCheckBox(tr("Enable Wheel Rectangle Editing"), canvas);
    wheelEdit->setToolTip(
            tr("Use Alt+Wheel to adjust rectangle geometry while "
               "editing. Disabled by default."));
    wheelEdit->setChecked(m_wheelRectangleEditing);
    auto* wheelAdjust = new QDoubleSpinBox(canvas);
    wheelAdjust->setRange(0.1, 50.0);
    wheelAdjust->setDecimals(2);
    wheelAdjust->setValue(m_wheelAdjustStep);
    auto* wheelScale = new QDoubleSpinBox(canvas);
    wheelScale->setRange(0.001, 1.0);
    wheelScale->setDecimals(3);
    wheelScale->setValue(m_wheelScaleStep);
    auto* crosshair = new QCheckBox(tr("Show crosshair"), canvas);
    crosshair->setChecked(m_crosshairVisible);
    auto* crosshairWidth = new QDoubleSpinBox(canvas);
    crosshairWidth->setRange(0.5, 16.0);
    crosshairWidth->setDecimals(1);
    crosshairWidth->setValue(m_crosshairWidth);
    auto* crosshairOpacity = new QDoubleSpinBox(canvas);
    crosshairOpacity->setRange(0.0, 1.0);
    crosshairOpacity->setDecimals(2);
    crosshairOpacity->setValue(m_crosshairOpacity);
    auto* crosshairColor =
            new QPushButton(m_crosshairColor.name(QColor::HexRgb), canvas);
    connect(crosshairColor, &QPushButton::clicked, crosshairColor,
            [crosshairColor]() {
                const QColor chosen = QColorDialog::getColor(
                        QColor(crosshairColor->text()), crosshairColor,
                        tr("Crosshair color"));
                if (chosen.isValid())
                    crosshairColor->setText(chosen.name(QColor::HexRgb));
            });
    auto* rotationLarge = new QDoubleSpinBox(canvas);
    rotationLarge->setRange(0.01, 45.0);
    rotationLarge->setDecimals(2);
    rotationLarge->setValue(m_rotationLargeIncrement);
    auto* rotationSmall = new QDoubleSpinBox(canvas);
    rotationSmall->setRange(0.01, 10.0);
    rotationSmall->setDecimals(2);
    rotationSmall->setValue(m_rotationSmallIncrement);
    auto* rotationReset =
            new QCheckBox(tr("Reset Out-of-Bounds Rotation Boxes"), canvas);
    rotationReset->setToolTip(
            tr("Reset rotation boxes outside the image to axis-aligned "
               "rotation boxes within the image."));
    rotationReset->setChecked(m_resetOutOfBoundsRotation);
    auto* cuboidDepth = new QDoubleSpinBox(canvas);
    cuboidDepth->setRange(0.0, 10000.0);
    cuboidDepth->setDecimals(1);
    cuboidDepth->setValue(m_cuboidMinDepth);
    showShapes->setChecked(m_showShapesAction &&
                           m_showShapesAction->isChecked());
    showMasks->setChecked(m_showMasksAction && m_showMasksAction->isChecked());
    showLabels->setChecked(m_showLabelsAction &&
                           m_showLabelsAction->isChecked());
    showScores->setChecked(m_showScoresAction &&
                           m_showScoresAction->isChecked());
    showGroups->setChecked(m_showGroupsAction &&
                           m_showGroupsAction->isChecked());
    showTexts->setChecked(m_showTextsAction && m_showTextsAction->isChecked());
    showAttributes->setChecked(m_showAttributesAction &&
                               m_showAttributesAction->isChecked());
    showDegrees->setChecked(m_showDegreesAction &&
                            m_showDegreesAction->isChecked());
    showLinking->setChecked(m_showLinkingAction &&
                            m_showLinkingAction->isChecked());
    canvasForm->addRow(tr("Mask opacity"), opacity);
    canvasForm->addRow(tr("Shape opacity"), shapeOpacity);
    canvasForm->addRow(QString(), showShapes);
    canvasForm->addRow(QString(), showMasks);
    canvasForm->addRow(QString(), showLabels);
    canvasForm->addRow(QString(), showScores);
    canvasForm->addRow(QString(), showGroups);
    canvasForm->addRow(QString(), showTexts);
    canvasForm->addRow(QString(), showAttributes);
    canvasForm->addRow(QString(), showDegrees);
    canvasForm->addRow(QString(), showLinking);
    canvasForm->addRow(tr("Hit epsilon"), epsilon);
    canvasForm->addRow(QString(), doubleClickClose);
    canvasForm->addRow(QString(), doubleClickLabel);
    canvasForm->addRow(tr("Undo backups"), backups);
    canvasForm->addRow(QString(), wheelEdit);
    canvasForm->addRow(tr("Wheel adjust step"), wheelAdjust);
    canvasForm->addRow(tr("Wheel scale step"), wheelScale);
    canvasForm->addRow(QString(), crosshair);
    canvasForm->addRow(tr("Crosshair width"), crosshairWidth);
    canvasForm->addRow(tr("Crosshair opacity"), crosshairOpacity);
    canvasForm->addRow(tr("Crosshair color"), crosshairColor);
    canvasForm->addRow(tr("Rotation large increment"), rotationLarge);
    canvasForm->addRow(tr("Rotation small increment"), rotationSmall);
    canvasForm->addRow(QString(), rotationReset);
    canvasForm->addRow(tr("Cuboid minimum depth"), cuboidDepth);
    auto* canvasScroll = new QScrollArea(tabs);
    canvasScroll->setWidgetResizable(true);
    canvasScroll->setFrameShape(QFrame::NoFrame);
    canvasScroll->setWidget(canvas);
    tabs->addWidget(canvasScroll);

    auto* shortcuts = new QWidget(tabs);
    auto* shortcutsLayout = new QVBoxLayout(shortcuts);
    auto* shortcutNote = new QLabel(
            tr("All annotation and plugin command bindings are managed in the "
               "central shortcut settings. Filter by plugin and feature to "
               "edit every alternative, check conflicts or restore defaults. "
               "Changes there take effect immediately and are independent of "
               "this dialog's OK and Cancel buttons."),
            shortcuts);
    shortcutNote->setWordWrap(true);
    shortcutsLayout->addWidget(shortcutNote);
    auto* configureShortcuts =
            new QPushButton(tr("Open central shortcut settings"), shortcuts);
    configureShortcuts->setObjectName(
            QStringLiteral("AnnotationConfigureShortcuts"));
    shortcutsLayout->addWidget(configureShortcuts, 0, Qt::AlignLeft);
    shortcutsLayout->addStretch();
    connect(configureShortcuts, &QPushButton::clicked, &dialog, []() {
        ecvKeySequences::instance().requestShortcutSettings(
                QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling"));
    });
    tabs->insertWidget(0, shortcuts);
    connect(navigation, &QListWidget::currentRowChanged, tabs,
            &QStackedWidget::setCurrentIndex);
    connect(navigation, &QListWidget::currentRowChanged, title,
            [navigation, title](int row) {
                if (QListWidgetItem* item = navigation->item(row))
                    title->setText(item->text());
            });
    navigation->setCurrentRow(std::clamp(page, 0, navigation->count() - 1));

    // Upstream _set_status: info/success/error colors on the bottom strip.
    const auto setStatus = [settingsStatus, descText](const QString& text,
                                                      const QString& level) {
        const QString color = level == QStringLiteral("error")
                                      ? QStringLiteral("rgb(255,69,58)")
                              : level == QStringLiteral("success")
                                      ? QStringLiteral("rgb(48,209,88)")
                                      : descText;
        settingsStatus->setStyleSheet(QStringLiteral("color: %1;").arg(color));
        settingsStatus->setText(text);
    };
    // Upstream _update_nav_visuals: the active row adopts the primary color.
    const auto refreshNavVisuals = [this, navTexts, navIcons, navIconNames,
                                    navPixmap, activeText, leftText](int row) {
        for (int i = 0; i < navTexts.size(); ++i) {
            const QColor color(i == row ? QColor(activeText)
                                        : QColor(leftText));
            navTexts[i]->setStyleSheet(
                    QStringLiteral("color: %1;").arg(color.name()));
            navIcons[i]->setPixmap(navPixmap(navIconNames[i], color));
        }
    };
    refreshNavVisuals(navigation->currentRow());
    setStatus(tr("Ready to edit settings"), QStringLiteral("info"));
    connect(navigation, &QListWidget::currentRowChanged, &dialog,
            [&, setStatus, refreshNavVisuals](int row) {
                refreshNavVisuals(row);
                if (row < 0 || row >= navigation->count()) return;
                if (row == 0) {
                    setStatus(tr("Ready to edit shortcuts"),
                              QStringLiteral("info"));
                } else {
                    setStatus(tr("Ready to edit %1 settings")
                                      .arg(navigation->item(row)->text()),
                              QStringLiteral("info"));
                }
            });

    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    buttons->setStyleSheet(
            QStringLiteral(
                    "QPushButton { min-width: 84px; min-height: 30px; "
                    "border: 1px solid %1; border-radius: 8px; background: %2; "
                    "color: %3; padding: 0 12px; }"
                    "QPushButton:hover { background: %4; }")
                    .arg(line, rightBg, titleText, cardBg));
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, [&]() {
        QSettings settings;
        if (m_keepBrightnessAction)
            m_keepBrightnessAction->setChecked(keepBrightness->isChecked());
        if (m_keepContrastAction)
            m_keepContrastAction->setChecked(keepContrast->isChecked());
        if (m_autoUseLastLabelAction)
            m_autoUseLastLabelAction->setChecked(autoLastLabel->isChecked());
        m_autoHighlightShape = autoHighlight->isChecked();
        m_autoSwitchToEditMode = autoSwitchEdit->isChecked();
        m_exifScanEnabled = exifScan->isChecked();
        m_systemClipboard = systemClipboard->isChecked();
        if (m_useSystemClipboardAction)
            m_useSystemClipboardAction->setChecked(m_systemClipboard);
        m_switchToChecked = switchChecked->isChecked();
        m_displayLabelPopup = displayLabelPopup->isChecked();
        m_fileListCheckboxEditable = fileListEditable->isChecked();
        settings.setValue(QStringLiteral("qAnyLabeling/displayLabelPopup"),
                          m_displayLabelPopup);
        settings.setValue(
                QStringLiteral("qAnyLabeling/fileListCheckboxEditable"),
                m_fileListCheckboxEditable);
        const QColor crosshairChosen(crosshairColor->text());
        if (!crosshairChosen.isValid()) {
            setStatus(tr("Invalid crosshair color. Enter a valid color value."),
                      QStringLiteral("error"));
            return;
        }
        m_crosshairColor = crosshairChosen;
        settings.setValue(QStringLiteral("qAnyLabeling/crosshairColor"),
                          m_crosshairColor.name(QColor::HexArgb));
        // Source label-dialog / move-mode / shape-color groups.
        m_sortLabels = sortLabels->isChecked();
        m_showLabelTextField = showLabelTextField->isChecked();
        m_labelCompletion = labelCompletion->currentText();
        m_moveMode = moveMode->currentText();
        m_fitToContentColumn = fitColumn->isChecked();
        m_fitToContentRow = fitRow->isChecked();
        settings.setValue(QStringLiteral("qAnyLabeling/sortLabels"),
                          m_sortLabels);
        settings.setValue(QStringLiteral("qAnyLabeling/showLabelTextField"),
                          m_showLabelTextField);
        settings.setValue(QStringLiteral("qAnyLabeling/labelCompletion"),
                          m_labelCompletion);
        settings.setValue(QStringLiteral("qAnyLabeling/moveMode"), m_moveMode);
        settings.setValue(QStringLiteral("qAnyLabeling/fitToContentColumn"),
                          m_fitToContentColumn);
        settings.setValue(QStringLiteral("qAnyLabeling/fitToContentRow"),
                          m_fitToContentRow);
        m_fontFamily = fontCombo->currentFont().family();
        settings.setValue(QStringLiteral("qAnyLabeling/fontFamily"),
                          m_fontFamily);
        m_validateLabel =
                validateLabelMode->currentText() == QStringLiteral("exact")
                        ? QStringLiteral("exact")
                        : QString();
        m_loggerLevel = loggerLevel->currentText();
        settings.setValue(QStringLiteral("qAnyLabeling/validateLabel"),
                          m_validateLabel);
        settings.setValue(QStringLiteral("qAnyLabeling/loggerLevel"),
                          m_loggerLevel);
        // Immediate effect on the level-gated plugin logger.
        qany_log::refreshLevel();
        if (!m_fontFamily.isEmpty()) setFont(QFont(m_fontFamily));
        settings.setValue(QStringLiteral("qAnyLabeling/shapeColorStrategy"),
                          strategy->currentData().toString());
        m_canvas->setShapeColorMode(
                strategy->currentData().toString() == QStringLiteral("manual")
                        ? AnnotationCanvas::ShapeColorMode::Manual
                        : AnnotationCanvas::ShapeColorMode::Auto);
        const auto applyShapeColor = [this, &settings](const QString& key,
                                                       QPushButton* button) {
            const QColor parsed(button->text());
            if (!parsed.isValid()) return;
            settings.setValue(QStringLiteral("qAnyLabeling/") + key,
                              parsed.name(QColor::HexArgb));
        };
        applyShapeColor(QStringLiteral("defaultShapeColor"), defaultColor);
        m_canvas->setDefaultShapeColor(QColor(defaultColor->text()));
        m_canvas->setShiftAutoShapeColor(shiftColor->value());
        settings.setValue(QStringLiteral("qAnyLabeling/shiftAutoShapeColor"),
                          shiftColor->value());
        applyShapeColor(QStringLiteral("shapeLineColor"), lineColor);
        applyShapeColor(QStringLiteral("shapeFillColor"), fillColor);
        applyShapeColor(QStringLiteral("shapeVertexFillColor"), vertexColor);
        applyShapeColor(QStringLiteral("shapeSelectLineColor"),
                        selectLineColor);
        applyShapeColor(QStringLiteral("shapeSelectFillColor"),
                        selectFillColor);
        applyShapeColor(QStringLiteral("shapeHoverVertexFillColor"),
                        hoverVertexColor);
        m_canvas->setShapeStyleColors(
                QColor(lineColor->text()), QColor(fillColor->text()),
                QColor(vertexColor->text()), QColor(selectLineColor->text()),
                QColor(selectFillColor->text()),
                QColor(hoverVertexColor->text()));
        applyFileListCheckboxPolicy();
        settings.setValue(QStringLiteral("qAnyLabeling/autoHighlightShape"),
                          m_autoHighlightShape);
        settings.setValue(QStringLiteral("qAnyLabeling/autoSwitchToEditMode"),
                          m_autoSwitchToEditMode);
        settings.setValue(QStringLiteral("qAnyLabeling/exifScanEnabled"),
                          m_exifScanEnabled);
        settings.setValue(QStringLiteral("qAnyLabeling/systemClipboard"),
                          m_systemClipboard);
        settings.setValue(QStringLiteral("qAnyLabeling/switchToChecked"),
                          m_switchToChecked);
        if (m_brushRadius) m_brushRadius->setValue(radius->value());
        if (m_brushMode)
            m_brushMode->setCurrentIndex(operation->currentIndex());
        m_defaultMaskOpacity = opacity->value();
        m_canvas->setMaskOpacity(m_defaultMaskOpacity);
        settings.setValue(QStringLiteral("qAnyLabeling/maskOpacity"),
                          m_defaultMaskOpacity);
        m_defaultShapeOpacity = shapeOpacity->value();
        m_canvas->setShapeOpacity(m_defaultShapeOpacity);
        settings.setValue(QStringLiteral("qAnyLabeling/shapeOpacity"),
                          m_defaultShapeOpacity);
        m_magicDefaultThreshold = magicThreshold->value();
        m_magicDragSensitivity = magicSensitivity->value();
        m_magicLuminanceWeight = magicLuminance->value();
        m_magicOpacity = magicOpacity->value();
        m_canvas->setMagicWandOptions(m_magicDefaultThreshold,
                                      m_magicDragSensitivity,
                                      m_magicLuminanceWeight);
        m_canvas->setMagicWandOpacity(m_magicOpacity);
        settings.setValue(
                QStringLiteral("qAnyLabeling/magicWand/defaultThreshold"),
                m_magicDefaultThreshold);
        settings.setValue(
                QStringLiteral("qAnyLabeling/magicWand/dragSensitivity"),
                m_magicDragSensitivity);
        settings.setValue(
                QStringLiteral("qAnyLabeling/magicWand/luminanceWeight"),
                m_magicLuminanceWeight);
        m_shapePointSize = pointSize->value();
        m_shapeLineWidth = lineWidth->value();
        m_canvas->setShapeStyle(m_shapePointSize, m_shapeLineWidth);
        settings.setValue(QStringLiteral("qAnyLabeling/shape/pointSize"),
                          m_shapePointSize);
        settings.setValue(QStringLiteral("qAnyLabeling/shape/lineWidth"),
                          m_shapeLineWidth);
        m_magicSimplifyEpsilon = magicSimplify->value();
        m_canvas->setMagicWandSimplifyEpsilon(m_magicSimplifyEpsilon);
        m_brushPointDistance = brushPointDistance->value();
        m_brushSimplifyEpsilon = brushSimplify->value();
        m_brushMaxUndoSteps = brushUndoSteps->value();
        m_brushMaxUndoMemoryMb = brushUndoMemory->value();
        m_canvas->setBrushPointDistance(m_brushPointDistance);
        m_canvas->setBrushHistoryLimits(m_brushMaxUndoSteps,
                                        m_brushMaxUndoMemoryMb);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/magicWand/simplifyEpsilon"),
                m_magicSimplifyEpsilon);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/magicWand/opacity"),
                m_magicOpacity);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/brush/pointDistance"),
                m_brushPointDistance);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/brush/simplifyEpsilon"),
                m_brushSimplifyEpsilon);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/brush/maxUndoSteps"),
                m_brushMaxUndoSteps);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/brush/maxUndoMemoryMb"),
                m_brushMaxUndoMemoryMb);
        m_canvasEpsilon = epsilon->value();
        m_canvas->setHitEpsilon(m_canvasEpsilon);
        m_doubleClickClose = doubleClickClose->isChecked();
        m_doubleClickEditLabel = doubleClickLabel->isChecked();
        m_canvas->setDoubleClickClose(m_doubleClickClose);
        m_canvas->setDoubleClickEditLabel(m_doubleClickEditLabel);
        m_numBackups = backups->value();
        m_wheelRectangleEditing = wheelEdit->isChecked();
        m_wheelAdjustStep = wheelAdjust->value();
        m_wheelScaleStep = wheelScale->value();
        m_crosshairVisible = crosshair->isChecked();
        m_crosshairWidth = crosshairWidth->value();
        m_crosshairOpacity = crosshairOpacity->value();
        m_rotationLargeIncrement = rotationLarge->value();
        m_rotationSmallIncrement = rotationSmall->value();
        m_resetOutOfBoundsRotation = rotationReset->isChecked();
        m_cuboidMinDepth = cuboidDepth->value();
        m_canvas->setWheelRectangleEditing(m_wheelRectangleEditing,
                                           m_wheelAdjustStep, m_wheelScaleStep);
        m_canvas->setBrushPointDistance(m_brushPointDistance);
        m_canvas->setRotationIncrements(m_rotationLargeIncrement,
                                        m_rotationSmallIncrement);
        m_canvas->setResetOutOfBoundsRotation(m_resetOutOfBoundsRotation);
        const QJsonArray depth =
                annotationConfig::jsonValue(
                        QStringLiteral("canvas/cuboid/default_depth_vector"))
                        .toArray();
        m_canvas->setCuboidDefaults(
                QPointF(depth.at(0).toDouble(), depth.at(1).toDouble()),
                m_cuboidMinDepth);
        m_canvas->setCrosshair(m_crosshairVisible, m_crosshairWidth,
                               m_crosshairColor, m_crosshairOpacity);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/epsilon"),
                          m_canvasEpsilon);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/doubleClickClose"),
                m_doubleClickClose);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/doubleClickEditLabel"),
                m_doubleClickEditLabel);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/numBackups"),
                          m_numBackups);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/wheelRectangleEditing"),
                m_wheelRectangleEditing);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/wheelAdjustStep"),
                          m_wheelAdjustStep);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/wheelScaleStep"),
                          m_wheelScaleStep);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/crosshair/show"),
                          m_crosshairVisible);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/crosshair/width"),
                          m_crosshairWidth);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/crosshair/color"),
                          m_crosshairColor.name(QColor::HexArgb));
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/crosshair/opacity"),
                m_crosshairOpacity);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/rotation/largeIncrement"),
                m_rotationLargeIncrement);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/rotation/smallIncrement"),
                m_rotationSmallIncrement);
        settings.setValue(
                QStringLiteral("qAnyLabeling/canvas/rotation/resetOutOfBounds"),
                m_resetOutOfBoundsRotation);
        settings.setValue(QStringLiteral("qAnyLabeling/canvas/cuboid/minDepth"),
                          m_cuboidMinDepth);
        if (m_showShapesAction)
            m_showShapesAction->setChecked(showShapes->isChecked());
        if (m_showMasksAction)
            m_showMasksAction->setChecked(showMasks->isChecked());
        if (m_showLabelsAction)
            m_showLabelsAction->setChecked(showLabels->isChecked());
        if (m_showScoresAction)
            m_showScoresAction->setChecked(showScores->isChecked());
        if (m_showGroupsAction)
            m_showGroupsAction->setChecked(showGroups->isChecked());
        if (m_showTextsAction)
            m_showTextsAction->setChecked(showTexts->isChecked());
        if (m_showAttributesAction)
            m_showAttributesAction->setChecked(showAttributes->isChecked());
        if (m_showDegreesAction)
            m_showDegreesAction->setChecked(showDegrees->isChecked());
        if (m_showLinkingAction)
            m_showLinkingAction->setChecked(showLinking->isChecked());
        setStatus(tr("Settings saved"), QStringLiteral("success"));
        dialog.accept();
    });
    dialog.exec();
    updateInstruction();
}

QIcon AnnotationWindow::newIcon(const QString& name) const {
    // Upstream toolbar icons differ from the common dialog variants.
    const QString path = (name == QStringLiteral("circle") ||
                          name == QStringLiteral("undo") ||
                          name == QStringLiteral("scan-search"))
                                 ? QStringLiteral("toolbar/") + name
                                 : name;
    return annotationIcon(path,
                          palette().color(QPalette::Window).lightness() < 128);
}

void AnnotationWindow::resizeEvent(QResizeEvent* event) {
    QMainWindow::resizeEvent(event);
    // Upstream label_widget.py resizeEvent: debounce the density update.
    if (m_uiResizeTimer) m_uiResizeTimer->start();
}

void AnnotationWindow::applyToolbarScale() {
    auto* bar = findChild<QToolBar*>(QStringLiteral("AnnotationToolbar"));
    if (!bar) return;
    // Upstream widgets/toolbar.py ToolBar.setUiScale: round(26 * scale)
    // cells carrying round(18 * scale) icons.
    const int button = qRound(26 * m_uiScale);
    const int icon = qRound(18 * m_uiScale);
    m_toolbarHeight = button;
    bar->setIconSize(QSize(icon, icon));
    bar->setFixedHeight(button);
    const QList<QToolButton*> cells = bar->findChildren<QToolButton*>();
    for (QToolButton* cell : cells) {
        cell->setIconSize(QSize(icon, icon));
        cell->setFixedSize(button, button);
    }
    if (m_toolbarScrollArea)
        m_toolbarScrollArea->setFixedHeight(
                bar->height() +
                (m_toolbarScrollArea->horizontalScrollBar()->maximum() > 0
                         ? 6
                         : 0));
}

void AnnotationWindow::updateUiDensity() {
    // Upstream label_widget.py _update_ui_density.
    const qreal raw =
            qMin(1.5, qMax(1.0, qMin(width() / 1920.0, height() / 1000.0)));
    const qreal scale = qRound(raw * 8) / 8.0;
    if (!qFuzzyCompare(scale, m_uiScale)) {
        m_uiScale = scale;
        // The source scales the application font; the host application
        // owns its font, so the scaled font stays scoped to this workspace.
        QFont scaled = m_baseFont;
        if (scaled.pointSizeF() > 0)
            scaled.setPointSizeF(scaled.pointSizeF() * scale);
        else
            scaled.setPixelSize(qRound(scaled.pixelSize() * scale));
        setFont(scaled);
        // QStyle polish after a font change resets fixed cell sizes.
        applyToolbarScale();
    }

    // Upstream right_sidebar: min = round(base * scale), max = 2 * base.
    const int baseWidth = qRound(m_sidebarBaseWidth * m_uiScale);
    if (!m_rightSidebar || !m_workspaceSplitter) return;
    m_rightSidebar->setMinimumWidth(baseWidth);
    m_rightSidebar->setMaximumWidth(baseWidth * 2);
    const int available =
            m_workspaceSplitter->width() - m_workspaceSplitter->handleWidth();
    const int target = m_sidebarWidthRatio >= 0.0
                               ? qRound(available * m_sidebarWidthRatio)
                               : baseWidth;
    m_rightSidebarWidth = qMax(baseWidth, qMin(baseWidth * 2, target));
    if (!m_rightSidebar->isHidden())
        m_workspaceSplitter->setSizes({qMax(1, available - m_rightSidebarWidth),
                                       m_rightSidebarWidth});
}

void AnnotationWindow::applyTheme(const QString& mode) {
    QPalette palette = QApplication::style()->standardPalette();
    const bool dark =
            mode == QStringLiteral("dark") ||
            (mode == QStringLiteral("auto") &&
             QApplication::palette().color(QPalette::Window).lightness() < 128);
    QString stylesheet;
    if (dark) {
        // Source utils/theme.py:get_dark_palette. Keep the palette scoped to
        // this workspace so changing a plugin theme never changes the host.
        for (const auto group :
             {QPalette::Active, QPalette::Inactive, QPalette::Disabled}) {
            for (const auto& entry :
                 std::initializer_list<QPair<QPalette::ColorRole, const char*>>{
                         {QPalette::Window, "#1c1c1e"},
                         {QPalette::WindowText, "#f5f5f7"},
                         {QPalette::Base, "#2c2c2e"},
                         {QPalette::AlternateBase, "#1c1c1e"},
                         {QPalette::Text, "#f5f5f7"},
                         {QPalette::BrightText, "#f5f5f7"},
                         {QPalette::Button, "#2c2c2e"},
                         {QPalette::ButtonText, "#f5f5f7"},
                         {QPalette::Highlight, "#0A84FF"},
                         {QPalette::HighlightedText, "#ffffff"},
                         {QPalette::ToolTipBase, "#2c2c2e"},
                         {QPalette::ToolTipText, "#f5f5f7"},
                         {QPalette::Mid, "#2c2c2e"},
                         {QPalette::Dark, "#1c1c1e"},
                         {QPalette::Shadow, "#1c1c1e"}})
                palette.setColor(group, entry.first, QColor(entry.second));
            qtCompatSetPlaceholderTextColor(palette, group, QColor("#8e8e93"));
        }
        for (const auto role :
             {QPalette::WindowText, QPalette::Text, QPalette::ButtonText})
            palette.setColor(QPalette::Disabled, role, QColor("#aeaeb2"));
        QFile source(QStringLiteral(
                ":/CC/plugin/qAnyLabeling/resources/theme/dark.qss"));
        if (source.open(QIODevice::ReadOnly))
            stylesheet = QString::fromUtf8(source.readAll());
    }
    // Upstream supplies this natural palette application-wide. Styled Qt
    // children do not inherit a parent's palette, so rebuild only our hierarchy
    // before QSS polish; the host application's palette remains untouched.
    m_workspacePalette = palette;
    QList<QPair<QPointer<QWidget>, QString>> styles;
    styles.append(qMakePair(QPointer<QWidget>(this), styleSheet()));
    for (auto* child : findChildren<QWidget*>())
        styles.append(qMakePair(QPointer<QWidget>(child), child->styleSheet()));
    for (const auto& item : styles)
        if (item.first && !item.second.isEmpty())
            item.first->setStyleSheet(QString());
    for (const auto& item : styles)
        if (item.first) item.first->setPalette(palette);
    for (const auto& item : styles)
        if (item.first && item.first != this && !item.second.isEmpty())
            item.first->setStyleSheet(item.second);
    setStyleSheet(stylesheet);
    for (auto* combo : {m_remoteModel, m_remoteTask})
        if (combo)
            combo->setStyleSheet(chatStyle("workspace_settings_combo", dark));
    if (m_modelControlsScroll) {
        m_modelControlsScroll->setStyleSheet(
                chatStyle("workspace_model_selection_scroll_area", dark));
        for (auto* combo : m_modelPanel->findChildren<QComboBox*>())
            combo->setStyleSheet(chatStyle("workspace_settings_combo", dark));
        for (auto* spin : {m_confidence, m_iou})
            spin->setStyleSheet(chatStyle("workspace_double_spinbox", dark));
        m_samText->setStyleSheet(chatStyle("workspace_lineedit", dark));
        for (auto* button :
             {findChild<QPushButton*>(QStringLiteral("AnnotationRunModel")),
              findChild<QPushButton*>(QStringLiteral("AnnotationModelBrowse")),
              m_classesFilterButton}) {
            button->setStyleSheet(chatStyle(
                    button->objectName() == QLatin1String("AnnotationRunModel")
                            ? "workspace_highlight_button"
                            : "workspace_normal_button",
                    dark));
            button->ensurePolished();
            button->setMinimumWidth(button->sizeHint().width());
        }
        updatePromptButtonStyles();
    }
    // The source applies additional per-widget styles after its application
    // stylesheet. Keep both light and dark forms embedded and scoped here.
    QFile panelResource(QStringLiteral(
            ":/CC/plugin/qAnyLabeling/resources/theme/panels.json"));
    if (panelResource.open(QIODevice::ReadOnly)) {
        const auto styles = QJsonDocument::fromJson(panelResource.readAll())
                                    .object()
                                    .value(dark ? "dark" : "light")
                                    .toObject();
        for (const auto& name :
             {"Description", "Objects", "Labels", "ImageFlags", "Files"})
            if (auto* dock = findChild<QDockWidget*>(QString::fromLatin1(name)))
                dock->setStyleSheet(styles.value("dock").toString());
        for (auto* panel : findChildren<QFrame*>(
                     QStringLiteral("AnnotationSidebarSection"))) {
            panel->setProperty("panelBorderColor",
                               QColor(dark ? QStringLiteral("#3a3a3c")
                                           : QStringLiteral("#E5E5E5")));
            panel->setStyleSheet(styles.value("panel").toString());
            panel->update();
        }
        if (m_description)
            m_description->setStyleSheet(
                    styles.value("description").toString());
        for (const auto& name :
             {"AnnotationDescriptionVisibility", "AnnotationLabelsVisibility",
              "AnnotationObjectsVisibility"})
            if (auto* box = findChild<QCheckBox*>(QString::fromLatin1(name)))
                box->setStyleSheet(styles.value("checkbox").toString());
    }
    for (auto* dialog : findChildren<QDialog*>()) {
        dialog->setStyleSheet(QString());
        dialog->setPalette(palette);
        dialog->setStyleSheet(stylesheet);
    }
    if (m_adjustmentPanel) {
        m_adjustmentPanel->setStyleSheet(
                QStringLiteral(
                        "#canvas_adjustment { background: "
                        "rgba(255,255,255,220); "
                        "border: none; border-radius: 6px; }"
                        "#canvas_adjustment[collapsed='true'] { background: "
                        "transparent; }"
                        "#canvas_adjustment QLabel, #canvas_adjustment "
                        "QRadioButton "
                        "{ color: #333; font-size: 11px; background: "
                        "transparent; }"
                        "#canvas_adjustment QRadioButton { spacing: 3px; }"
                        "#canvas_adjustment QRadioButton::indicator { width: "
                        "12px; "
                        "height: 12px; border: 1px solid #666; border-radius: "
                        "7px; "
                        "background: white; }"
                        "#canvas_adjustment QRadioButton::indicator:checked { "
                        "border: 4px solid %1; width: 6px; height: 6px; }"
                        "#AnnotationCheckPass::indicator:checked { "
                        "border-color: #30D158; }"
                        "#AnnotationCheckFail::indicator:checked { "
                        "border-color: #FF453A; }"
                        "#canvas_adjustment QToolButton { background: "
                        "transparent; "
                        "border: none; border-radius: 3px; padding: 0; }"
                        "#canvas_adjustment QToolButton:hover { background: "
                        "rgba(120,120,120,110); }"
                        "#canvas_adjustment QToolButton:pressed { background: "
                        "rgba(120,120,120,150); }"
                        "#canvas_adjustment QSlider::groove:horizontal { "
                        "height: 4px; "
                        "background: rgba(0,0,0,55); border-radius: 2px; }"
                        "#canvas_adjustment QSlider::handle:horizontal { "
                        "background: %1; "
                        "border: none; width: 14px; height: 14px; margin: -5px "
                        "0; "
                        "border-radius: 7px; }"
                        "#canvas_adjustment QSlider::sub-page:horizontal { "
                        "background: %1; border-radius: 2px; }")
                        .arg(dark ? QStringLiteral("#0A84FF")
                                  : QStringLiteral("#0071e3")));
    }
    // Upstream utils/style.py:get_panel_style for the canvas RoundedPanel.
    if (m_canvasPanel) {
        m_canvasPanel->setProperty("panelBorderColor",
                                   QColor(dark ? QStringLiteral("#3a3a3c")
                                               : QStringLiteral("#E5E5E5")));
        m_canvasPanel->setStyleSheet(
                QStringLiteral("QFrame#sidebarPanel { background-color: %1; "
                               "border: 1px solid %2; border-radius: 12px; }")
                        .arg(dark ? QStringLiteral("#2c2c2e")
                                  : QStringLiteral("#f5f5f7"),
                             dark ? QStringLiteral("#3a3a3c")
                                  : QStringLiteral("#E5E5E5")));
        m_canvasPanel->update();
    }
    // Upstream CompareViewSlider: chat slider style plus a themed close pill.
    if (m_compareSlider) {
        m_compareSlider->setStyleSheet(
                QStringLiteral(
                        "QSlider { height: 20px; }"
                        "QSlider::groove:horizontal { border: none; height: "
                        "4px; "
                        "background: %1; margin: 0px; border-radius: 2px; }"
                        "QSlider::handle:horizontal { background: %2; border: "
                        "none; "
                        "width: 16px; height: 16px; margin: -6px 0; "
                        "border-radius: 8px; }"
                        "QSlider::sub-page:horizontal { background: %2; "
                        "border-radius: 2px; }")
                        .arg(dark ? QStringLiteral("#3a3a3c")
                                  : QStringLiteral("#E5E5E5"),
                             dark ? QStringLiteral("#0A84FF")
                                  : QStringLiteral("#0071e3")));
    }
    if (auto* close = findChild<QToolButton*>(
                QStringLiteral("CompareViewCloseButton"))) {
        close->setStyleSheet(
                QStringLiteral(
                        "QToolButton { background-color: %1; border: none; "
                        "border-radius: 10px; padding: 2px 6px; font-size: "
                        "14px; "
                        "font-weight: bold; color: %2; }"
                        "QToolButton:hover { background-color: %3; color: %4; }"
                        "QToolButton:pressed { background-color: %5; }")
                        .arg(dark ? QStringLiteral("#2c2c2e")
                                  : QStringLiteral("#f5f5f7"),
                             dark ? QStringLiteral("#aeaeb2")
                                  : QStringLiteral("#86868b"),
                             dark ? QStringLiteral("#3a3a3c")
                                  : QStringLiteral("#e5e5e5"),
                             dark ? QStringLiteral("#f5f5f7")
                                  : QStringLiteral("#1d1d1f"),
                             dark ? QStringLiteral("#48484a")
                                  : QStringLiteral("#d2d2d7")));
    }
    if (m_toolbarScrollArea) {
        m_toolbarScrollArea->setStyleSheet(
                chatStyle("workspace_toolbar_scroll_area", dark));
        m_toolbarScrollArea->viewport()->setAutoFillBackground(false);
    }
    // Upstream widgets/toolbar.py ToolBar QSS: transparent strip, borderless
    // 26px cells, radius-6 hover/checked states and a 1x18 themed separator.
    if (auto* bar = findChild<QToolBar*>(QStringLiteral("AnnotationToolbar"))) {
        bar->setStyleSheet(
                QStringLiteral(
                        "QToolBar#AnnotationToolbar { background: transparent; "
                        "padding: 0px; border: none; }"
                        "QToolBar#AnnotationToolbar QToolButton { border: "
                        "none; background: transparent; padding: 0px; "
                        "margin: 0px; }"
                        "QToolBar#AnnotationToolbar QToolButton:hover { "
                        "border: 1px solid %1; border-radius: 6px; "
                        "background: %2; }"
                        "QToolBar#AnnotationToolbar QToolButton:checked { "
                        "background: %3; border-radius: 6px; }"
                        "QToolBar#AnnotationToolbar "
                        "QToolButton#fitWindow:checked:!hover:!pressed { "
                        "background: transparent; }"
                        "QToolBar#AnnotationToolbar QToolButton:pressed { "
                        "background: %3; }"
                        "QToolBar#AnnotationToolbar "
                        "QToolButton#toggleImageTags:checked:!hover:!pressed "
                        "{ border: none; background: transparent; }"
                        "QToolBar#AnnotationToolbar::separator:horizontal { "
                        "background: %4; width: 1px; margin: %5px 0px; }")
                        .arg(dark ? QStringLiteral("#48484a")
                                  : QStringLiteral("#d2d2d7"),
                             dark ? QStringLiteral("#3a3a3c")
                                  : QStringLiteral("#e5e5e5"),
                             dark ? QStringLiteral("#48484a")
                                  : QStringLiteral("#d5d5d5"),
                             dark ? QStringLiteral("#aeaeb2")
                                  : QStringLiteral("#86868b"),
                             QString::number((m_toolbarHeight - 18) / 2)));
        // Applying a stylesheet sends StyleChange, which makes QToolBar
        // reset its layout spacing/margins from the current QStyle. Re-assert
        // the upstream widgets/toolbar.py metrics (zero margins, 2px gap)
        // after every theme polish so they survive theme switches.
        bar->layout()->setContentsMargins(0, 0, 0, 0);
        bar->layout()->setSpacing(2);
        applyToolbarScale();
    }
    // The canvas RoundedPanel stylesheet re-polishes child palettes, so the
    // canvas background must be applied after every widget-level style.
    if (m_canvas) {
        auto colors = m_canvas->palette();
        colors.setColor(QPalette::Window,
                        dark ? QColor("#1c1c1e") : QColor(Qt::white));
        m_canvas->setPalette(colors);
        m_canvas->update();
    }
}

void AnnotationWindow::updateModelControlsHeight() {
    if (!m_modelControlsScroll || !m_modelControlsScroll->widget()) return;
    auto* content = m_modelControlsScroll->widget();
    auto* bar = m_modelControlsScroll->horizontalScrollBar();
    const int barHeight =
            bar->maximum() > bar->minimum() ? bar->sizeHint().height() : 0;
    m_modelControlsScroll->setFixedHeight(content->sizeHint().height() +
                                          barHeight);
    if (auto* layout = content->layout()) {
        layout->invalidate();
        layout->activate();
        layout->setGeometry(content->rect());
    }
}

void AnnotationWindow::updatePromptButtonStyles() {
    if (!m_modelPanel || !m_canvas) return;
    const bool dark = palette().color(QPalette::Window).lightness() < 128;
    const QString tool = m_canvas->tool();
    const QString toolbarTool =
            tool == QLatin1String("sam_negative_point")
                    ? QStringLiteral("sam_point")
            : tool == QLatin1String("sam_positive_boxes") ||
                            tool == QLatin1String("sam_negative_boxes")
                    ? QStringLiteral("sam_box")
                    : tool;
    if (m_tools)
        for (auto* action : m_tools->actions())
            action->setChecked(action->data().toString() == toolbarTool);
    for (auto* button : m_modelPanel->findChildren<QPushButton*>()) {
        const QString name = button->property("remoteWidget").toString();
        if (name.isEmpty()) continue;
        const bool positive = (name == QLatin1String("button_add_point") &&
                               tool == QLatin1String("sam_point")) ||
                              ((name == QLatin1String("button_add_rect") ||
                                name == QLatin1String("add_pos_rect")) &&
                               (tool == QLatin1String("sam_positive_boxes") ||
                                tool == QLatin1String("sam_box")));
        const bool negative = (name == QLatin1String("button_remove_point") &&
                               tool == QLatin1String("sam_negative_point")) ||
                              (name == QLatin1String("add_neg_rect") &&
                               tool == QLatin1String("sam_negative_boxes"));
        const bool highlight = name == QLatin1String("button_send") ||
                               name == QLatin1String("button_run_rect");
        button->setStyleSheet(chatStyle(positive   ? "workspace_toggle_positive"
                                        : negative ? "workspace_toggle_negative"
                                        : highlight
                                                ? "workspace_highlight_button"
                                                : "workspace_normal_button",
                                        dark));
    }
}

void AnnotationWindow::updateInstruction() {
    if (!m_instruction || !m_canvas) return;
    const auto shortcut = [this](const QString& id) {
        for (QAction* action : findChildren<QAction*>()) {
            if (action->property("qAnyShortcutId").toString() == id) {
                const QString value =
                        action->shortcut().toString(QKeySequence::NativeText);
                return value.isEmpty() ? tr("None") : value;
            }
        }
        return tr("None");
    };
    QString mode = m_canvas->tool();
    if (m_tools) {
        for (QAction* action : m_tools->actions()) {
            if (action->data().toString() == mode) {
                mode = action->text();
                break;
            }
        }
    }
    m_instruction->setTextFormat(Qt::RichText);
    m_instruction->setText(
            tr("<b>Mode:</b> %1 | <b>Shortcuts:</b> Previous(%2), "
               "Next(%3), Rectangle(%4), Polygon(%5), Rotation(%6), "
               "Quadrilateral(%7), Settings(%8)")
                    .arg(mode.toHtmlEscaped(),
                         shortcut(QStringLiteral("open_prev")),
                         shortcut(QStringLiteral("open_next")),
                         shortcut(QStringLiteral("create_rectangle")),
                         shortcut(QStringLiteral("create_polygon")),
                         shortcut(QStringLiteral("create_rotation")),
                         shortcut(QStringLiteral("create_quadrilateral")),
                         shortcut(QStringLiteral("open_settings"))));
}

void AnnotationWindow::createActions() {
    const auto registerShortcut = [this](QAction* action,
                                         const QString& sourceKey,
                                         const QString& category) {
        if (!action || sourceKey.isEmpty()) return;
        if (annotationConfig::defaults()
                    .value(QStringLiteral("shortcuts"))
                    .toObject()
                    .contains(sourceKey))
            action->setShortcuts(annotationConfig::shortcuts(sourceKey));
        if (action->objectName().isEmpty())
            action->setObjectName(
                    QStringLiteral("qAnyShortcut_%1").arg(sourceKey));
        action->setProperty("qAnyShortcutId", sourceKey);
        action->setProperty("qAnyShortcutCategory", category);
        action->setProperty("qAnyShortcutDefaults",
                            QVariant::fromValue(action->shortcuts()));
        action->setProperty("qAnyShortcutDefault",
                            QVariant::fromValue(action->shortcut()));
        // Every annotation command is scoped to this top-level workspace.
        // Qt activates WindowShortcut only while this window is active, so
        // the host viewer keeps ownership of its own window shortcuts.
        action->setShortcutContext(Qt::WindowShortcut);
    };
    QMenu* fileMenu = menuBar()->addMenu(tr("File"));
    QMenu* editMenu = menuBar()->addMenu(tr("Edit"));
    QMenu* viewMenu = menuBar()->addMenu(tr("View"));
    QMenu* themeMenu = menuBar()->addMenu(tr("Theme"));
    QMenu* languageMenu = menuBar()->addMenu(tr("Language"));
    auto* themeGroup = new QActionGroup(this);
    themeGroup->setExclusive(true);
    const QString savedTheme =
            QSettings()
                    .value(QStringLiteral("qAnyLabeling/theme"),
                           annotationConfig::value("theme"))
                    .toString();
    const auto addTheme = [this, themeMenu, themeGroup, savedTheme](
                                  const QString& id, const QString& title) {
        auto* action = themeMenu->addAction(title);
        action->setObjectName(QStringLiteral("AnnotationTheme_") + id);
        action->setCheckable(true);
        action->setChecked(savedTheme == id);
        themeGroup->addAction(action);
        connect(action, &QAction::triggered, this, [this, id, themeGroup]() {
            QSettings settings;
            const QString previous =
                    settings.value(QStringLiteral("qAnyLabeling/theme"),
                                   annotationConfig::value("theme"))
                            .toString();
            if (previous == id) return;
            const bool dark =
                    palette().color(QPalette::Window).lightness() < 128;
            QDialog dialog(this);
            dialog.setObjectName(QStringLiteral("AnnotationThemeDialog"));
            dialog.setWindowTitle(tr("Theme"));
            dialog.setFixedWidth(360);
            dialog.setWindowFlag(Qt::WindowContextHelpButtonHint, false);
            dialog.setStyleSheet(chatStyle("workspace_dialog", dark));
            auto* layout = new QVBoxLayout(&dialog);
            layout->setContentsMargins(20, 20, 20, 20);
            layout->setSpacing(16);
            auto* label = new QLabel(
                    tr("The new theme will take effect after restarting the "
                       "application. Apply this setting now?"),
                    &dialog);
            label->setWordWrap(true);
            layout->addWidget(label);
            auto* buttons = new QHBoxLayout;
            buttons->setSpacing(8);
            buttons->addStretch();
            auto* cancel = new QPushButton(tr("Cancel"), &dialog);
            auto* ok = new QPushButton(tr("OK"), &dialog);
            cancel->setFixedWidth(100);
            ok->setFixedWidth(100);
            cancel->setStyleSheet(chatStyle("workspace_cancel_btn", dark));
            ok->setStyleSheet(chatStyle("workspace_ok_btn", dark));
            buttons->addWidget(cancel);
            buttons->addWidget(ok);
            layout->addLayout(buttons);
            connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
            connect(ok, &QPushButton::clicked, &dialog, &QDialog::accept);
            if (dialog.exec() == QDialog::Accepted) {
                settings.setValue(QStringLiteral("qAnyLabeling/theme"), id);
                auto* popup = findChild<AnnotationPopup*>(
                        QStringLiteral("AnnotationThemePopup"));
                if (!popup) {
                    popup = new AnnotationPopup(this, false);
                    popup->setObjectName(
                            QStringLiteral("AnnotationThemePopup"));
                }
                popup->showMessage(
                        tr("Please restart the application to apply changes."),
                        3000, true);
            } else {
                for (auto* item : themeGroup->actions())
                    if (item->objectName() ==
                        QStringLiteral("AnnotationTheme_") + previous)
                        item->setChecked(true);
            }
        });
    };
    addTheme(QStringLiteral("auto"), tr("Auto"));
    addTheme(QStringLiteral("light"), tr("Light"));
    addTheme(QStringLiteral("dark"), tr("Dark"));
    applyTheme(savedTheme);
    auto* languageGroup = new QActionGroup(this);
    languageGroup->setExclusive(true);
    const QString savedLanguage =
            QSettings()
                    .value(QStringLiteral("qAnyLabeling/language"),
                           annotationConfig::value("language"))
                    .toString();
    const auto addLanguage = [this, languageMenu, languageGroup, savedLanguage](
                                     const QString& id, const QString& title) {
        auto* action = languageMenu->addAction(title);
        action->setCheckable(true);
        action->setChecked(savedLanguage == id);
        languageGroup->addAction(action);
        const bool available =
                id == QStringLiteral("en_US") ||
                QFile::exists(QStringLiteral(":/qAnyLabeling/translations/"
                                             "qanylabeling_%1.qm")
                                      .arg(id));
        if (!available) {
            action->setEnabled(false);
            action->setToolTip(tr("TODO: add a C++ translation catalog"));
        }
        connect(action, &QAction::triggered, this, [this, id]() {
            QSettings settings;
            settings.setValue(QStringLiteral("qAnyLabeling/language"), id);
            m_status->setText(
                    tr("Language selected: %1 (restart the application for "
                       "full coverage)")
                            .arg(id));
            // The translation catalog is (re)loaded when the workspace is
            // next opened, so tell the user to close and reopen it.
            QMessageBox::information(
                    this, tr("Language"),
                    tr("Language changed to %1.\nClose and reopen the "
                       "X-AnyLabeling workspace to apply the new language.")
                            .arg(id));
        });
    };
    addLanguage(QStringLiteral("en_US"), tr("English"));
    addLanguage(QStringLiteral("zh_CN"), tr("简体中文"));
    addLanguage(QStringLiteral("ja_JP"), tr("日本語"));
    addLanguage(QStringLiteral("ko_KR"), tr("한국어"));
    auto* fileBar = new QToolBar(tr("Tools"), m_toolbarHost);
    fileBar->setObjectName(QStringLiteral("AnnotationToolbar"));
    fileBar->setOrientation(Qt::Horizontal);
    fileBar->setToolButtonStyle(Qt::ToolButtonIconOnly);
    fileBar->setIconSize(QSize(18, 18));
    // Upstream widgets/toolbar.py ToolBar: a 26px strip at scale 1.0; the
    // surrounding scroll area adds six pixels when its scrollbar is active.
    fileBar->setFixedHeight(m_toolbarHeight);
    fileBar->setSizePolicy(QSizePolicy::MinimumExpanding, QSizePolicy::Fixed);
    fileBar->setMovable(false);
    m_toolbarHostLayout->addWidget(fileBar);
    m_toolbarHostLayout->addStretch(1);
    QHash<QString, QAction*> toolbarActions;
    auto addCommand = [this, fileMenu, &registerShortcut, &toolbarActions](
                              const QString& text, const QString& icon,
                              const QKeySequence& key, const QString& sourceKey,
                              const std::function<void()>& callback) {
        QAction* action = new QAction(newIcon(icon), text, this);
        action->setShortcut(key);
        registerShortcut(action, sourceKey,
                         sourceKey == QStringLiteral("auto_run") ? tr("AI")
                                                                 : tr("File"));
        action->setProperty("qAnyToolbarId", sourceKey);
        connect(action, &QAction::triggered, this, callback);
        fileMenu->addAction(action);
        if (!sourceKey.isEmpty()) toolbarActions.insert(sourceKey, action);
        return action;
    };
    QAction* openImageAction = addCommand(
            tr("Open File"), QStringLiteral("file"),
            QKeySequence(Qt::CTRL | Qt::Key_I), QStringLiteral("open"),
            [this]() {
                const QString file = QFileDialog::getOpenFileName(
                        this, tr("Open image or annotation"), m_directory,
                        imageFilter() + tr(";;JSON files (*.json)"));
                if (!file.isEmpty()) openFile(file);
            });
    QAction* openVideo = addCommand(
            tr("Open Video"), QStringLiteral("file-video-camera"),
            QKeySequence(Qt::CTRL | Qt::Key_O), QStringLiteral("open_video"),
            [this]() { openVideoTracking(); });
    QAction* openDir = addCommand(tr("Open Dir"), QStringLiteral("open"),
                                  QKeySequence(Qt::CTRL | Qt::Key_U),
                                  QStringLiteral("open_dir"),
                                  [this]() { openDirectory(); });
    m_recentMenu = new QMenu(tr("Open Recent"), this);
    m_recentMenu->setObjectName(QStringLiteral("AnnotationRecentMenu"));
    m_recentMenu->setIcon(newIcon(QStringLiteral("rotate-ccw-clock")));
    connect(m_recentMenu, &QMenu::aboutToShow, this,
            &AnnotationWindow::updateRecentMenu);
    fileMenu->addMenu(m_recentMenu);
    updateRecentMenu();
    QAction* videoClassifier =
            addCommand(tr("Video Classifier"), QStringLiteral("clapperboard"),
                       QKeySequence(Qt::CTRL | Qt::Key_5),
                       QStringLiteral("open_video_classifier"), [this]() {
                           auto* dialog = new VideoAnnotationDialog(this);
                           dialog->setAttribute(Qt::WA_DeleteOnClose);
                           dialog->show();
                       });
    fileMenu->removeAction(videoClassifier);
    m_saveAction =
            addCommand(tr("Save"), QStringLiteral("save"), QKeySequence::Save,
                       QStringLiteral("save"), [this]() { saveDocument(); });
    m_saveAsAction = addCommand(tr("Save As"), QStringLiteral("save-as"),
                                QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_S),
                                QStringLiteral("save_as"),
                                [this]() { saveDocumentAs(); });
    QAction* saveAsAction = m_saveAsAction;
    m_autoRunAction =
            addCommand(tr("Auto Run"), QStringLiteral("auto-run"),
                       QKeySequence(Qt::CTRL | Qt::Key_B),
                       QStringLiteral("auto_run"), [this]() { runBatch(); });
    QAction* autoRunAction = m_autoRunAction;
    fileMenu->removeAction(autoRunAction);
    m_closeAction =
            addCommand(tr("Close"), QStringLiteral("cancel"),
                       QKeySequence(Qt::CTRL | Qt::Key_W),
                       QStringLiteral("close"), [this]() { closeImage(); });
    QAction* closeAction = m_closeAction;
    m_deleteLabelFileAction = addCommand(
            tr("Delete File"), QStringLiteral("delete"),
            QKeySequence(Qt::CTRL | Qt::Key_Delete),
            QStringLiteral("delete_file"), [this]() { deleteLabelFile(); });
    QAction* deleteLabelAction = m_deleteLabelFileAction;
    QAction* deleteImageAction =
            addCommand(tr("Delete Image File"), QStringLiteral("image-off"),
                       QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Delete),
                       QStringLiteral("delete_image_file"),
                       [this]() { deleteImageFile(); });
    QAction* previousAction = addCommand(
            tr("Prev Image"), QStringLiteral("prev"), QKeySequence(Qt::Key_A),
            QStringLiteral("open_prev"), [this]() {
                const int row = m_files->currentRow();
                if (row > 0) m_files->setCurrentRow(row - 1);
            });
    m_previousAction = previousAction;
    QAction* nextAction = addCommand(tr("Next Image"), QStringLiteral("next"),
                                     QKeySequence(Qt::Key_D),
                                     QStringLiteral("open_next"), [this]() {
                                         const int row = m_files->currentRow();
                                         if (row + 1 < m_files->count())
                                             m_files->setCurrentRow(row + 1);
                                     });
    m_nextAction = nextAction;
    // Fixed-step navigation (upstream image_jump_step, default 10).
    const int jumpStep = std::clamp(
            annotationConfig::jsonValue(QStringLiteral("image_jump_step"))
                    .toInt(10),
            1, 1000);
    QAction* jumpNextAction =
            addCommand(tr("Forward %1 Images").arg(jumpStep),
                       QStringLiteral("skip-next"), QKeySequence(),
                       QStringLiteral("jump_next_images"), [this, jumpStep]() {
                           const int row = m_files->currentRow();
                           m_files->setCurrentRow(std::min(m_files->count() - 1,
                                                           row + jumpStep));
                       });
    addCommand(tr("Back %1 Images").arg(jumpStep), QStringLiteral("skip-prev"),
               QKeySequence(), QStringLiteral("jump_prev_images"),
               [this, jumpStep]() {
                   const int row = m_files->currentRow();
                   m_files->setCurrentRow(std::max(0, row - jumpStep));
               });
    QAction* previousUncheckedAction =
            addCommand(tr("Prev Unchecked Image"), QStringLiteral("prev"),
                       QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_A),
                       QStringLiteral("open_prev_unchecked"), [this]() {
                           if (!confirmSave()) return;
                           const int row = m_files->currentRow();
                           for (int i = row - 1; i >= 0; --i) {
                               if (!m_files->item(i)->isHidden() &&
                                   !annotationReviewed(m_files->item(i))) {
                                   m_files->setCurrentRow(i);
                                   return;
                               }
                           }
                       });
    m_previousUncheckedAction = previousUncheckedAction;
    QAction* nextUncheckedAction =
            addCommand(tr("Next Unchecked Image"), QStringLiteral("next"),
                       QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_D),
                       QStringLiteral("open_next_unchecked"), [this]() {
                           if (!confirmSave()) return;
                           const int row = m_files->currentRow();
                           for (int i = row + 1; i < m_files->count(); ++i) {
                               if (!m_files->item(i)->isHidden() &&
                                   !annotationReviewed(m_files->item(i))) {
                                   m_files->setCurrentRow(i);
                                   return;
                               }
                           }
                       });
    m_nextUncheckedAction = nextUncheckedAction;
    QAction* toggleChecked =
            new QAction(QIcon(iconPath(QStringLiteral("checkmark.svg"))),
                        tr("Mark as Checked"), this);
    m_toggleCheckedAction = toggleChecked;
    toggleChecked->setCheckable(true);
    toggleChecked->setShortcut(QKeySequence(Qt::CTRL | Qt::ALT | Qt::Key_K));
    registerShortcut(toggleChecked, QStringLiteral("toggle_annotation_checked"),
                     tr("Edit"));
    connect(toggleChecked, &QAction::triggered, this,
            [this]() { setAnnotationChecked(true); });
    // The source exposes this through the window action/context set rather
    // than the File menu.  Register it on the workspace so the shortcut is
    // active whenever the annotation window owns focus.
    addAction(toggleChecked);
    m_clearCheckedAction = new QAction(tr("Clear Check State"), this);
    m_clearCheckedAction->setCheckable(true);
    m_clearCheckedAction->setShortcut(
            QKeySequence(Qt::CTRL | Qt::ALT | Qt::Key_U));
    registerShortcut(m_clearCheckedAction,
                     QStringLiteral("clear_annotation_checked"), tr("Edit"));
    connect(m_clearCheckedAction, &QAction::triggered, this,
            [this]() { setAnnotationChecked(false); });
    addAction(m_clearCheckedAction);
    m_failCheckedAction = new QAction(tr("Mark as Failed"), this);
    m_failCheckedAction->setCheckable(true);
    m_failCheckedAction->setShortcut(
            QKeySequence(Qt::CTRL | Qt::ALT | Qt::Key_J));
    registerShortcut(m_failCheckedAction,
                     QStringLiteral("fail_annotation_checked"), tr("Edit"));
    connect(m_failCheckedAction, &QAction::triggered, this,
            [this]() { setAnnotationChecked(QStringLiteral("failed")); });
    addAction(m_failCheckedAction);
    syncAnnotationChecked();
    QAction* navigator = viewMenu->addAction(tr("Navigator"));
    navigator->setIcon(newIcon(QStringLiteral("compass")));
    navigator->setCheckable(true);
    navigator->setShortcut(QKeySequence(Qt::Key_F9));
    registerShortcut(navigator, QStringLiteral("show_navigator"), tr("View"));
    connect(navigator, &QAction::toggled, m_navigatorDock,
            &QDockWidget::setVisible);
    connect(m_navigatorDock, &QDockWidget::visibilityChanged, navigator,
            &QAction::setChecked);
    m_tagsAction = viewMenu->addAction(tr("Image Tags"));
    m_tagsAction->setObjectName(QStringLiteral("toggleImageTags"));
    m_tagsAction->setIcon(newIcon(QStringLiteral("panel-down")));
    m_tagsAction->setCheckable(true);
    m_tagsAction->setChecked(true);
    m_tagsAction->setShortcut(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_T));
    registerShortcut(m_tagsAction, QStringLiteral("toggle_image_tags"),
                     tr("View"));
    connect(m_tagsAction, &QAction::toggled, this, [this](bool visible) {
        m_tagsVisibilityExplicit = true;
        m_tagsPanel->setVisible(visible);
        // Upstream label_widget.py L1955-1962 flips the panel glyph with the
        // checked state.
        m_tagsAction->setIcon(newIcon(visible ? QStringLiteral("panel-down")
                                              : QStringLiteral("panel-up")));
    });
    // The source exposes Compare View only through the File menu; adding it
    // to a second container would duplicate the entry and its shortcut.
    m_compareAction = new QAction(tr("Compare View"), this);
    m_compareAction->setIcon(newIcon(QStringLiteral("columns-2")));
    m_compareAction->setCheckable(true);
    m_compareAction->setShortcut(QKeySequence(Qt::CTRL | Qt::ALT | Qt::Key_C));
    registerShortcut(m_compareAction, QStringLiteral("toggle_compare_view"),
                     tr("View"));
    connect(m_compareAction, &QAction::triggered, this,
            &AnnotationWindow::toggleCompareView);

    QAction* fillDrawing = viewMenu->addAction(
            newIcon(QStringLiteral("palette")), tr("Fill Drawing Polygon"));
    fillDrawing->setCheckable(true);
    fillDrawing->setChecked(
            QSettings()
                    .value(QStringLiteral("qAnyLabeling/fillDrawing"), true)
                    .toBool());
    fillDrawing->setToolTip(tr("Fill polygon while drawing"));
    connect(fillDrawing, &QAction::toggled, this, [this](bool enabled) {
        m_canvas->setFillDrawing(enabled);
        QSettings().setValue(QStringLiteral("qAnyLabeling/fillDrawing"),
                             enabled);
    });
    m_canvas->setFillDrawing(fillDrawing->isChecked());

    // The source File menu has a stable, user-facing order that is separate
    // from the order in which QAction objects are created for the toolbar.
    // Rebuild the menu from the same actions so a shortcut still has one
    // owner while menu placement matches the upstream workspace.
    for (QAction* action : fileMenu->actions()) fileMenu->removeAction(action);
    fileMenu->addAction(openImageAction);
    fileMenu->addAction(nextAction);
    fileMenu->addAction(previousAction);
    fileMenu->addAction(nextUncheckedAction);
    fileMenu->addAction(previousUncheckedAction);
    fileMenu->addAction(openDir);
    auto* testDataMenu = new QMenu(tr("Use Test Data"), this);
    testDataMenu->setObjectName(QStringLiteral("AnnotationTestDataMenu"));
    const auto addTestData = [&](const QString& text, const char* objectName,
                                 TestDataTarget target) {
        QAction* action = testDataMenu->addAction(
                QIcon(iconPath(QStringLiteral("wand.svg"))), text, this,
                [this, target]() { useTestData(target); });
        action->setObjectName(QLatin1String(objectName));
        return action;
    };
    addTestData(tr("Current annotation task"), "AnnotationTestCurrentTask",
                TestDataTarget::CurrentTask);
    addTestData(tr("Choose an official task sample..."),
                "AnnotationTestChooseTask", TestDataTarget::ChooseTask);
    addTestData(tr("All image annotation modes"), "AnnotationTestImageModes",
                TestDataTarget::ImageModes);
    addTestData(tr("Point cloud (KITTI cuboids)"), "AnnotationTestPointCloud",
                TestDataTarget::PointCloud);
    addTestData(tr("Point cloud (semantic labels)"),
                "AnnotationTestPointCloudSegmentation",
                TestDataTarget::PointCloudSegmentation);
    addTestData(tr("Video tracking demo"), "AnnotationTestVideoTracking",
                TestDataTarget::VideoTracking);
    addTestData(tr("Video classification (unlabeled input)"),
                "AnnotationTestVideoClassification",
                TestDataTarget::VideoClassification);
    addTestData(tr("Compare view (infrared pair)"), "AnnotationTestCompareView",
                TestDataTarget::CompareView);
    m_testDataAction = testDataMenu->menuAction();
    m_testDataAction->setObjectName(QStringLiteral("AnnotationUseTestData"));
    m_testDataAction->setIcon(QIcon(iconPath(QStringLiteral("wand.svg"))));
    m_testDataAction->setToolTip(
            tr("Load the official sample for the visible AI model task, or the "
               "current drawing tool when the AI panel is hidden. The shared "
               "bundle is cached once and reused offline."));
    fileMenu->addMenu(testDataMenu);
    // Keep samples visible outside configuration and toolbar scrolls.
    m_testDataButton = ecvAICoreUi::makeSampleDataBtn(this);
    m_testDataButton->setObjectName(
            QStringLiteral("AnnotationUseTestDataButton"));
    m_testDataButton->setText(tr("Use test data"));
    m_testDataButton->setToolTip(m_testDataAction->toolTip());
    statusBar()->addPermanentWidget(m_testDataButton);
    connect(m_testDataButton, &QPushButton::clicked, this,
            [this]() { useTestData(TestDataTarget::CurrentTask); });
    fileMenu->addAction(openVideo);
    fileMenu->addAction(m_compareAction);
    fileMenu->addMenu(m_recentMenu);
    fileMenu->addAction(m_saveAction);
    fileMenu->addAction(saveAsAction);

    QAction* saveAutomatically = fileMenu->addAction(tr("Save Automatically"));
    saveAutomatically->setCheckable(true);
    saveAutomatically->setChecked(m_autoSave);
    saveAutomatically->setToolTip(tr("Save annotations after each edit"));
    connect(saveAutomatically, &QAction::toggled, this, [this](bool enabled) {
        m_autoSave = enabled;
        QSettings().setValue(QStringLiteral("qAnyLabeling/autoSave"), enabled);
        if (enabled && m_dirty) saveDocument();
    });

    QAction* changeOutputDirectory = fileMenu->addAction(
            newIcon(QStringLiteral("open")), tr("Change Output Dir"), this,
            &AnnotationWindow::changeOutputDir);
    changeOutputDirectory->setObjectName(
            QStringLiteral("AnnotationChangeOutputDirectory"));
    registerShortcut(changeOutputDirectory, QStringLiteral("save_to"),
                     tr("File"));
    changeOutputDirectory->setToolTip(
            tr("Change where annotations are loaded/saved"));

    QAction* saveWithImageData =
            fileMenu->addAction(tr("Save With Image Data"));
    saveWithImageData->setCheckable(true);
    saveWithImageData->setChecked(m_saveWithImageData);
    saveWithImageData->setToolTip(
            tr("Embed the current image as PNG data in the JSON sidecar"));
    connect(saveWithImageData, &QAction::toggled, this, [this](bool enabled) {
        m_saveWithImageData = enabled;
        QSettings().setValue(QStringLiteral("qAnyLabeling/storeData"), enabled);
        if (m_dirty && !m_imagePath.isEmpty()) saveDocument();
    });
    fileMenu->addAction(closeAction);
    fileMenu->addAction(deleteLabelAction);
    fileMenu->addAction(deleteImageAction);
    fileMenu->addSeparator();

    // The source keeps the Auto Labeling action in the left toolbar only.
    QAction* autoLabelPanel = new QAction(tr("Auto Labeling"), this);
    autoLabelPanel->setIcon(newIcon(QStringLiteral("brain")));
    autoLabelPanel->setCheckable(true);
    autoLabelPanel->setChecked(m_modelPanel && m_modelPanel->isVisible());
    autoLabelPanel->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_A));
    registerShortcut(autoLabelPanel, QStringLiteral("auto_label"), tr("AI"));
    connect(autoLabelPanel, &QAction::toggled, m_modelPanel,
            &QWidget::setVisible);
    connect(autoLabelPanel, &QAction::toggled, this,
            [this](bool) { updateActionState(); });
    toolbarActions.insert(QStringLiteral("auto_label"), autoLabelPanel);
    m_zoomOriginalAction = viewMenu->addAction(tr("Original Size"));
    QAction* zoomOriginal = m_zoomOriginalAction;
    zoomOriginal->setIcon(newIcon(QStringLiteral("scan-search")));
    zoomOriginal->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_Equal));
    registerShortcut(zoomOriginal, QStringLiteral("zoom_to_original"),
                     tr("View"));
    connect(zoomOriginal, &QAction::triggered, m_canvas,
            &AnnotationCanvas::zoomOriginal);
    toolbarActions.insert(QStringLiteral("zoom_original"), zoomOriginal);
    m_fitWidthAction = viewMenu->addAction(tr("Fit Width"));
    QAction* fitWidth = m_fitWidthAction;
    fitWidth->setIcon(newIcon(QStringLiteral("fit-width")));
    fitWidth->setShortcut(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_F));
    registerShortcut(fitWidth, QStringLiteral("fit_width"), tr("View"));
    connect(fitWidth, &QAction::triggered, m_canvas,
            &AnnotationCanvas::fitWidth);
    toolbarActions.insert(QStringLiteral("fit_width"), fitWidth);

    // X-AnyLabeling uses a compact, buttonless percentage spin box but does
    // not ride it on the toolbar. Keep the same interaction inside a View >
    // Zoom submenu; Zoom In/Out/Original Size stay as direct View entries to
    // preserve the source menu order.
    auto* zoomMenu = new QMenu(tr("Zoom"), viewMenu);
    m_zoomWidget = new QSpinBox(zoomMenu);
    m_zoomWidget->setObjectName(QStringLiteral("AnnotationZoomWidget"));
    m_zoomWidget->setButtonSymbols(QAbstractSpinBox::NoButtons);
    // Source ZoomWidget setRange(10, 1000): the spin box is the absolute
    // scale in percent.
    m_zoomWidget->setRange(10, 1000);
    m_zoomWidget->setValue(100);
    m_zoomWidget->setSuffix(QStringLiteral("%"));
    m_zoomWidget->setAlignment(Qt::AlignCenter);
    QFont zoomFont = m_zoomWidget->font();
    zoomFont.setPointSize(9);
    m_zoomWidget->setFont(zoomFont);
    m_zoomWidget->setToolTip(tr("Zoom Level"));
    m_zoomWidget->setStatusTip(m_zoomWidget->toolTip());
    m_zoomWidget->setStyleSheet(
            QStringLiteral("QSpinBox { background: transparent; border: none; "
                           "padding: 0; min-height: 0; }"));
    m_zoomWidget->setFixedWidth(40);
    m_zoomWidget->setEnabled(!m_image.isNull());
    auto* zoomWidgetAction = new QWidgetAction(zoomMenu);
    zoomWidgetAction->setObjectName(QStringLiteral("AnnotationZoomAction"));
    zoomWidgetAction->setDefaultWidget(m_zoomWidget);
    zoomMenu->addAction(zoomWidgetAction);
    connect(m_zoomWidget, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [this](int value) {
                if (m_canvas) m_canvas->setZoomFactor(value / 100.0);
            });
    connect(m_canvas, &AnnotationCanvas::viewChanged, this, [this]() {
        if (!m_zoomWidget || !m_canvas) return;
        const QSignalBlocker blocker(m_zoomWidget);
        m_zoomWidget->setValue(qRound(m_canvas->zoomFactor() * 100.0));
        // Source: a manual zoom (wheel, spin box, zoom_in/out, original
        // size) unchecks both fit actions.
        const bool fitWindow =
                m_canvas->zoomMode() == AnnotationCanvas::ZoomMode::FitWindow;
        const bool fitWidth =
                m_canvas->zoomMode() == AnnotationCanvas::ZoomMode::FitWidth;
        if (m_fitWindowAction) m_fitWindowAction->setChecked(fitWindow);
        if (m_fitWidthAction) m_fitWidthAction->setChecked(fitWidth);
    });
    viewMenu->addSeparator();
    m_keepBrightnessAction =
            viewMenu->addAction(tr("Keep Previous Brightness"));
    m_keepBrightnessAction->setCheckable(true);
    m_keepBrightnessAction->setChecked(m_keepPreviousBrightness);
    connect(m_keepBrightnessAction, &QAction::toggled, this,
            [this](bool enabled) {
                m_keepPreviousBrightness = enabled;
                QSettings settings;
                settings.setValue(
                        QStringLiteral("qAnyLabeling/keepPreviousBrightness"),
                        enabled);
            });
    m_brightnessPin->setChecked(m_keepBrightnessAction->isChecked());
    connect(m_brightnessPin, &QToolButton::clicked, m_keepBrightnessAction,
            &QAction::trigger);
    connect(m_keepBrightnessAction, &QAction::toggled, m_brightnessPin,
            &QToolButton::setChecked);
    m_keepContrastAction = viewMenu->addAction(tr("Keep Previous Contrast"));
    m_keepContrastAction->setCheckable(true);
    m_keepContrastAction->setChecked(m_keepPreviousContrast);
    connect(m_keepContrastAction, &QAction::toggled, this,
            [this](bool enabled) {
                m_keepPreviousContrast = enabled;
                QSettings settings;
                settings.setValue(
                        QStringLiteral("qAnyLabeling/keepPreviousContrast"),
                        enabled);
            });
    m_contrastPin->setChecked(m_keepContrastAction->isChecked());
    connect(m_contrastPin, &QToolButton::clicked, m_keepContrastAction,
            &QAction::trigger);
    connect(m_keepContrastAction, &QAction::toggled, m_contrastPin,
            &QToolButton::setChecked);
    QAction* keepPreviousScale = viewMenu->addAction(tr("Keep Previous Scale"));
    keepPreviousScale->setCheckable(true);
    keepPreviousScale->setChecked(m_keepPreviousScale);
    keepPreviousScale->setToolTip(tr("Keep previous zoom scale"));
    connect(keepPreviousScale, &QAction::toggled, this, [this](bool enabled) {
        m_keepPreviousScale = enabled;
        QSettings().setValue(QStringLiteral("qAnyLabeling/keepPreviousScale"),
                             enabled);
    });
    QAction* toggleKeepPrevious =
            viewMenu->addAction(tr("Toggle keep previous image adjustments"));
    toggleKeepPrevious->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_P));
    registerShortcut(toggleKeepPrevious,
                     QStringLiteral("toggle_keep_prev_mode"), tr("View"));
    connect(toggleKeepPrevious, &QAction::triggered, this, [this]() {
        const bool keep = !(m_keepBrightnessAction->isChecked() &&
                            m_keepContrastAction->isChecked());
        m_keepBrightnessAction->setChecked(keep);
        m_keepContrastAction->setChecked(keep);
    });
    m_autoUseLastLabelAction = viewMenu->addAction(tr("Auto use last label"));
    m_autoUseLastLabelAction->setCheckable(true);
    m_autoUseLastLabelAction->setChecked(m_autoUseLastLabel);
    m_autoUseLastLabelAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_Y));
    registerShortcut(m_autoUseLastLabelAction,
                     QStringLiteral("toggle_auto_use_last_label"), tr("View"));
    connect(m_autoUseLastLabelAction, &QAction::toggled, this,
            [this](bool enabled) {
                m_autoUseLastLabel = enabled;
                QSettings settings;
                settings.setValue(
                        QStringLiteral("qAnyLabeling/autoUseLastLabel"),
                        enabled);
            });
    m_showShapesAction = viewMenu->addAction(tr("Show Shapes"));
    m_showShapesAction->setCheckable(true);
    {
        QSettings settings;
        m_showShapesAction->setChecked(
                settings.value(QStringLiteral("qAnyLabeling/showShapes"),
                               annotationConfig::value("show_shapes"))
                        .toBool());
    }
    m_showShapesAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_H));
    registerShortcut(m_showShapesAction,
                     QStringLiteral("toggle_visibility_shapes"), tr("View"));
    connect(m_showShapesAction, &QAction::toggled, this, [this](bool visible) {
        m_canvas->setShowShapes(visible);
        QSettings settings;
        settings.setValue(QStringLiteral("qAnyLabeling/showShapes"), visible);
    });
    m_showMasksAction = viewMenu->addAction(tr("Show Masks"));
    m_showMasksAction->setIcon(newIcon(QStringLiteral("layers")));
    m_showMasksAction->setCheckable(true);
    {
        QSettings settings;
        m_showMasksAction->setChecked(
                settings.value(QStringLiteral("qAnyLabeling/showMasks"),
                               annotationConfig::value("show_masks"))
                        .toBool());
    }
    m_showMasksAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_M));
    registerShortcut(m_showMasksAction, QStringLiteral("show_masks"),
                     tr("View"));
    connect(m_showMasksAction, &QAction::toggled, this, [this](bool visible) {
        m_canvas->setShowMasks(visible);
        QSettings settings;
        settings.setValue(QStringLiteral("qAnyLabeling/showMasks"), visible);
    });
    m_showLabelsAction = viewMenu->addAction(tr("Show Labels"));
    m_showLabelsAction->setIcon(newIcon(QStringLiteral("tag")));
    m_showLabelsAction->setCheckable(true);
    {
        QSettings settings;
        m_showLabelsAction->setChecked(
                settings.value(QStringLiteral("qAnyLabeling/showLabels"),
                               annotationConfig::value("show_labels"))
                        .toBool());
    }
    m_showLabelsAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_L));
    registerShortcut(m_showLabelsAction, QStringLiteral("show_labels"),
                     tr("View"));
    connect(m_showLabelsAction, &QAction::toggled, this, [this](bool visible) {
        m_canvas->setShowLabels(visible);
        QSettings settings;
        settings.setValue(QStringLiteral("qAnyLabeling/showLabels"), visible);
    });
    m_canvas->setShowShapes(m_showShapesAction->isChecked());
    m_canvas->setShowMasks(m_showMasksAction->isChecked());
    m_canvas->setShowLabels(m_showLabelsAction->isChecked());
    const auto addDisplayAction =
            [this, viewMenu](const QString& label, const QString& setting,
                             bool defaultValue,
                             void (AnnotationCanvas::*setter)(bool)) {
                QAction* action = viewMenu->addAction(label);
                action->setCheckable(true);
                const QString key = QStringLiteral("qAnyLabeling/") + setting;
                action->setChecked(
                        QSettings().value(key, defaultValue).toBool());
                (m_canvas->*setter)(action->isChecked());
                connect(action, &QAction::toggled, this,
                        [this, key, setter](bool visible) {
                            (m_canvas->*setter)(visible);
                            QSettings().setValue(key, visible);
                        });
                return action;
            };
    m_showScoresAction =
            addDisplayAction(tr("Show Scores"), QStringLiteral("showScores"),
                             annotationConfig::value("show_scores").toBool(),
                             &AnnotationCanvas::setShowScores);
    m_showScoresAction->setIcon(newIcon(QStringLiteral("badge-percent")));
    m_showGroupsAction =
            addDisplayAction(tr("Show Groups"), QStringLiteral("showGroups"),
                             annotationConfig::value("show_groups").toBool(),
                             &AnnotationCanvas::setShowGroups);
    m_showGroupsAction->setIcon(newIcon(QStringLiteral("tags")));
    m_showTextsAction =
            addDisplayAction(tr("Show Texts"), QStringLiteral("showTexts"),
                             annotationConfig::value("show_texts").toBool(),
                             &AnnotationCanvas::setShowTexts);
    m_showTextsAction->setIcon(newIcon(QStringLiteral("scan-text")));
    m_showTextsAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_T));
    registerShortcut(m_showTextsAction, QStringLiteral("show_texts"),
                     tr("View"));
    m_showAttributesAction = addDisplayAction(
            tr("Show Attributes"), QStringLiteral("showAttributes"),
            annotationConfig::value("show_attributes").toBool(),
            &AnnotationCanvas::setShowAttributes);
    m_showAttributesAction->setIcon(newIcon(QStringLiteral("list-checks")));
    m_showAttributesAction->setShortcut(
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_L));
    registerShortcut(m_showAttributesAction, QStringLiteral("show_attributes"),
                     tr("View"));
    m_showDegreesAction =
            addDisplayAction(tr("Show Degress"), QStringLiteral("showDegrees"),
                             annotationConfig::value("show_degrees").toBool(),
                             &AnnotationCanvas::setShowDegrees);
    m_showDegreesAction->setIcon(newIcon(QStringLiteral("ruler")));
    m_showLinkingAction = addDisplayAction(
            tr("Show KIE Linking"), QStringLiteral("showLinking"),
            annotationConfig::value("show_linking").toBool(),
            &AnnotationCanvas::setShowLinking);
    m_showLinkingAction->setIcon(newIcon(QStringLiteral("link")));
    m_showLinkingAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_K));
    registerShortcut(m_showLinkingAction, QStringLiteral("show_linking"),
                     tr("View"));
    m_settingsAction = viewMenu->addAction(tr("Settings"));
    m_settingsAction->setIcon(newIcon(QStringLiteral("settings")));
    m_settingsAction->setObjectName(QStringLiteral("AnnotationSettings"));
    m_settingsAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_0));
    registerShortcut(m_settingsAction, QStringLiteral("open_settings"),
                     tr("Dialog"));
    connect(m_settingsAction, &QAction::triggered, this,
            &AnnotationWindow::openSettings);

    QMenu* importMenu = menuBar()->addMenu(tr("Upload"));
    QAction* imageFlags = importMenu->addAction(
            tr("Image Flags"), this, &AnnotationWindow::importImageFlags);
    imageFlags->setObjectName(QStringLiteral("AnnotationImportImageFlags"));
    imageFlags->setToolTip(tr("Upload Custom Image Flags File"));
    QAction* labelFlagsUpload = importMenu->addAction(
            tr("Label Flags"), this, &AnnotationWindow::uploadLabelFlags);
    labelFlagsUpload->setObjectName(
            QStringLiteral("AnnotationUploadLabelFlags"));
    labelFlagsUpload->setToolTip(tr("Upload Custom Label Flags File"));
    QAction* attributesUpload = importMenu->addAction(
            tr("Attributes"), this, &AnnotationWindow::uploadShapeAttributes);
    attributesUpload->setObjectName(
            QStringLiteral("AnnotationUploadAttributes"));
    attributesUpload->setToolTip(tr("Upload Custom Attributes File"));
    QAction* labelClassesUpload = importMenu->addAction(
            tr("Label Classes"), this, &AnnotationWindow::uploadLabelClasses);
    labelClassesUpload->setObjectName(
            QStringLiteral("AnnotationUploadLabelClasses"));
    labelClassesUpload->setToolTip(tr("Upload Custom Label Classes File"));
    importMenu->addSeparator();
    importMenu->addAction(tr("YOLO HBB"), this,
                          [this]() { importYoloLabels(YoloFormat::Boxes); });
    importMenu->addAction(tr("YOLO OBB"), this, [this]() {
        importYoloLabels(YoloFormat::OrientedBoxes);
    });
    importMenu->addAction(tr("YOLO Seg"), this,
                          [this]() { importYoloLabels(YoloFormat::Segments); });
    importMenu->addAction(tr("YOLO Pose"), this,
                          [this]() { importYoloLabels(YoloFormat::Pose); });
    importMenu->addSeparator();
    importMenu->addAction(tr("VOC Detection"), this,
                          [this]() { importVocDota(true); });
    importMenu->addAction(tr("VOC Segmentation"), this,
                          [this]() { importVocDota(true, true); });
    importMenu->addSeparator();
    importMenu->addAction(tr("COCO Detection"), this,
                          [this]() { importCocoLabels(CocoFormat::Boxes); });
    importMenu->addAction(tr("COCO Segmentation"), this,
                          [this]() { importCocoLabels(CocoFormat::Segments); });
    importMenu->addAction(tr("COCO Keypoints"), this,
                          [this]() { importCocoLabels(CocoFormat::Pose); });
    importMenu->addSeparator();
    importMenu->addAction(tr("DOTA"), this, [this]() { importVocDota(false); });
    importMenu->addAction(tr("MASK"), this, &AnnotationWindow::importMasks);
    importMenu->addAction(tr("MOT"), this, &AnnotationWindow::importMotLabels);
    importMenu->addAction(tr("ODVG"), this,
                          &AnnotationWindow::importOdvgLabels);
    QAction* mmgd = importMenu->addAction(tr("MM-Grounding-DINO"), this,
                                          &AnnotationWindow::importMmgdLabels);
    mmgd->setObjectName(QStringLiteral("AnnotationImportMmgd"));
    mmgd->setToolTip(tr("Upload MM-Grounding-DINO annotations"));
    importMenu->addSeparator();
    importMenu->addAction(tr("PPOCR Rec"), this,
                          [this]() { importPpocrLabels(PpocrMode::Rec); });
    importMenu->addAction(tr("PPOCR KIE"), this,
                          [this]() { importPpocrLabels(PpocrMode::Kie); });
    importMenu->addSeparator();
    importMenu->addAction(tr("VLM-R1 OVD"), this,
                          &AnnotationWindow::importVlmLabels);
    importMenu->addSeparator();
    importMenu->addAction(tr("SAM3 tracking archive"), this,
                          &AnnotationWindow::importSam3Archive);
    importMenu->addAction(tr("Open SAM3 archive workspace"), this,
                          &AnnotationWindow::openSam3ArchiveWorkspace);
    QMenu* exportMenu = menuBar()->addMenu(tr("Export"));
    exportMenu->addAction(tr("YOLO HBB"), this,
                          [this]() { exportYolo(YoloFormat::Boxes); });
    exportMenu->addAction(tr("YOLO OBB"), this,
                          [this]() { exportYolo(YoloFormat::OrientedBoxes); });
    exportMenu->addAction(tr("YOLO Seg"), this,
                          [this]() { exportYolo(YoloFormat::Segments); });
    exportMenu->addAction(tr("YOLO Pose"), this,
                          [this]() { exportYolo(YoloFormat::Pose); });
    exportMenu->addSeparator();
    exportMenu->addAction(tr("VOC Detection"), this,
                          [this]() { exportVocDota(true); });
    exportMenu->addAction(tr("VOC Segmentation"), this,
                          [this]() { exportVocDota(true, true); });
    exportMenu->addSeparator();
    exportMenu->addAction(tr("COCO Detection"), this,
                          [this]() { exportCoco(false); });
    exportMenu->addAction(tr("COCO Segmentation"), this,
                          [this]() { exportCoco(true); });
    exportMenu->addAction(tr("COCO Keypoints"), this,
                          [this]() { exportCoco(false, true); });
    exportMenu->addSeparator();
    exportMenu->addAction(tr("DOTA"), this, [this]() { exportVocDota(false); });
    exportMenu->addAction(tr("MASK"), this, &AnnotationWindow::exportMasks);
    exportMenu->addAction(tr("ODVG"), this, &AnnotationWindow::exportOdvg);
    exportMenu->addSeparator();
    exportMenu->addAction(tr("MOT"), this, [this]() { exportMot(); });
    exportMenu->addAction(tr("MOTS"), this, [this]() { exportMot(true); });
    exportMenu->addSeparator();
    exportMenu->addAction(tr("PPOCR Rec"), this,
                          [this]() { exportPpocr(PpocrMode::Rec); });
    exportMenu->addAction(tr("PPOCR KIE"), this,
                          [this]() { exportPpocr(PpocrMode::Kie); });
    exportMenu->addSeparator();
    exportMenu->addAction(tr("VLM-R1 OVD"), this, &AnnotationWindow::exportVlm);
    // Upstream gives every Upload/Export entry the same "tag" glyph
    // (label_widget.py upload_export_icon). Render one icon per action:
    // sharing a single SVG-rendered QIcon across all entries corrupted the
    // heap at process teardown in the plugin test harness.
    for (QMenu* menu : {importMenu, exportMenu})
        for (QAction* action : menu->actions())
            if (!action->isSeparator())
                action->setIcon(newIcon(QStringLiteral("tag")));

    // Preserve the upstream top-level order.
    QMenu* toolMenu = menuBar()->addMenu(tr("Tool"));
    // Upstream places the AI/annotation workflow launchers under a dedicated
    // Workflow menu between Tool and Train (label_widget.py menus.workflow).
    QMenu* workflowMenu = menuBar()->addMenu(tr("Workflow"));
    workflowMenu->setObjectName(QStringLiteral("AnnotationWorkflowMenu"));
    QMenu* trainMenu = menuBar()->addMenu(tr("Train"));
    QMenu* helpMenu = menuBar()->addMenu(tr("Help"));
    auto* cropAction = new QAction(tr("Save Cropped Image"), this);
    cropAction->setIcon(newIcon(QStringLiteral("crop")));
    connect(cropAction, &QAction::triggered, this,
            &AnnotationWindow::saveCroppedImage);
    cropAction->setToolTip(tr("Export one crop per visible closed shape"));
    auto* visualizationAction =
            new QAction(tr("Save Visualization Image"), this);
    visualizationAction->setIcon(newIcon(QStringLiteral("image-down")));
    connect(visualizationAction, &QAction::triggered, this,
            &AnnotationWindow::saveVisualizationImage);
    visualizationAction->setToolTip(
            tr("Export the current image with annotation overlays"));
    auto* visualizationVideoAction =
            new QAction(tr("Save Visualization Video"), this);
    visualizationVideoAction->setIcon(newIcon(QStringLiteral("video")));
    visualizationVideoAction->setObjectName(
            QStringLiteral("AnnotationVisualizationVideoAction"));
    const bool visualizationVideoAvailable =
#ifdef HAS_OPENCV_FACE_CAPTURE
            true;
#else
            !QStandardPaths::findExecutable(QStringLiteral("ffmpeg")).isEmpty();
#endif
    visualizationVideoAction->setEnabled(visualizationVideoAvailable);
    if (!visualizationVideoAvailable)
        visualizationVideoAction->setToolTip(
                tr("An MP4 encoder is required to save visualization video"));
    connect(visualizationVideoAction, &QAction::triggered, this,
            &AnnotationWindow::saveVisualizationVideo);
    auto* trainAction = trainMenu->addAction(tr("Ultralytics"));
    trainAction->setIcon(newIcon(QStringLiteral("cpu-ai")));
    trainAction->setToolTip(tr("Open the Ultralytics training platform"));
    connect(trainAction, &QAction::triggered, this, [this]() {
        // A running task keeps the dialog hidden rather than destroyed;
        // reopening restores that instance instead of starting a new one.
        auto* dialog = findChild<UltralyticsTrainDialog*>();
        if (!dialog) {
            dialog = new UltralyticsTrainDialog(this);
            dialog->show();
        } else {
            dialog->show();
            dialog->raise();
            dialog->activateWindow();
        }
    });
    auto* documentation = helpMenu->addAction(tr("Documentation"));
    documentation->setIcon(newIcon(QStringLiteral("book-open")));
    connect(documentation, &QAction::triggered, this, []() {
        QDesktopServices::openUrl(QUrl(QStringLiteral(
                "https://github.com/Asher-1/X-AnyLabeling-GGML")));
    });
    auto* sponsor = helpMenu->addAction(tr("Sponsor"));
    sponsor->setIcon(newIcon(QStringLiteral("heart-handshake")));
    connect(sponsor, &QAction::triggered, this, []() {
        QDesktopServices::openUrl(QUrl(QStringLiteral(
                "https://github.com/Asher-1/X-AnyLabeling-GGML")));
    });
    auto* about = helpMenu->addAction(tr("About"));
    about->setIcon(newIcon(QStringLiteral("info")));
    connect(about, &QAction::triggered, this, [this]() {
        QMessageBox::about(this, tr("About X-AnyLabeling"),
                           tr("qAnyLabeling\nC++/Qt adapter for ACloudViewer\n"
                              "Powered by AICore GGML tasks."));
    });

    m_undoAction = editMenu->addAction(
            newIcon(QStringLiteral("undo")), tr("Undo"), this,
            &AnnotationWindow::undo, QKeySequence::Undo);
    registerShortcut(m_undoAction, QStringLiteral("undo"), tr("Shape"));
    toolbarActions.insert(QStringLiteral("undo"), m_undoAction);
    m_redoAction = editMenu->addAction(
            QIcon(iconPath(QStringLiteral("redo.svg"))), tr("Redo"), this,
            &AnnotationWindow::redo, QKeySequence::Redo);
    // Keep Ctrl+Y for Auto use last label; redo has its own unambiguous key.
    m_redoAction->setShortcut(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Z));
    registerShortcut(m_redoAction, QStringLiteral("redo"), tr("Shape"));
    QAction* deleteAction = editMenu->addAction(
            newIcon(QStringLiteral("cancel")), tr("Delete object"), m_canvas,
            &AnnotationCanvas::deleteSelected, QKeySequence::Delete);
    registerShortcut(deleteAction, QStringLiteral("delete_polygon"),
                     tr("Shape"));
    toolbarActions.insert(QStringLiteral("delete_polygon"), deleteAction);
    m_deletePolygonAction = deleteAction;
    deleteAction->setEnabled(false);
    QAction* copy = editMenu->addAction(
            newIcon(QStringLiteral("copy")), tr("Copy objects"), this,
            &AnnotationWindow::copyShapes, QKeySequence::Copy);
    registerShortcut(copy, QStringLiteral("copy_polygon"), tr("Shape"));
    QAction* paste = editMenu->addAction(
            newIcon(QStringLiteral("clipboard-paste")), tr("Paste objects"),
            this, &AnnotationWindow::pasteShapes, QKeySequence::Paste);
    registerShortcut(paste, QStringLiteral("paste_polygon"), tr("Shape"));
    m_pasteAction = paste;
    paste->setEnabled(false);
    QAction* editLabel = editMenu->addAction(
            newIcon(QStringLiteral("edit")), tr("Edit label"), this,
            &AnnotationWindow::editSelectedLabel,
            QKeySequence(Qt::CTRL | Qt::Key_E));
    registerShortcut(editLabel, QStringLiteral("edit_label"), tr("Dialog"));
    QAction* labelManager = editMenu->addAction(
            newIcon(QStringLiteral("edit")), tr("Label Manager"), this,
            &AnnotationWindow::editLabels, QKeySequence(Qt::ALT | Qt::Key_L));
    labelManager->setObjectName(QStringLiteral("AnnotationLabelManager"));
    registerShortcut(labelManager, QStringLiteral("edit_labels"), tr("Dialog"));
    QAction* duplicate = editMenu->addAction(
            newIcon(QStringLiteral("copy-plus")), tr("Duplicate objects"), this,
            [this]() {
                copyShapes();
                pasteShapes();
            },
            QKeySequence(Qt::CTRL | Qt::Key_D));
    registerShortcut(duplicate, QStringLiteral("duplicate_polygon"),
                     tr("Shape"));
    // Source Edit-menu entries: copy the selected shape's coordinates and
    // toggle using the system clipboard for shape copy/paste.
    m_copyCoordinatesAction = editMenu->addAction(
            newIcon(QStringLiteral("map-pin")), tr("Copy Coordinates"), this,
            &AnnotationWindow::copyShapeCoordinates);
    m_copyCoordinatesAction->setObjectName(
            QStringLiteral("AnnotationCopyCoordinates"));
    registerShortcut(m_copyCoordinatesAction,
                     QStringLiteral("copy_coordinates"), tr("Shape"));
    m_copyCoordinatesAction->setEnabled(false);
    m_canvas->addAction(m_copyCoordinatesAction);
    m_objects->addAction(m_copyCoordinatesAction);
    m_useSystemClipboardAction =
            editMenu->addAction(tr("Use System Clipboard"));
    m_useSystemClipboardAction->setCheckable(true);
    m_useSystemClipboardAction->setChecked(m_systemClipboard);
    registerShortcut(m_useSystemClipboardAction,
                     QStringLiteral("use_system_clipboard"), tr("Shape"));
    connect(m_useSystemClipboardAction, &QAction::toggled, this,
            [this](bool enabled) {
                m_systemClipboard = enabled;
                QSettings().setValue(
                        QStringLiteral("qAnyLabeling/systemClipboard"),
                        enabled);
                if (m_pasteAction)
                    m_pasteAction->setEnabled(
                            !m_imagePath.isEmpty() &&
                            (m_systemClipboard ||
                             !m_internalShapeClipboard.isEmpty()));
            });
    editMenu->addSeparator();
    auto setSelectedVisibility = [this](bool visible) {
        const QSet<int> selected = m_canvas->selectedIndices();
        if (selected.isEmpty()) return;
        QVector<AnnotationShape> shapes = m_canvas->shapes();
        bool changed = false;
        for (int row : selected) {
            if (row < 0 || row >= shapes.size() ||
                shapes[row].visible == visible)
                continue;
            shapes[row].visible = visible;
            changed = true;
        }
        if (!changed) return;
        snapshot();
        m_canvas->setShapes(shapes);
        m_canvas->setSelectedShapes(selected.values().toVector());
        updateObjects();
        setDirty(true);
    };
    QAction* hideSelected = editMenu->addAction(
            newIcon(QStringLiteral("eye-off")), tr("Hide selected polygons"),
            [setSelectedVisibility]() { setSelectedVisibility(false); },
            QKeySequence(Qt::Key_S));
    QAction* showHidden = editMenu->addAction(
            newIcon(QStringLiteral("eye")), tr("Show hidden polygons"),
            [this]() {
                QVector<AnnotationShape> shapes = m_canvas->shapes();
                bool changed = false;
                for (AnnotationShape& shape : shapes) {
                    if (!shape.visible) {
                        shape.visible = true;
                        changed = true;
                    }
                }
                if (!changed) return;
                const QVector<int> selected =
                        m_canvas->selectedIndices().values().toVector();
                snapshot();
                m_canvas->setShapes(shapes);
                m_canvas->setSelectedShapes(selected);
                updateObjects();
                setDirty(true);
            },
            QKeySequence(Qt::Key_W));
    registerShortcut(hideSelected, QStringLiteral("hide_selected_polygons"),
                     tr("Shape"));
    registerShortcut(showHidden, QStringLiteral("show_hidden_polygons"),
                     tr("Shape"));
    toolbarActions.insert(QStringLiteral("hide_selected_polygons"),
                          hideSelected);
    toolbarActions.insert(QStringLiteral("show_hidden_polygons"), showHidden);
    // ACloudViewer extension: one-click local VLM captioning. The request
    // runs on the LocalChatEngine worker thread; only the result lands on
    // the GUI thread, and the busy client keeps the action disabled.
    m_vlmDescribeAction = editMenu->addAction(newIcon(QStringLiteral("brain")),
                                              tr("AI Describe"), this,
                                              [this]() { runVlmDescribe(); });
    m_vlmDescribeAction->setToolTip(
            tr("Describe the current image with the local vision model and "
               "store the caption"));
    m_vlmDescribeAction->setProperty("qAnyToolbarId",
                                     QStringLiteral("ai_describe"));
    toolbarActions.insert(QStringLiteral("ai_describe"), m_vlmDescribeAction);
    m_selectToggleShapesAction = editMenu->addAction(
            QIcon(iconPath(QStringLiteral("eye.svg"))),
            tr("Toggle shapes visibility"), this, [this]() {
                const QVector<AnnotationShape> current = m_canvas->shapes();
                if (current.isEmpty()) return;
                const bool allVisible =
                        std::all_of(current.cbegin(), current.cend(),
                                    [](const AnnotationShape& shape) {
                                        return shape.visible;
                                    });
                QVector<AnnotationShape> updated = current;
                for (AnnotationShape& shape : updated)
                    shape.visible = !allVisible;
                const QVector<int> selected =
                        m_canvas->selectedIndices().values().toVector();
                snapshot();
                m_canvas->setShapes(updated);
                m_canvas->setSelectedShapes(selected);
                updateObjects();
                setDirty(true);
            });
    toolbarActions.insert(QStringLiteral("select_toggle_shapes"),
                          m_selectToggleShapesAction);
    QAction* groupAction = editMenu->addAction(
            newIcon(QStringLiteral("group")), tr("Group selected shapes"), this,
            &AnnotationWindow::groupSelectedShapes, QKeySequence(Qt::Key_G));
    registerShortcut(groupAction, QStringLiteral("group_selected_shapes"),
                     tr("Shape"));
    toolbarActions.insert(QStringLiteral("group_selected_shapes"), groupAction);
    QAction* ungroupAction = editMenu->addAction(
            newIcon(QStringLiteral("ungroup")), tr("Ungroup selected shapes"),
            this, &AnnotationWindow::ungroupSelectedShapes,
            QKeySequence(Qt::Key_U));
    registerShortcut(ungroupAction, QStringLiteral("ungroup_selected_shapes"),
                     tr("Shape"));
    toolbarActions.insert(QStringLiteral("ungroup_selected_shapes"),
                          ungroupAction);
    // Upstream create_relation: enabled only with exactly two selected
    // shapes; the dialog labels a directed edge persisted in the sidecar.
    m_createRelationAction = editMenu->addAction(
            newIcon(QStringLiteral("line-strip")), tr("Create Relation"), this,
            [this] { relationDialog(-1); });
    m_createRelationAction->setToolTip(
            tr("Select exactly two shapes to create a directed relation"));
    m_createRelationAction->setEnabled(false);
    registerShortcut(m_createRelationAction, QStringLiteral("create_relation"),
                     tr("Shape"));
    toolbarActions.insert(QStringLiteral("create_relation"),
                          m_createRelationAction);
    // Upstream manage_relations: review, edit or delete saved relations.
    editMenu->addAction(newIcon(QStringLiteral("edit")), tr("Manage Relations"),
                        this, &AnnotationWindow::manageRelations)
            ->setToolTip(tr("Review and edit directed relations"));
    const auto updateRelationEnablement = [this]() {
        m_createRelationAction->setEnabled(m_canvas->selectedIndices().size() ==
                                           2);
    };
    connect(m_canvas, &AnnotationCanvas::shapeSelected, this,
            [updateRelationEnablement](int) { updateRelationEnablement(); });
    connect(m_canvas, &AnnotationCanvas::shapesChanged, this,
            updateRelationEnablement);
    QAction* unionAction = editMenu->addAction(
            newIcon(QStringLiteral("combine")), tr("Union selected objects"),
            this, &AnnotationWindow::unionSelectedShapes,
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_M));
    registerShortcut(unionAction, QStringLiteral("union_selected_shapes"),
                     tr("Shape"));
    QAction* digitSettings =
            editMenu->addAction(tr("Digit Shortcut Manager"), this,
                                &AnnotationWindow::configureDigitShortcuts);
    digitSettings->setIcon(newIcon(QStringLiteral("edit")));
    digitSettings->setShortcut(QKeySequence(Qt::ALT | Qt::Key_D));
    registerShortcut(digitSettings, QStringLiteral("edit_digit_shortcut"),
                     tr("Dialog"));
    QAction* overviewAction = new QAction(tr("Overview"), this);
    overviewAction->setIcon(newIcon(QStringLiteral("chart-column")));
    overviewAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_G));
    registerShortcut(overviewAction, QStringLiteral("show_overview"),
                     tr("View"));
    connect(overviewAction, &QAction::triggered, this,
            &AnnotationWindow::showOverview);
    const auto addShortcutAction =
            [this, &registerShortcut](
                    QMenu* menu, const QString& text, const QString& id,
                    const QKeySequence& key, const QString& category,
                    const std::function<void()>& callback) {
                QAction* action = menu->addAction(text);
                action->setShortcut(key);
                registerShortcut(action, id, category);
                connect(action, &QAction::triggered, this, callback);
                return action;
            };
    m_undoLastPointAction = addShortcutAction(
            editMenu, tr("Undo last point"), QStringLiteral("undo_last_point"),
            QKeySequence::Undo, tr("Shape"),
            [this]() { m_canvas->undoLastPoint(); });
    m_undoLastPointAction->setIcon(newIcon(QStringLiteral("undo")));
    m_undoLastPointAction->setShortcuts({});
    m_undoLastPointAction->setProperty("shortcutProxy", true);
    m_undoLastPointAction->setEnabled(false);
    const auto updateUndoActions = [this]() {
        const bool creating = m_canvas->creating();
        m_undoLastPointAction->setEnabled(creating);
        if (!m_canvas->brushEditing())
            m_undoAction->setEnabled(creating || !m_undo.isEmpty());
    };
    // editStarted also covers moves/deletes and precedes creating(). Observe
    // the canvas state after selection/shape changes instead of enabling both
    // owners of the default Undo binding during a polygon creation.
    connect(m_canvas, &AnnotationCanvas::shapeSelected, this,
            [updateUndoActions](int) { updateUndoActions(); });
    connect(m_canvas, &AnnotationCanvas::shapesChanged, this,
            updateUndoActions);
    connect(m_canvas, &AnnotationCanvas::shapeFinished, this,
            [this](int) { m_undoLastPointAction->setEnabled(false); });
    connect(m_canvas, &AnnotationCanvas::creationCanceled, this,
            updateUndoActions);
    QAction* addPointAction = addShortcutAction(
            editMenu, tr("Add point to edge"),
            QStringLiteral("add_point_to_edge"),
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_P), tr("Shape"),
            [this]() { m_canvas->addPointToEdge(); });
    QAction* removePointAction =
            addShortcutAction(editMenu, tr("Remove selected point"),
                              QStringLiteral("remove_selected_point"),
                              QKeySequence(Qt::Key_Backspace), tr("Shape"),
                              [this]() { m_canvas->removeSelectedPoint(); });
    removePointAction->setEnabled(false);
    // Vertex-level enablement matches the source vertex_selected signal.
    connect(m_canvas, &AnnotationCanvas::vertexHovered, removePointAction,
            &QAction::setEnabled);
    connect(m_canvas, &AnnotationCanvas::shapeSelected, removePointAction,
            [removePointAction](int) { removePointAction->setEnabled(false); });
    QAction* gidManager = addShortcutAction(
            editMenu, tr("Group ID Manager"), QStringLiteral("edit_group_id"),
            QKeySequence(Qt::ALT | Qt::Key_G), tr("Dialog"),
            [this]() { editGroupIds(); });
    gidManager->setIcon(newIcon(QStringLiteral("edit")));
    QAction* shapeManager = addShortcutAction(
            editMenu, tr("Shape Manager"), QStringLiteral("edit_shapes"),
            QKeySequence(Qt::ALT | Qt::Key_S), tr("Dialog"),
            [this]() { editShapes(); });
    shapeManager->setIcon(newIcon(QStringLiteral("edit")));
    shapeManager->setEnabled(false);
    toolMenu->addAction(overviewAction);
    toolMenu->addSeparator();
    toolMenu->addAction(cropAction);
    toolMenu->addAction(visualizationAction);
    toolMenu->addAction(visualizationVideoAction);
    toolMenu->addSeparator();
    toolMenu->addAction(digitSettings);
    toolMenu->addAction(labelManager);
    toolMenu->addAction(gidManager);
    toolMenu->addAction(shapeManager);
    toolMenu->addSeparator();
    auto* shapeConverter = toolMenu->addAction(
            newIcon(QStringLiteral("file-cog")), tr("Shape Converter"));
    connect(shapeConverter, &QAction::triggered, this,
            &AnnotationWindow::openShapeConverter);
    shapeConverter->setToolTip(tr("Convert compatible annotation geometry"));
    auto* pointCloudAction = toolMenu->addAction(
            newIcon(QStringLiteral("chart-scatter")), tr("Point Cloud"), this,
            &AnnotationWindow::openPointCloudAnnotation,
            QKeySequence(Qt::CTRL | Qt::Key_6));
    registerShortcut(pointCloudAction, QStringLiteral("open_pointcloud"),
                     tr("Tool"));
    pointCloudAction->setToolTip(
            tr("Open the point cloud annotation workspace"));
    pointCloudAction->setProperty("qAnyToolbarId",
                                  QStringLiteral("open_pointcloud"));
    toolbarActions.insert(QStringLiteral("open_pointcloud"), pointCloudAction);
    if (QAction* videoClassifier =
                toolbarActions.value(QStringLiteral("open_video_classifier")))
        videoClassifier->setIcon(newIcon(QStringLiteral("clapperboard")));
    QAction* autoUseLastGidAction = addShortcutAction(
            viewMenu, tr("Toggle auto use last group ID"),
            QStringLiteral("toggle_auto_use_last_gid"),
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_G), tr("View"),
            [this]() {
                QSettings settings;
                const bool enabled =
                        !settings.value(QStringLiteral(
                                                "qAnyLabeling/autoUseLastGid"),
                                        false)
                                 .toBool();
                settings.setValue(QStringLiteral("qAnyLabeling/autoUseLastGid"),
                                  enabled);
                m_status->setText(enabled ? tr("Last group ID reuse enabled")
                                          : tr("Last group ID reuse disabled"));
            });
    QAction* loopThroughLabels = addShortcutAction(
            viewMenu, tr("Loop Through Labels"),
            QStringLiteral("loop_thru_labels"),
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_N), tr("View"),
            [this]() {
                // Source review loop: the list is snapshotted on the
                // first trigger, each step zooms to the shape, and
                // finishing clears the selection and restores the
                // fitted view. Deletions during the loop are skipped.
                const QVector<AnnotationShape> shapes = m_canvas->shapes();
                if (!m_labelLoopActive) {
                    if (shapes.isEmpty()) {
                        m_labelLoopPopup->showMessage(
                                tr("No objects to review"));
                        return;
                    }
                    m_labelLoopActive = true;
                    m_labelLoopCount = -1;
                    m_labelLoopTotal = shapes.size();
                }
                ++m_labelLoopCount;
                while (m_labelLoopCount < m_labelLoopTotal &&
                       m_labelLoopCount >= shapes.size())
                    ++m_labelLoopCount;
                if (m_labelLoopCount >= m_labelLoopTotal) {
                    m_labelLoopActive = false;
                    m_labelLoopCount = -1;
                    m_canvas->selectShape(-1);
                    m_canvas->fitImage();
                    m_labelLoopPopup->showMessage(tr("Review complete"));
                    return;
                }
                const AnnotationShape& shape = shapes[m_labelLoopCount];
                QRectF bounds;
                for (const QPointF& point : shape.points) {
                    bounds = bounds.isNull()
                                     ? QRectF(point, point)
                                     : bounds.united(QRectF(point, point));
                }
                m_canvas->selectShape(m_labelLoopCount);
                m_canvas->zoomToRect(bounds, 4.0);
                m_labelLoopPopup->showMessage(tr("Reviewing %1 / %2 - %3")
                                                      .arg(m_labelLoopCount + 1)
                                                      .arg(m_labelLoopTotal)
                                                      .arg(shape.label));
            });
    m_loopThroughLabelsAction = loopThroughLabels;
    loopThroughLabels->setIcon(newIcon(QStringLiteral("loop")));
    toolbarActions.insert(QStringLiteral("loop_thru_labels"),
                          loopThroughLabels);
    QAction* loopSelectLabels = addShortcutAction(
            viewMenu, tr("Loop Select Labels"),
            QStringLiteral("loop_select_labels"),
            QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_C), tr("View"),
            [this]() {
                // Source semantics: walk the object list; reaching
                // the end clears the selection and restarts.
                const int count = m_canvas->shapes().size();
                ++m_selectLoopCount;
                if (count == 0 || m_selectLoopCount >= count) {
                    m_selectLoopCount = -1;
                    m_canvas->selectShape(-1);
                    return;
                }
                m_canvas->selectShape(m_selectLoopCount);
            });
    m_loopSelectLabelsAction = loopSelectLabels;
    loopSelectLabels->setIcon(newIcon(QStringLiteral("circle-selection")));
    toolbarActions.insert(QStringLiteral("loop_select_labels"),
                          loopSelectLabels);
    addShortcutAction(viewMenu, tr("Add SAM point"),
                      QStringLiteral("auto_labeling_add_point"),
                      QKeySequence(Qt::Key_Q), tr("AI"), [this]() {
                          m_skipRemotePrediction = false;
                          m_canvas->setTool(QStringLiteral("sam_point"));
                          updateInstruction();
                      });
    addShortcutAction(
            viewMenu, tr("Remove SAM point"),
            QStringLiteral("auto_labeling_remove_point"),
            QKeySequence(Qt::Key_E), tr("AI"), [this]() {
                m_skipRemotePrediction = false;
                m_canvas->setTool(QStringLiteral("sam_negative_point"));
                updateInstruction();
            });
    addShortcutAction(viewMenu, tr("Run auto labeling"),
                      QStringLiteral("auto_labeling_run"),
                      QKeySequence(Qt::Key_I), tr("AI"),
                      [this]() { runDetection(); });
    addShortcutAction(viewMenu, tr("Clear auto labeling prompts"),
                      QStringLiteral("auto_labeling_clear"),
                      QKeySequence(Qt::Key_B), tr("AI"),
                      [this]() { clearAutoLabelingMarks(); });
    addShortcutAction(viewMenu, tr("Finish auto labeling object"),
                      QStringLiteral("auto_labeling_finish_object"),
                      QKeySequence(Qt::Key_F), tr("AI"),
                      [this]() { finishAutoLabelingObject(); });
    for (const auto& entry :
         {qMakePair(QStringLiteral("open_chatbot"), tr("ChatBot")),
          qMakePair(QStringLiteral("open_vqa"), tr("VQA"))}) {
        const bool chatbot = entry.first == QStringLiteral("open_chatbot");
        auto* action = viewMenu->addAction(
                newIcon(chatbot ? QStringLiteral("message-circle")
                                : QStringLiteral(
                                          "message-circle-question-mark")),
                entry.second, this, [this, chatbot]() {
                    if (chatbot)
                        openChatbot();
                    else
                        openVqa();
                });
        action->setObjectName(chatbot ? QStringLiteral("AnnotationOpenChatbot")
                                      : QStringLiteral("AnnotationOpenVQA"));
        registerShortcut(action, entry.first, tr("Dialog"));
        action->setProperty("qAnyToolbarId", entry.first);
        toolbarActions.insert(entry.first, action);
    }
    QAction* classifier = viewMenu->addAction(
            newIcon(QStringLiteral("folder-tree")), tr("Image Classifier"),
            this, &AnnotationWindow::openImageClassifier);
    classifier->setObjectName(
            QStringLiteral("AnnotationImageClassifierAction"));
    registerShortcut(classifier, QStringLiteral("open_image_classifier"),
                     tr("Dialog"));
    classifier->setProperty("qAnyToolbarId",
                            QStringLiteral("open_image_classifier"));
    toolbarActions.insert(QStringLiteral("open_image_classifier"), classifier);
    // Upstream Ctrl+4 opens the independent document workspace. Local
    // text-box inference remains available in the annotation model picker.
    QAction* paddleOcr =
            viewMenu->addAction(tr("Document Parser"), this, [this]() {
                auto* dialog = findChild<PpocrDialog*>(
                        QStringLiteral("AnnotationPaddleOCR"));
                if (!dialog) dialog = new PpocrDialog(this);
                dialog->show();
                dialog->raise();
                dialog->activateWindow();
            });
    paddleOcr->setObjectName(QStringLiteral("AnnotationOpenPaddleOCR"));
    paddleOcr->setIcon(newIcon(QStringLiteral("scan-text")));
    paddleOcr->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_4));
    registerShortcut(paddleOcr, QStringLiteral("open_paddleocr"), tr("Dialog"));
    paddleOcr->setStatusTip(tr("Open document parser dialog"));
    paddleOcr->setProperty("qAnyToolbarId", QStringLiteral("open_paddleocr"));
    toolbarActions.insert(QStringLiteral("open_paddleocr"), paddleOcr);
    for (const bool lightglue : {false, true}) {
        QAction* lomaBridge = viewMenu->addAction(
                lightglue ? tr("LightGlue two-image bridge...")
                          : tr("LoMa two-image bridge..."));
        lomaBridge->setObjectName(
                lightglue ? QStringLiteral("AnnotationLightGlueBridge")
                          : QStringLiteral("AnnotationLomaBridge"));
        connect(lomaBridge, &QAction::triggered, this, [this, lightglue]() {
            LomaBridgeDialog bridge(lightglue, this);
            if (!m_imagePath.isEmpty()) bridge.setImage0(m_imagePath);
            if (bridge.exec() != QDialog::Accepted) return;
            const QVector<LomaCorrespondence> matches =
                    bridge.acceptedMatches();
            if (matches.isEmpty()) return;
            if (m_imagePath != bridge.image0Path()) {
                QMessageBox::information(
                        this, bridge.windowTitle(),
                        tr("The active image must be Image A to "
                           "import correspondence points."));
                return;
            }
            snapshot();
            QVector<AnnotationShape> shapes = m_canvas->shapes();
            for (const LomaCorrespondence& match : matches) {
                AnnotationShape shape;
                shape.type = QStringLiteral("point");
                shape.label = lightglue ? tr("LightGlue correspondence")
                                        : tr("LoMa correspondence");
                shape.extra.insert(QStringLiteral("matcher"),
                                   lightglue ? QStringLiteral("LightGlue")
                                             : QStringLiteral("LoMa"));
                shape.points = {match.image0};
                shape.extra.insert(QStringLiteral("peer_image"),
                                   bridge.image1Path());
                shape.extra.insert(QStringLiteral("peer_x"), match.image1.x());
                shape.extra.insert(QStringLiteral("peer_y"), match.image1.y());
                shape.extra.insert(QStringLiteral("score"),
                                   double(match.score));
                shapes.append(shape);
            }
            m_canvas->setShapes(shapes);
            updateObjects();
            setDirty(true);
            m_status->setText(
                    tr("Imported %1 correspondences").arg(matches.size()));
        });
    }
    // Keep the same WindowShortcut scope as every other qAny action.  The
    // actions are still installed on the canvas/list widgets for context-menu
    // discoverability, but their activation is owned by this annotation
    // workspace only.
    copy->setShortcutContext(Qt::WindowShortcut);
    paste->setShortcutContext(Qt::WindowShortcut);
    m_canvas->addAction(copy);
    m_canvas->addAction(paste);
    m_canvas->addAction(editLabel);
    m_canvas->addAction(duplicate);
    m_canvas->addAction(hideSelected);
    m_canvas->addAction(showHidden);
    m_objects->addAction(copy);
    m_objects->addAction(paste);
    m_objects->addAction(editLabel);
    m_objects->addAction(duplicate);
    m_objects->addAction(hideSelected);
    m_objects->addAction(showHidden);
    m_undoAction->setEnabled(false);
    m_redoAction->setEnabled(false);

    m_tools = new QActionGroup(this);
    m_tools->setExclusive(true);
    struct Tool {
        const char* type;
        const char* icon;
        const char* label;
    };
    const Tool tools[] = {{"edit", "edit", "Edit"},
                          {"polygon", "polygon", "Polygon"},
                          {"rectangle", "rectangle", "Rectangle"},
                          {"rotation", "rotation", "Rotation"},
                          {"quadrilateral", "quadrilateral", "Quadrilateral"},
                          {"circle", "circle", "Circle"},
                          {"line", "line", "Line"},
                          {"point", "point", "Point"},
                          {"linestrip", "waypoints", "Line strip"},
                          {"magic_wand", "magic_wand", "Magic wand"},
                          {"sam_point", "point", "SAM points"},
                          {"sam_box", "rectangle", "SAM box"},
                          {"cuboid", "cuboid", "Cuboid"}};
    const QHash<QString, QKeySequence> toolShortcuts = {
            {QStringLiteral("edit"), QKeySequence(Qt::CTRL | Qt::Key_J)},
            {QStringLiteral("polygon"), QKeySequence(Qt::Key_P)},
            {QStringLiteral("rectangle"), QKeySequence(Qt::Key_R)},
            {QStringLiteral("rotation"), QKeySequence(Qt::Key_O)},
            {QStringLiteral("quadrilateral"), QKeySequence(Qt::Key_T)},
            {QStringLiteral("circle"), QKeySequence(Qt::SHIFT | Qt::Key_C)},
            {QStringLiteral("line"), QKeySequence(Qt::SHIFT | Qt::Key_L)},
            {QStringLiteral("point"), QKeySequence(Qt::SHIFT | Qt::Key_P)},
            {QStringLiteral("linestrip"), QKeySequence(Qt::SHIFT | Qt::Key_S)},
            {QStringLiteral("magic_wand"), QKeySequence(Qt::SHIFT | Qt::Key_W)},
            {QStringLiteral("cuboid"), QKeySequence(Qt::CTRL | Qt::Key_R)}};
    const QHash<QString, QString> toolShortcutIds = {
            {QStringLiteral("edit"), QStringLiteral("edit_polygon")},
            {QStringLiteral("polygon"), QStringLiteral("create_polygon")},
            {QStringLiteral("rectangle"), QStringLiteral("create_rectangle")},
            {QStringLiteral("rotation"), QStringLiteral("create_rotation")},
            {QStringLiteral("quadrilateral"),
             QStringLiteral("create_quadrilateral")},
            {QStringLiteral("circle"), QStringLiteral("create_circle")},
            {QStringLiteral("line"), QStringLiteral("create_line")},
            {QStringLiteral("point"), QStringLiteral("create_point")},
            {QStringLiteral("linestrip"), QStringLiteral("create_linestrip")},
            {QStringLiteral("magic_wand"), QStringLiteral("create_magic_wand")},
            {QStringLiteral("cuboid"), QStringLiteral("create_cuboid")}};
    for (const Tool& tool : tools) {
        const QString type = QString::fromLatin1(tool.type);
        QAction* action = new QAction(newIcon(QString::fromLatin1(tool.icon)),
                                      tr(tool.label), this);
        action->setToolTip(tr(tool.label));
        action->setData(type);
        const QString toolbarId = QStringLiteral("tool_%1").arg(type);
        action->setProperty("qAnyToolbarId", toolbarId);
        toolbarActions.insert(toolbarId, action);
        action->setCheckable(true);
        if (toolShortcuts.contains(type)) {
            action->setShortcut(toolShortcuts.value(type));
            registerShortcut(action, toolShortcutIds.value(type), tr("Shape"));
            m_canvas->addAction(action);
        }
        m_tools->addAction(action);
        if (type == QStringLiteral("edit")) action->setChecked(true);
        connect(action, &QAction::triggered, this, [this, type]() {
            m_canvas->setTool(type);
            updateInstruction();
        });
    }
    for (int digit = 0; digit <= 9; ++digit) {
        QAction* shortcut =
                new QAction(tr("Activate digit preset %1").arg(digit), this);
        shortcut->setShortcut(QKeySequence(QString::number(digit)));
        registerShortcut(shortcut, QStringLiteral("digit_%1").arg(digit),
                         tr("Shape / Digit presets"));
        m_canvas->addAction(shortcut);
        connect(shortcut, &QAction::triggered, this,
                [this, digit]() { activateDigitShortcut(digit); });
    }
    QAction* clearPrompt = new QAction(newIcon(QStringLiteral("cancel")),
                                       tr("Clear SAM prompts"), this);
    clearPrompt->setProperty("qAnyToolbarId", QStringLiteral("clear_prompt"));
    toolbarActions.insert(QStringLiteral("clear_prompt"), clearPrompt);
    clearPrompt->setToolTip(tr("Clear SAM prompts"));
    connect(clearPrompt, &QAction::triggered, this,
            &AnnotationWindow::clearAutoLabelingMarks);
    QAction* brush = new QAction(newIcon(QStringLiteral("brush")),
                                 tr("Brush edit"), this);
    brush->setProperty("qAnyToolbarId", QStringLiteral("edit_brush_mode"));
    toolbarActions.insert(QStringLiteral("edit_brush_mode"), brush);
    brush->setCheckable(true);
    brush->setShortcut(QKeySequence(Qt::SHIFT | Qt::Key_B));
    registerShortcut(brush, QStringLiteral("edit_brush_mode"), tr("Shape"));
    m_canvas->addAction(brush);
    brush->setToolTip(tr("Refine a mask; Ctrl erases, R switches paint/erase"));
    auto* brushSettings = new QMenu(tr("Brush settings"), toolMenu);
    auto* brushSettingsWidget = new QWidget(brushSettings);
    auto* brushSettingsLayout = new QFormLayout(brushSettingsWidget);
    brushSettingsLayout->setContentsMargins(8, 8, 8, 8);
    m_brushRadius = new QSpinBox(brushSettingsWidget);
    m_brushRadius->setRange(1, 200);
    m_brushRadius->setValue(m_defaultBrushRadius);
    m_brushRadius->setSuffix(tr(" px"));
    m_brushRadius->setObjectName(QStringLiteral("AnnotationBrushRadius"));
    m_brushRadius->setToolTip(tr("Brush radius"));
    brushSettingsLayout->addRow(tr("Radius"), m_brushRadius);
    connect(m_brushRadius, QOverload<int>::of(&QSpinBox::valueChanged), this,
            [this](int value) {
                m_canvas->setBrushRadius(value);
                m_defaultBrushRadius = value;
                QSettings settings;
                settings.setValue(QStringLiteral("qAnyLabeling/brushRadius"),
                                  value);
            });
    connect(m_canvas, &AnnotationCanvas::brushRadiusChanged, m_brushRadius,
            &QSpinBox::setValue);
    m_canvas->setBrushRadius(m_defaultBrushRadius);
    m_brushMode = new QComboBox(brushSettingsWidget);
    m_brushMode->addItem(tr("Paint"), 0);
    m_brushMode->addItem(tr("Erase"), 1);
    m_brushMode->addItem(tr("Invert"), 2);
    {
        QSettings settings;
        const int operation =
                settings.value(QStringLiteral("qAnyLabeling/brushOperation"), 0)
                        .toInt();
        const int index = m_brushMode->findData(operation);
        m_brushMode->setCurrentIndex(index >= 0 ? index : 0);
    }
    m_brushMode->setToolTip(tr("Brush operation"));
    m_brushMode->setObjectName(QStringLiteral("AnnotationBrushMode"));
    brushSettingsLayout->addRow(tr("Operation"), m_brushMode);
    m_brushTarget = new QComboBox(brushSettingsWidget);
    m_brushTarget->setEditable(true);
    m_brushTarget->setMinimumContentsLength(10);
    m_brushTarget->setToolTip(tr("Target class for the selected instance"));
    m_brushTarget->setObjectName(QStringLiteral("AnnotationBrushTarget"));
    brushSettingsLayout->addRow(tr("Target class"), m_brushTarget);
    auto* brushSettingsAction = new QWidgetAction(brushSettings);
    brushSettingsAction->setDefaultWidget(brushSettingsWidget);
    brushSettings->addAction(brushSettingsAction);
    connect(m_brushMode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int index) {
                const int operation = m_brushMode->itemData(index).toInt();
                m_canvas->setBrushOperation(operation);
                QSettings settings;
                settings.setValue(QStringLiteral("qAnyLabeling/brushOperation"),
                                  operation);
            });
    connect(m_canvas, &AnnotationCanvas::brushOperationChanged, m_brushMode,
            &QComboBox::setCurrentIndex);
    m_canvas->setBrushOperation(m_brushMode->currentData().toInt());
    connect(m_brushTarget, &QComboBox::currentTextChanged, this,
            [this](const QString& label) {
                m_canvas->setBrushLabel(label);
                const int row = m_brushTarget->findText(label);
                m_canvas->setBrushClassId(
                        row >= 0 && m_brushTarget->itemData(row).isValid()
                                ? m_brushTarget->itemData(row).toInt()
                                : -1);
            });
    connect(brush, &QAction::toggled, this, [this, brush](bool enabled) {
        if (enabled) {
            m_canvas->setTool(QStringLiteral("edit"));
            m_tools->actions().first()->setChecked(true);
        }
        if (!m_canvas->setBrushEditing(enabled) && enabled)
            brush->setChecked(false);
        updateInstruction();
    });
    connect(m_canvas, &AnnotationCanvas::brushEditingChanged, brush,
            &QAction::setChecked);
    connect(m_canvas, &AnnotationCanvas::brushEditingChanged, this,
            [this](bool enabled) { m_objects->setEnabled(!enabled); });
    // Upstream create_brush_polygon: checkable, stays on across strokes;
    // toggling it off while on returns to the edit tool. The mask brush keeps
    // its own toggle above.
    QAction* createBrush =
            editMenu->addAction(newIcon(QStringLiteral("brush_polygon")),
                                tr("Create Brush Polygons"));
    createBrush->setToolTip(tr("Toggle brush mode for drawing polygons"));
    createBrush->setCheckable(true);
    createBrush->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_N));
    createBrush->setProperty("qAnyToolbarId",
                             QStringLiteral("create_brush_polygon"));
    toolbarActions.insert(QStringLiteral("create_brush_polygon"), createBrush);
    registerShortcut(createBrush, QStringLiteral("create_brush_polygon"),
                     tr("Shape"));
    m_canvas->addAction(createBrush);
    connect(createBrush, &QAction::triggered, this, [this](bool checked) {
        for (QAction* action : m_tools->actions()) {
            if (action->data().toString() !=
                (checked ? QStringLiteral("polygon") : QStringLiteral("edit")))
                continue;
            action->trigger();
            break;
        }
        // setTool("edit") already left the mode; the polygon tool keeps it.
        if (checked) m_canvas->setBrushPolygonMode(true);
        updateInstruction();
    });
    connect(m_canvas, &AnnotationCanvas::brushPolygonModeChanged, createBrush,
            &QAction::setChecked);
    connect(m_canvas, &AnnotationCanvas::brushHistoryChanged, this,
            [this](bool canUndo, bool canRedo) {
                m_undoAction->setEnabled(
                        m_canvas->brushEditing() ? canUndo : !m_undo.isEmpty());
                m_redoAction->setEnabled(
                        m_canvas->brushEditing() ? canRedo : !m_redo.isEmpty());
            });
    QAction* fit = new QAction(newIcon(QStringLiteral("fit-window")),
                               tr("Fit Window"), this);
    m_fitWindowAction = fit;
    fit->setObjectName(QStringLiteral("fitWindow"));
    fit->setProperty("qAnyToolbarId", QStringLiteral("fit_image"));
    toolbarActions.insert(QStringLiteral("fit_image"), fit);
    fit->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_F));
    registerShortcut(fit, QStringLiteral("fit_window"), tr("View"));
    m_canvas->addAction(fit);
    connect(fit, &QAction::triggered, m_canvas, &AnnotationCanvas::fitImage);
    QAction* zoomIn = new QAction(newIcon(QStringLiteral("zoom-in")),
                                  tr("Zoom In"), this);
    m_zoomInAction = zoomIn;
    zoomIn->setProperty("qAnyToolbarId", QStringLiteral("zoom_in"));
    toolbarActions.insert(QStringLiteral("zoom_in"), zoomIn);
    zoomIn->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_Plus));
    registerShortcut(zoomIn, QStringLiteral("zoom_in"), tr("View"));
    m_canvas->addAction(zoomIn);
    connect(zoomIn, &QAction::triggered, this,
            [this]() { m_canvas->zoomBy(1.1); });
    QAction* zoomOut = new QAction(newIcon(QStringLiteral("zoom-out")),
                                   tr("Zoom Out"), this);
    m_zoomOutAction = zoomOut;
    zoomOut->setProperty("qAnyToolbarId", QStringLiteral("zoom_out"));
    toolbarActions.insert(QStringLiteral("zoom_out"), zoomOut);
    zoomOut->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_Minus));
    registerShortcut(zoomOut, QStringLiteral("zoom_out"), tr("View"));
    m_canvas->addAction(zoomOut);
    connect(zoomOut, &QAction::triggered, this,
            [this]() { m_canvas->zoomBy(0.9); });

    // Source: fit_window and fit_width are checkable but not exclusive; the
    // canvas reports the active zoom mode through viewChanged.
    fit->setCheckable(true);
    fitWidth->setCheckable(true);
    fit->setChecked(true);

    // Rebuild View in the exact order used by label_widget.py.  Actions that
    // are specific to ACloudViewer (AI, settings and LoMa) remain available
    // after the source section, while the source section itself is stable for
    // keyboard users and screenshots.
    const auto isSourceViewAction = [=](QAction* action) {
        return action == navigator || action == m_tagsAction ||
               action == fillDrawing || action == loopThroughLabels ||
               action == loopSelectLabels || action == zoomIn ||
               action == zoomOut || action == zoomOriginal ||
               action == keepPreviousScale ||
               action == m_keepBrightnessAction ||
               action == m_keepContrastAction || action == fit ||
               action == fitWidth || action == m_showMasksAction ||
               action == m_showTextsAction || action == m_showLabelsAction ||
               action == m_showScoresAction || action == m_showDegreesAction ||
               action == m_showAttributesAction ||
               action == m_showLinkingAction || action == m_showGroupsAction ||
               action == hideSelected || action == showHidden ||
               action == groupAction || action == ungroupAction;
    };
    QList<QAction*> viewExtensions;
    for (QAction* action : viewMenu->actions()) {
        if (!action->isSeparator() && !isSourceViewAction(action))
            viewExtensions.append(action);
    }
    for (QAction* action : viewMenu->actions()) viewMenu->removeAction(action);
    editMenu->removeAction(hideSelected);
    editMenu->removeAction(showHidden);
    editMenu->removeAction(groupAction);
    editMenu->removeAction(ungroupAction);
    viewMenu->addAction(navigator);
    viewMenu->addAction(m_tagsAction);
    viewMenu->addAction(fillDrawing);
    viewMenu->addAction(loopThroughLabels);
    viewMenu->addAction(loopSelectLabels);
    viewMenu->addSeparator();
    viewMenu->addAction(zoomIn);
    viewMenu->addAction(zoomOut);
    viewMenu->addAction(zoomOriginal);
    viewMenu->addSeparator();
    viewMenu->addAction(keepPreviousScale);
    viewMenu->addAction(m_keepBrightnessAction);
    viewMenu->addAction(m_keepContrastAction);
    viewMenu->addSeparator();
    viewMenu->addAction(fit);
    viewMenu->addAction(fitWidth);
    viewMenu->addSeparator();
    viewMenu->addAction(m_showMasksAction);
    viewMenu->addAction(m_showTextsAction);
    viewMenu->addAction(m_showLabelsAction);
    viewMenu->addAction(m_showScoresAction);
    viewMenu->addAction(m_showDegreesAction);
    viewMenu->addAction(m_showAttributesAction);
    viewMenu->addAction(m_showLinkingAction);
    viewMenu->addAction(m_showGroupsAction);
    viewMenu->addAction(hideSelected);
    viewMenu->addAction(showHidden);
    viewMenu->addAction(groupAction);
    viewMenu->addAction(ungroupAction);
    if (!viewExtensions.isEmpty()) viewMenu->addSeparator();
    for (QAction* action : viewExtensions) viewMenu->addAction(action);
    viewMenu->addMenu(zoomMenu);

    // Rebuild Edit in the source order: create modes, edit modes, object
    // commands, undo, coordinates/merge, then the persisted mode toggles.
    // Commands that the source keeps only in the Tool menu are removed here;
    // ACloudViewer-specific commands stay available after the source section.
    QHash<QString, QAction*> modeActions;
    for (QAction* mode : m_tools->actions())
        modeActions.insert(mode->data().toString(), mode);
    QAction* editMode = modeActions.value(QStringLiteral("edit"));
    QAction* polygonMode = modeActions.value(QStringLiteral("polygon"));
    QAction* magicWandMode = modeActions.value(QStringLiteral("magic_wand"));
    QAction* rectangleMode = modeActions.value(QStringLiteral("rectangle"));
    QAction* cuboidMode = modeActions.value(QStringLiteral("cuboid"));
    QAction* rotationMode = modeActions.value(QStringLiteral("rotation"));
    QAction* quadrilateralMode =
            modeActions.value(QStringLiteral("quadrilateral"));
    QAction* circleMode = modeActions.value(QStringLiteral("circle"));
    QAction* lineMode = modeActions.value(QStringLiteral("line"));
    QAction* pointMode = modeActions.value(QStringLiteral("point"));
    QAction* lineStripMode = modeActions.value(QStringLiteral("linestrip"));
    for (QAction* toolOnly :
         {labelManager, digitSettings, gidManager, shapeManager})
        editMenu->removeAction(toolOnly);
    const auto isSourceEditAction = [=](QAction* action) {
        return action == polygonMode || action == createBrush ||
               action == magicWandMode || action == rectangleMode ||
               action == cuboidMode || action == rotationMode ||
               action == quadrilateralMode || action == circleMode ||
               action == lineMode || action == pointMode ||
               action == lineStripMode || action == editMode ||
               action == brush || action == editLabel || action == duplicate ||
               action == deleteAction || action == copy || action == paste ||
               action == m_undoAction || action == m_undoLastPointAction ||
               action == m_copyCoordinatesAction ||
               action == removePointAction || action == unionAction ||
               action == toggleKeepPrevious ||
               action == m_autoUseLastLabelAction ||
               action == autoUseLastGidAction ||
               action == m_useSystemClipboardAction ||
               action == m_showShapesAction;
    };
    QList<QAction*> editExtensions;
    for (QAction* action : editMenu->actions())
        if (!action->isSeparator() && !isSourceEditAction(action))
            editExtensions.append(action);
    for (QAction* action : editMenu->actions()) editMenu->removeAction(action);
    editMenu->addAction(polygonMode);
    editMenu->addAction(createBrush);
    editMenu->addAction(magicWandMode);
    editMenu->addAction(rectangleMode);
    editMenu->addAction(cuboidMode);
    editMenu->addAction(rotationMode);
    editMenu->addAction(quadrilateralMode);
    editMenu->addAction(circleMode);
    editMenu->addAction(lineMode);
    editMenu->addAction(pointMode);
    editMenu->addAction(lineStripMode);
    editMenu->addSeparator();
    editMenu->addAction(editMode);
    editMenu->addAction(brush);
    editMenu->addAction(editLabel);
    editMenu->addAction(duplicate);
    editMenu->addAction(deleteAction);
    editMenu->addAction(copy);
    editMenu->addAction(paste);
    editMenu->addSeparator();
    editMenu->addAction(m_undoAction);
    editMenu->addAction(m_undoLastPointAction);
    editMenu->addSeparator();
    editMenu->addAction(m_copyCoordinatesAction);
    editMenu->addAction(removePointAction);
    editMenu->addAction(unionAction);
    editMenu->addSeparator();
    editMenu->addAction(toggleKeepPrevious);
    editMenu->addAction(m_autoUseLastLabelAction);
    editMenu->addAction(autoUseLastGidAction);
    editMenu->addAction(m_useSystemClipboardAction);
    editMenu->addAction(m_showShapesAction);
    if (!editExtensions.isEmpty()) editMenu->addSeparator();
    for (QAction* action : editExtensions) editMenu->addAction(action);

    // Selection-driven enable states follow the source
    // canvas_selection_changed slot.
    const auto updateSelectionStates = [this, copy, paste, editLabel, duplicate,
                                        unionAction, brush]() {
        const bool hasImage = !m_imagePath.isEmpty();
        const QSet<int> selected =
                hasImage ? m_canvas->selectedIndices() : QSet<int>();
        const QVector<AnnotationShape> shapes =
                hasImage ? m_canvas->shapes() : QVector<AnnotationShape>();
        QVector<const AnnotationShape*> picked;
        for (int row : selected)
            if (row >= 0 && row < shapes.size()) picked.append(&shapes[row]);
        const int n = picked.size();
        bool hasLocked = false;
        bool sameType = n > 0;
        bool mergeable = n > 1;
        for (const AnnotationShape* shape : picked) {
            hasLocked |= shape->locked;
            sameType = sameType && shape->type == picked.front()->type;
            mergeable = mergeable && !shape->locked &&
                        (shape->type == QStringLiteral("rectangle") ||
                         shape->type == QStringLiteral("polygon"));
        }
        if (m_deletePolygonAction)
            m_deletePolygonAction->setEnabled(hasImage && n > 0 && !hasLocked);
        if (m_copyCoordinatesAction)
            m_copyCoordinatesAction->setEnabled(hasImage && n == 1);
        if (m_pasteAction)
            m_pasteAction->setEnabled(
                    hasImage &&
                    (m_systemClipboard || !m_internalShapeClipboard.isEmpty()));
        copy->setEnabled(hasImage && n > 0);
        duplicate->setEnabled(hasImage && n > 0);
        editLabel->setEnabled(hasImage && n >= 1 && sameType);
        unionAction->setEnabled(hasImage && mergeable);
        // Brush editing stays available while a brush session is active even
        // though it clears the selection.
        brush->setEnabled(
                hasImage &&
                (m_canvas->brushEditing() ||
                 (n == 1 && picked.front()->type == QStringLiteral("polygon") &&
                  !picked.front()->locked)));
    };
    connect(m_canvas, &AnnotationCanvas::shapeSelected, this,
            [updateSelectionStates](int) { updateSelectionStates(); });
    connect(m_canvas, &AnnotationCanvas::shapesChanged, this,
            updateSelectionStates);
    updateSelectionStates();

    // Source canvas context menu: the two filter submenus and the checked
    // toggle lead the source actions.menu sequence. Right-click stays
    // reserved for SAM negative prompts while a SAM tool is active.
    m_canvas->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(m_canvas, &QWidget::customContextMenuRequested, this,
            [this, polygonMode, createBrush, magicWandMode, rectangleMode,
             cuboidMode, rotationMode, quadrilateralMode, circleMode, lineMode,
             pointMode, lineStripMode, editMode, brush, editLabel, duplicate,
             copy, paste, deleteAction, removePointAction,
             unionAction](const QPoint& position) {
                if (m_tools) {
                    if (QAction* checkedTool = m_tools->checkedAction()) {
                        const QString tool = checkedTool->data().toString();
                        if (tool == QStringLiteral("sam_point") ||
                            tool == QStringLiteral("sam_box"))
                            return;
                    }
                }
                if (m_canvas->shapesCopyActive()) {
                    // Source canvas.menus[1]: a pending Ctrl+right-drag
                    // copy only offers the two placements; dismissing the
                    // menu cancels the shadow copy.
                    QMenu copyMenu(m_canvas);
                    QAction* copyHere = copyMenu.addAction(tr("Copy here"));
                    QAction* moveHere = copyMenu.addAction(tr("Move here"));
                    QAction* chosen =
                            copyMenu.exec(m_canvas->mapToGlobal(position));
                    if (chosen == copyHere)
                        m_canvas->commitShapesCopy(true);
                    else if (chosen == moveHere)
                        m_canvas->commitShapesCopy(false);
                    else
                        m_canvas->cancelShapesCopy();
                    return;
                }
                QMenu menu(m_canvas);
                QMenu* labelMenu = menu.addMenu(tr("Filter by Label"));
                QMenu* gidMenu = menu.addMenu(tr("Filter by Group ID"));
                connect(labelMenu, &QMenu::aboutToShow, this,
                        [this, labelMenu]() {
                            populateLabelFilterMenu(labelMenu);
                        });
                connect(gidMenu, &QMenu::aboutToShow, this,
                        [this, gidMenu]() { populateGidFilterMenu(gidMenu); });
                menu.addSeparator();
                for (QAction* action :
                     {m_clearCheckedAction, m_toggleCheckedAction,
                      m_failCheckedAction})
                    if (action) menu.addAction(action);
                menu.addSeparator();
                for (QAction* mode :
                     {polygonMode, createBrush, magicWandMode, rectangleMode,
                      cuboidMode, rotationMode, quadrilateralMode, circleMode,
                      lineMode, pointMode, lineStripMode})
                    if (mode) menu.addAction(mode);
                menu.addSeparator();
                for (QAction* action : {editMode, brush, editLabel})
                    if (action) menu.addAction(action);
                const QSet<int> selectedShapes = m_canvas->selectedIndices();
                // The uploaded shape-attribute template edits the single
                // selected shape through a generated dialog.
                if (!m_attributes.isEmpty() && selectedShapes.size() == 1) {
                    const int only = *selectedShapes.cbegin();
                    if (only >= 0 && only < m_canvas->shapes().size() &&
                        m_attributes.contains(m_canvas->shapes()[only].label)) {
                        QAction* editAttributes =
                                menu.addAction(tr("Edit Attributes"));
                        connect(editAttributes, &QAction::triggered, this,
                                [this]() { editShapeAttributes(); });
                    }
                }
                bool anyUnlocked = false;
                for (int row : selectedShapes)
                    if (row >= 0 && row < m_canvas->shapes().size() &&
                        !m_canvas->shapes()[row].locked)
                        anyUnlocked = true;
                QAction* toggleLock =
                        menu.addAction(anyUnlocked ? tr("Lock") : tr("Unlock"));
                toggleLock->setEnabled(!selectedShapes.isEmpty());
                connect(toggleLock, &QAction::triggered, this, [this]() {
                    const QSet<int> selected = m_canvas->selectedIndices();
                    if (selected.isEmpty()) return;
                    QVector<AnnotationShape> shapes = m_canvas->shapes();
                    const bool allLocked = std::all_of(
                            selected.cbegin(), selected.cend(),
                            [&shapes](int row) {
                                return row >= 0 && row < shapes.size() &&
                                       shapes[row].locked;
                            });
                    for (int row : selected)
                        if (row >= 0 && row < shapes.size())
                            shapes[row].locked = !allLocked;
                    m_canvas->setShapes(shapes);
                    updateObjects();
                    setDirty(true);
                });
                menu.addSeparator();
                if (m_copyCoordinatesAction)
                    menu.addAction(m_copyCoordinatesAction);
                menu.addAction(unionAction);
                menu.addAction(duplicate);
                menu.addAction(copy);
                menu.addAction(paste);
                menu.addSeparator();
                menu.addAction(deleteAction);
                menu.addAction(m_undoAction);
                menu.addAction(m_undoLastPointAction);
                menu.addAction(removePointAction);
                menu.exec(m_canvas->mapToGlobal(position));
            });

    // The source registers Ctrl+Q as the quit shortcut; the annotation
    // workspace routes it through the confirm-on-close path.
    QAction* quitAction = new QAction(tr("Quit"), this);
    quitAction->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_Q));
    registerShortcut(quitAction, QStringLiteral("quit"), tr("File"));
    connect(quitAction, &QAction::triggered, this, [this]() { close(); });
    addAction(quitAction);

    // Match the upstream left toolbar sequence. These commands stay inside
    // the annotation workspace; the host plugin contributes one entry action.
    const auto appendToolbarAction = [fileBar,
                                      &toolbarActions](const QString& id) {
        if (QAction* action = toolbarActions.value(id)) {
            action->setProperty("qAnyToolbarId", id);
            fileBar->addAction(action);
        }
    };
    appendToolbarAction(QStringLiteral("open_dir"));
    appendToolbarAction(QStringLiteral("jump_next_images"));
    appendToolbarAction(QStringLiteral("open_next"));
    appendToolbarAction(QStringLiteral("open_prev"));
    appendToolbarAction(QStringLiteral("jump_prev_images"));
    appendToolbarAction(QStringLiteral("save"));
    appendToolbarAction(QStringLiteral("delete_file"));
    fileBar->addSeparator();
    appendToolbarAction(QStringLiteral("tool_polygon"));
    appendToolbarAction(QStringLiteral("create_brush_polygon"));
    appendToolbarAction(QStringLiteral("tool_magic_wand"));
    appendToolbarAction(QStringLiteral("tool_rectangle"));
    appendToolbarAction(QStringLiteral("tool_cuboid"));
    appendToolbarAction(QStringLiteral("tool_rotation"));
    appendToolbarAction(QStringLiteral("tool_quadrilateral"));
    appendToolbarAction(QStringLiteral("tool_circle"));
    appendToolbarAction(QStringLiteral("tool_line"));
    appendToolbarAction(QStringLiteral("tool_point"));
    appendToolbarAction(QStringLiteral("tool_linestrip"));
    fileBar->addSeparator();
    appendToolbarAction(QStringLiteral("edit_brush_mode"));
    appendToolbarAction(QStringLiteral("tool_edit"));
    appendToolbarAction(QStringLiteral("create_relation"));
    appendToolbarAction(QStringLiteral("delete_polygon"));
    appendToolbarAction(QStringLiteral("undo"));
    appendToolbarAction(QStringLiteral("loop_thru_labels"));
    appendToolbarAction(QStringLiteral("loop_select_labels"));
    appendToolbarAction(QStringLiteral("select_toggle_shapes"));
    // Upstream places fit-window / fit-width at the end of the edit group.
    appendToolbarAction(QStringLiteral("fit_image"));
    appendToolbarAction(QStringLiteral("fit_width"));
    fileBar->addSeparator();
    // Upstream keeps the AI commands in their own group after editing.
    appendToolbarAction(QStringLiteral("auto_label"));
    appendToolbarAction(QStringLiteral("auto_run"));
    fileBar->addSeparator();
    // Source visualization controls: canvas display toggles promoted to the
    // main toolbar (label_widget "set_canvas_params" rows).
    using CanvasToggle = void (AnnotationCanvas::*)(bool);
    using CanvasGetter = bool (AnnotationCanvas::*)() const;
    const struct VizToggle {
        const char* icon;
        const char* text;
        CanvasToggle setter;
        CanvasGetter getter;
    } vizToggles[] = {
            {"layers", "Show masks", &AnnotationCanvas::setShowMasks,
             &AnnotationCanvas::showMasks},
            {"scan-text", "Show texts", &AnnotationCanvas::setShowTexts,
             &AnnotationCanvas::showTexts},
            {"tag", "Show labels", &AnnotationCanvas::setShowLabels,
             &AnnotationCanvas::showLabels},
            {"badge-percent", "Show scores", &AnnotationCanvas::setShowScores,
             &AnnotationCanvas::showScores},
            {"ruler", "Show degrees", &AnnotationCanvas::setShowDegrees,
             &AnnotationCanvas::showDegrees},
            {"list-checks", "Show attributes",
             &AnnotationCanvas::setShowAttributes,
             &AnnotationCanvas::showAttributes},
            {"link", "Show linking", &AnnotationCanvas::setShowLinking,
             &AnnotationCanvas::showLinking},
            {"tags", "Show groups", &AnnotationCanvas::setShowGroups,
             &AnnotationCanvas::showGroups},
    };
    for (const VizToggle& toggle : vizToggles) {
        QAction* action = new QAction(newIcon(QString::fromLatin1(toggle.icon)),
                                      tr(toggle.text), this);
        action->setToolTip(tr(toggle.text));
        action->setCheckable(true);
        action->setChecked((m_canvas->*toggle.getter)());
        connect(action, &QAction::toggled, this,
                [this, setter = toggle.setter](bool visible) {
                    (m_canvas->*setter)(visible);
                });
        fileBar->addAction(action);
    }
    // Upstream ends the display group with the group-id commands.
    appendToolbarAction(QStringLiteral("group_selected_shapes"));
    appendToolbarAction(QStringLiteral("ungroup_selected_shapes"));
    fileBar->addSeparator();
    // Source canvas display modes: color by label / instance / group and
    // the binary-mask render, as an exclusive group.
    QActionGroup* displayModes = new QActionGroup(this);
    displayModes->setExclusive(true);
    const struct DisplayModeEntry {
        const char* icon;
        const char* text;
        int mode;
    } displayModeEntries[] = {
            {"swatch-book", "Color by label",
             int(AnnotationCanvas::DisplayMode::Label)},
            {"component", "Color by instance",
             int(AnnotationCanvas::DisplayMode::Instance)},
            {"network", "Color by group",
             int(AnnotationCanvas::DisplayMode::Group)},
            {"contrast", "Binary mask",
             int(AnnotationCanvas::DisplayMode::Bitmap)},
    };
    for (const DisplayModeEntry& entry : displayModeEntries) {
        QAction* action = new QAction(newIcon(QString::fromLatin1(entry.icon)),
                                      tr(entry.text), this);
        action->setToolTip(tr(entry.text));
        action->setCheckable(true);
        action->setChecked(entry.mode ==
                           int(AnnotationCanvas::DisplayMode::Label));
        action->setData(entry.mode);
        displayModes->addAction(action);
        connect(action, &QAction::triggered, this, [this, action]() {
            m_canvas->setDisplayMode(
                    AnnotationCanvas::DisplayMode(action->data().toInt()));
        });
        fileBar->addAction(action);
    }
    fileBar->addSeparator();
    // Upstream utility tail: settings, shortcuts, image tags and the right
    // panel toggle ride the toolbar as widget actions (single owner each).
    const auto appendUtilityWidget = [fileBar](QWidget* button) {
        auto* widgetAction = new QWidgetAction(fileBar);
        widgetAction->setDefaultWidget(button);
        fileBar->addAction(widgetAction);
    };
    appendUtilityWidget(m_settingsButton);
    auto* shortcutsButton = new QToolButton(fileBar);
    shortcutsButton->setObjectName(QStringLiteral("AnnotationShortcutsButton"));
    shortcutsButton->setIcon(newIcon(QStringLiteral("shortcuts")));
    shortcutsButton->setFocusPolicy(Qt::NoFocus);
    shortcutsButton->setToolTip(tr("Shortcuts"));
    shortcutsButton->setAccessibleName(shortcutsButton->toolTip());
    connect(shortcutsButton, &QToolButton::clicked, this,
            [this]() { openSettings(0); });
    appendUtilityWidget(shortcutsButton);
    if (m_tagsAction) fileBar->addAction(m_tagsAction);
    appendUtilityWidget(m_sidebarToggle);
    // Upstream widgets/toolbar.py ToolBar.addAction: every command cell is a
    // fixed 26x26 button carrying the action's object name, so the hover /
    // checked QSS and the fitWindow / toggleImageTags exemptions address the
    // same selectors as the source. applyToolbarScale() owns the cell size.
    for (QAction* action : fileBar->actions()) {
        if (action->isSeparator()) continue;
        if (QWidget* button = fileBar->widgetForAction(action))
            if (!action->objectName().isEmpty())
                button->setObjectName(action->objectName());
    }
    // The strip is built after the initial applyTheme call; re-apply so its
    // theme QSS lands on the now-existing toolbar.
    applyTheme(savedTheme);
    connect(m_canvas, &AnnotationCanvas::shapeMeasured, this,
            [this](int height, int width, const QPointF& position) {
                if (height <= 0 || width <= 0) return;
                m_status->setText(tr("X: %1, Y: %2 | H: %3, W: %4")
                                          .arg(int(position.x()))
                                          .arg(int(position.y()))
                                          .arg(height)
                                          .arg(width));
            });
    connect(m_canvas, &AnnotationCanvas::lineMeasured, this,
            [this](double length, const QPointF& position) {
                if (m_canvas->tool() == QStringLiteral("linestrip")) {
                    double total = length;
                    const auto shapes = m_canvas->shapes();
                    if (!shapes.isEmpty()) {
                        const QVector<QPointF>& points = shapes.last().points;
                        for (int i = 1; i < points.size(); ++i)
                            total += QLineF(points[i], points[i - 1]).length();
                    }
                    m_status->setText(
                            tr("X: %1, Y: %2 | L: %3 px | Total: %4 px")
                                    .arg(int(position.x()))
                                    .arg(int(position.y()))
                                    .arg(length, 0, 'f', 2)
                                    .arg(total, 0, 'f', 2));
                    return;
                }
                m_status->setText(tr("X: %1, Y: %2 | L: %3 px")
                                          .arg(int(position.x()))
                                          .arg(int(position.y()))
                                          .arg(length, 0, 'f', 2));
            });
    connect(m_canvas, &AnnotationCanvas::circleMeasured, this,
            [this](double radius, const QPointF& position) {
                const double circumference = 2.0 * std::acos(-1.0) * radius;
                m_status->setText(tr("X: %1, Y: %2 | R: %3 px | C: %4 px")
                                          .arg(int(position.x()))
                                          .arg(int(position.y()))
                                          .arg(radius, 0, 'f', 2)
                                          .arg(circumference, 0, 'f', 2));
            });
    // The toolbar ends at the upstream utility tail (settings, shortcuts,
    // image tags, sidebar toggle). The former ACloudViewer tail commands keep
    // a menu home: workflow launchers in Workflow, the zoom percentage in
    // View > Zoom, clear_prompt and brush settings in Tool, and the rest in
    // File/Edit/View.
    // Gather the six workflow launchers into the Workflow menu in the upstream
    // order. They are created across View/Tool above; the toolbarActions hash
    // is their single source of truth. Removing from the other menus keeps each
    // action owned by exactly one menu, matching menus.workflow. The tips
    // follow the upstream action() definitions of the six launchers.
    const QHash<QString, QString> workflowTips{
            {QStringLiteral("open_chatbot"), tr("Open chatbot dialog")},
            {QStringLiteral("open_vqa"), tr("Open VQA dialog")},
            {QStringLiteral("open_image_classifier"),
             tr("Open image classifier dialog")},
            {QStringLiteral("open_paddleocr"),
             tr("Open document parser dialog")},
            {QStringLiteral("open_video_classifier"),
             tr("Open video classifier dialog")},
            {QStringLiteral("open_pointcloud"),
             tr("Open point cloud workspace")}};
    for (const QString& id :
         {QStringLiteral("open_chatbot"), QStringLiteral("open_vqa"),
          QStringLiteral("open_image_classifier"),
          QStringLiteral("open_paddleocr"),
          QStringLiteral("open_video_classifier"),
          QStringLiteral("open_pointcloud")}) {
        QAction* action = toolbarActions.value(id);
        if (!action) continue;
        action->setToolTip(workflowTips.value(id));
        action->setStatusTip(workflowTips.value(id));
        viewMenu->removeAction(action);
        toolMenu->removeAction(action);
        fileMenu->removeAction(action);
        workflowMenu->addAction(action);
    }
    // Commands removed from the toolbar keep a menu home in Tool.
    toolMenu->addSeparator();
    toolMenu->addAction(clearPrompt);
    toolMenu->addMenu(brushSettings);
    updateActionState();
    updateInstruction();
}

void AnnotationWindow::updateActionState() {
    // Bind image, file-list and model-panel lifecycle to the command state,
    // matching the source's on_load_active / zoom_actions / has_label_file
    // behavior: commands start disabled and become available once an image
    // (or the required context) exists.
    const bool imageLoaded = !m_imagePath.isEmpty();
    const bool busy = m_inferenceRunning || m_remoteInferenceRunning ||
                      m_remoteVideoRunning ||
                      (m_downloader && m_downloader->isBusy());
    if (m_canvas) m_canvas->setPromptInferenceRunning(busy);
    if (m_modelControlsScroll && m_modelControlsScroll->widget()) {
        for (auto* control :
             m_modelControlsScroll->widget()->findChildren<QWidget*>(
                     QString(), Qt::FindDirectChildrenOnly)) {
            if (qobject_cast<QComboBox*>(control) ||
                qobject_cast<QAbstractButton*>(control) ||
                qobject_cast<QLineEdit*>(control) ||
                qobject_cast<QAbstractSpinBox*>(control) ||
                qobject_cast<QSlider*>(control)) {
                if (busy) {
                    if (!control->property("inferenceEnabled").isValid())
                        control->setProperty("inferenceEnabled",
                                             control->isEnabled());
                    control->setEnabled(false);
                } else if (control->property("inferenceEnabled").isValid()) {
                    control->setEnabled(
                            control->property("inferenceEnabled").toBool());
                    control->setProperty("inferenceEnabled", QVariant());
                }
            }
        }
    }
    if (m_autoRunAction)
        m_autoRunAction->setEnabled(!busy && m_modelPanel->isVisible());
    if (m_ocrSkipButton)
        m_ocrSkipButton->setEnabled(imageLoaded && !m_inferenceRunning &&
                                    !m_batchRunning && !m_sidecarBlocked);
    if (auto* finish = findChild<QAction*>(
                QStringLiteral("qAnyShortcut_auto_labeling_finish_object")))
        finish->setEnabled(imageLoaded && !m_inferenceRunning);
#ifdef HAS_OPENCV_FACE_CAPTURE
    if (auto* action = findChild<QAction*>(
                QStringLiteral("AnnotationVisualizationVideoAction")))
        action->setEnabled(imageLoaded && !m_inferenceRunning &&
                           !m_batchRunning);
#endif
    const bool multipleFiles = m_files && m_files->count() > 1;
    if (QAction* manager =
                findChild<QAction*>(QStringLiteral("qAnyShortcut_edit_shapes")))
        manager->setEnabled(imageLoaded && m_files->count() > 0 &&
                            !m_inferenceRunning && !m_batchRunning);
    if (m_nextAction) m_nextAction->setEnabled(multipleFiles);
    if (m_previousAction) m_previousAction->setEnabled(multipleFiles);
    if (m_nextUncheckedAction) m_nextUncheckedAction->setEnabled(multipleFiles);
    if (m_previousUncheckedAction)
        m_previousUncheckedAction->setEnabled(multipleFiles);
    for (QAction* action :
         {m_clearCheckedAction, m_toggleCheckedAction, m_failCheckedAction})
        if (action) action->setEnabled(imageLoaded && !m_sidecarBlocked);
    if (m_saveAction)
        m_saveAction->setEnabled(imageLoaded && !m_sidecarBlocked);
    if (m_saveAsAction)
        m_saveAsAction->setEnabled(imageLoaded && !m_sidecarBlocked);
    if (m_deleteLabelFileAction) {
        bool sidecarExists = false;
        for (const QString& candidate : sidecarCandidates(m_imagePath))
            sidecarExists |= QFileInfo::exists(candidate);
        m_deleteLabelFileAction->setEnabled(imageLoaded && !m_sidecarBlocked &&
                                            sidecarExists);
    }
    if (m_autoRunAction)
        m_autoRunAction->setEnabled(m_modelPanel && m_modelPanel->isVisible() &&
                                    !busy);
    for (QAction* action :
         {m_zoomInAction, m_zoomOutAction, m_zoomOriginalAction,
          m_fitWindowAction, m_fitWidthAction}) {
        if (action) action->setEnabled(imageLoaded);
    }
    if (m_zoomWidget) m_zoomWidget->setEnabled(imageLoaded);
    const bool shapesPresent =
            imageLoaded && m_canvas && !m_canvas->shapes().isEmpty();
    if (m_loopThroughLabelsAction)
        m_loopThroughLabelsAction->setEnabled(imageLoaded);
    if (m_loopSelectLabelsAction)
        m_loopSelectLabelsAction->setEnabled(imageLoaded);
    if (m_selectToggleShapesAction)
        m_selectToggleShapesAction->setEnabled(shapesPresent);
}

QString AnnotationWindow::modelCacheDirectory(const QString& task) const {
    const auto resolve = [](auto getCache, auto freeCache) -> QString {
        char* cache = getCache();
        if (!cache) return QString();
        const QString path = QString::fromUtf8(cache);
        freeCache(cache);
        return path;
    };
    if (task == QStringLiteral("groundingdino") ||
        task == QStringLiteral("upn") || task == QStringLiteral("openvision") ||
        task == QStringLiteral("grounding-sam2") ||
        task == QStringLiteral("grounding-sam")) {
        return resolve(aicore_grounding_model_cache_dir,
                       aicore_grounding_free_buffer);
    }
    if (task == QStringLiteral("florence2"))
        return resolve(aicore_vision_language_model_cache_dir,
                       aicore_vision_language_free_buffer);
    if (task == QStringLiteral("attribute"))
        return resolve(aicore_attribute_model_cache_dir,
                       aicore_attribute_free_buffer);
    if (task.startsWith(QStringLiteral("depth")))
        return resolve(aicore_depth_model_cache_dir, aicore_depth_free_buffer);
    if (task == QStringLiteral("deeplsd"))
        return resolve(aicore_deeplsd_model_cache_dir,
                       aicore_deeplsd_free_buffer);
    if (task == QStringLiteral("aliked"))
        return resolve(aicore_aliked_model_cache_dir,
                       aicore_aliked_free_buffer);
    if (task.startsWith(QStringLiteral("sam3-")))
        return resolve(aicore_sam3_model_cache_dir, aicore_sam3_free_buffer);
    if (task.startsWith(QStringLiteral("rfdetr-")))
        return resolve(aicore_rfdetr_model_cache_dir,
                       aicore_rfdetr_free_buffer);
    if (task.startsWith(QStringLiteral("dfine-")))
        return resolve(aicore_dfine_model_cache_dir, aicore_dfine_free_buffer);
    if (task == QStringLiteral("rmbg"))
        return resolve(aicore_rmbg_model_cache_dir, aicore_rmbg_free_buffer);
    if (task == QStringLiteral("gkd"))
        return resolve(aicore_gkd_model_cache_dir, aicore_gkd_free_buffer);
    if (task == QStringLiteral("facedetect"))
        return resolve(aicore_facedetect_model_cache_dir,
                       aicore_facedetect_free_buffer);
    if (task == QStringLiteral("ocr"))
        return resolve(aicore_ocr_model_cache_dir, aicore_ocr_free_buffer);
    if (task == QStringLiteral("ram") || task == QStringLiteral("ram-caption"))
        return resolve(aicore_tagging_model_cache_dir,
                       aicore_tagging_free_buffer);
    if (task == QStringLiteral("relate"))
        return resolve(aicore_relation_model_cache_dir,
                       aicore_relation_free_buffer);
    if (task == WeVisOneLabeling::prefix())
        return resolve(aicore_wevisone_model_cache_dir,
                       aicore_wevisone_free_buffer);
    if (task == QStringLiteral("remote-server") ||
        task == QStringLiteral("grounding_dino_api"))
        return QString();
    return resolve(aicore_yolo_model_cache_dir, aicore_yolo_free_buffer);
}

void AnnotationWindow::showOverview() {
    if (m_imagePath.isEmpty() || m_files->count() == 0) return;
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("AnnotationOverviewDialog"));
    dialog.setWindowTitle(tr("Overview"));
    dialog.resize(960, 480);
    auto* layout = new QVBoxLayout(&dialog);
    auto* range = new QHBoxLayout;
    auto* from = new QSpinBox(&dialog);
    auto* to = new QSpinBox(&dialog);
    from->setObjectName(QStringLiteral("AnnotationOverviewFrom"));
    to->setObjectName(QStringLiteral("AnnotationOverviewTo"));
    from->setRange(1, m_files->count());
    to->setRange(1, m_files->count());
    to->setValue(m_files->count());
    range->addWidget(new QLabel(tr("Start"), &dialog));
    range->addWidget(from);
    range->addWidget(new QLabel(tr("End"), &dialog));
    range->addWidget(to);
    range->addStretch();
    auto* exportCsv = new QPushButton(tr("Export CSV"), &dialog);
    exportCsv->setObjectName(QStringLiteral("AnnotationOverviewExportCsv"));
    range->addWidget(exportCsv);
    layout->addLayout(range);
    auto* summary = new QLabel(&dialog);
    summary->setObjectName(QStringLiteral("AnnotationOverviewSummary"));
    layout->addWidget(summary);
    auto* errors = new QLabel(&dialog);
    errors->setObjectName(QStringLiteral("AnnotationOverviewError"));
    errors->setWordWrap(true);
    layout->addWidget(errors);
    auto* table = new QTableWidget(&dialog);
    table->setObjectName(QStringLiteral("AnnotationOverviewTable"));
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->horizontalHeader()->setSectionResizeMode(
            QHeaderView::ResizeToContents);
    layout->addWidget(table);
    // Shape.get_supported_shape at the pinned upstream revision, in order.
    const QStringList types{
            QStringLiteral("polygon"),  QStringLiteral("rectangle"),
            QStringLiteral("rotation"), QStringLiteral("quadrilateral"),
            QStringLiteral("point"),    QStringLiteral("line"),
            QStringLiteral("circle"),   QStringLiteral("linestrip"),
            QStringLiteral("cuboid")};
    const auto refresh = [&, this] {
        QMap<QString, QVector<int>> counts;
        int labeled = 0;
        QStringList failures;
        for (int i = from->value() - 1; i < to->value(); ++i) {
            const QString image =
                    m_files->item(i)->data(Qt::UserRole).toString();
            QVector<AnnotationShape> shapes;
            if (image == m_imagePath) {
                shapes = m_canvas->shapes();
            } else {
                QFile file(sidecarPathFor(image));
                if (file.exists()) {
                    QJsonParseError error;
                    const bool opened = file.open(QIODevice::ReadOnly);
                    const auto document = QJsonDocument::fromJson(
                            opened ? file.readAll() : QByteArray(), &error);
                    if (!opened || error.error != QJsonParseError::NoError ||
                        !document.isObject()) {
                        failures.append(tr("Unable to read annotation: %1")
                                                .arg(file.fileName()));
                        continue;
                    }
                    for (const auto& value :
                         document.object()
                                 .value(QStringLiteral("shapes"))
                                 .toArray()) {
                        const auto object = value.toObject();
                        if (!object.contains(QStringLiteral("label")) ||
                            !object.contains(QStringLiteral("shape_type")))
                            continue;
                        AnnotationShape shape;
                        shape.label = object.value(QStringLiteral("label"))
                                              .toString();
                        shape.type = object.value(QStringLiteral("shape_type"))
                                             .toString();
                        shapes.append(shape);
                    }
                }
            }
            bool hasLabels = false;
            for (const auto& shape : shapes) {
                const int column = types.indexOf(shape.type);
                if (column < 0) continue;
                if (!counts.contains(shape.label))
                    counts.insert(shape.label, QVector<int>(types.size(), 0));
                ++counts[shape.label][column];
                hasLabels = true;
            }
            labeled += hasLabels;
        }
        const int total = to->value() - from->value() + 1;
        summary->setText(tr("Total Images: %1 | Labeled Images: %2 | Unlabeled "
                            "Images: %3")
                                 .arg(total)
                                 .arg(labeled)
                                 .arg(total - labeled));
        summary->setProperty("total", total);
        summary->setProperty("labeled", labeled);
        summary->setProperty("unlabeled", total - labeled);
        errors->setText(failures.join(QLatin1Char('\n')));
        errors->setVisible(!failures.isEmpty());
        exportCsv->setEnabled(failures.isEmpty());
        QStringList headers{tr("Label")};
        headers += types;
        headers.append(tr("Total"));
        table->setColumnCount(headers.size());
        table->setHorizontalHeaderLabels(headers);
        table->setRowCount(counts.size() + 1);
        QVector<int> totals(types.size(), 0);
        int row = 0;
        const auto populate = [&](int r, const QString& label,
                                  const QVector<int>& values) {
            table->setItem(r, 0, new QTableWidgetItem(label));
            int sum = 0;
            for (int c = 0; c < values.size(); ++c) {
                sum += values[c];
                table->setItem(
                        r, c + 1,
                        new QTableWidgetItem(QString::number(values[c])));
            }
            table->setItem(r, values.size() + 1,
                           new QTableWidgetItem(QString::number(sum)));
        };
        for (auto it = counts.cbegin(); it != counts.cend(); ++it) {
            populate(row++, it.key(), it.value());
            for (int c = 0; c < types.size(); ++c) totals[c] += it.value()[c];
        }
        populate(row, tr("Total"), totals);
    };
    connect(from, QOverload<int>::of(&QSpinBox::valueChanged), &dialog,
            [&](int value) {
                to->setMinimum(value);
                refresh();
            });
    connect(to, QOverload<int>::of(&QSpinBox::valueChanged), &dialog,
            [&](int value) {
                from->setMaximum(value);
                refresh();
            });
    connect(m_canvas, &AnnotationCanvas::shapesChanged, &dialog, refresh);
    connect(exportCsv, &QPushButton::clicked, &dialog, [&] {
        const QString path = QFileDialog::getSaveFileName(
                &dialog, tr("Export CSV"), QStringLiteral("label_infos.csv"),
                tr("CSV files (*.csv)"));
        if (path.isEmpty()) return;
        QString error;
        if (!exportOverviewCsv(path, &error))
            QMessageBox::warning(&dialog, tr("Export CSV"), error);
    });
    refresh();
    dialog.exec();
}

bool AnnotationWindow::exportOverviewCsv(const QString& path,
                                         QString* errorOut) {
    if (errorOut) errorOut->clear();
    const auto* dialog =
            findChild<QDialog*>(QStringLiteral("AnnotationOverviewDialog"));
    const auto* table =
            dialog ? dialog->findChild<QTableWidget*>(
                             QStringLiteral("AnnotationOverviewTable"))
                   : nullptr;
    const auto* errors = dialog ? dialog->findChild<QLabel*>(QStringLiteral(
                                          "AnnotationOverviewError"))
                                : nullptr;
    if (!table || (errors && !errors->text().isEmpty())) {
        if (errorOut)
            *errorOut = tr("Overview data is unavailable or incomplete.");
        return false;
    }
    QByteArray bytes;
    for (int row = -1; row < table->rowCount(); ++row) {
        QStringList cells;
        for (int col = 0; col < table->columnCount(); ++col) {
            const auto* item = row < 0 ? table->horizontalHeaderItem(col)
                                       : table->item(row, col);
            QString text = item ? item->text() : QString();
            if (text.contains(QLatin1Char(',')) ||
                text.contains(QLatin1Char('"')) ||
                text.contains(QLatin1Char('\r')) ||
                text.contains(QLatin1Char('\n'))) {
                text.replace(QStringLiteral("\""), QStringLiteral("\"\""));
                text = QLatin1Char('"') + text + QLatin1Char('"');
            }
            cells.append(text);
        }
        bytes += cells.join(QLatin1Char(',')).toUtf8() + "\r\n";
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() ||
        !file.commit()) {
        if (errorOut)
            *errorOut = tr("Unable to export CSV: %1").arg(file.errorString());
        return false;
    }
    return true;
}

bool AnnotationWindow::importCustomModelRecipe(const QString& yamlPath,
                                               QString* errorOut) {
    if (errorOut) errorOut->clear();
    const auto reject = [&](const QString& error) {
        if (errorOut) *errorOut = error;
        return false;
    };
    if (m_inferenceRunning || m_remoteInferenceRunning || m_batchRunning)
        return reject(
                tr("Wait for prediction to finish before importing a model."));
    QFile yaml(yamlPath);
    if (!yaml.open(QIODevice::ReadOnly))
        return reject(
                tr("Unable to read model recipe: %1").arg(yaml.errorString()));
    const auto parsed = parseAnnotationYaml(QString::fromUtf8(yaml.readAll()));
    if (!parsed.error.isEmpty()) return reject(parsed.error);
    if (parsed.root.type != AnnotationYamlNode::Mapping)
        return reject(tr("The model recipe must be a YAML mapping."));
    const auto node = [&](const QString& key) {
        for (const auto& entry : parsed.root.mapping)
            if (entry.first == key) return entry.second;
        return AnnotationYamlNode{};
    };
    const QString type =
            node(QStringLiteral("type")).scalar.trimmed().toLower();
    QString task;
    QString prefix;
    const auto yolo =
            QRegularExpression(
                    QStringLiteral("^(yolov5|yolov6|yolov7|yolov8|yolov9|"
                                   "yolov10|yolo11|yolo12|yolo26)(?:_(det|seg|"
                                   "obb|pose|cls))?$"))
                    .match(type);
    if (yolo.hasMatch()) {
        prefix = yolo.captured(1);
        const QString mode = yolo.captured(2);
        task = mode == QStringLiteral("seg")   ? QStringLiteral("segment")
               : mode == QStringLiteral("cls") ? QStringLiteral("classify")
               : mode.isEmpty() || mode == QStringLiteral("det")
                       ? QStringLiteral("detect")
                       : mode;
    } else if (type == QStringLiteral("rfdetr") ||
               type == QStringLiteral("rfdetr_seg")) {
        task = type.endsWith(QStringLiteral("_seg"))
                       ? QStringLiteral("rfdetr-segment")
                       : QStringLiteral("rfdetr-detect");
    } else if ((type == QStringLiteral("yolox_dwpose") ||
                type == QStringLiteral("rtmdet_pose"))) {
        task = QStringLiteral("dfine-pose");
        prefix = type == QStringLiteral("rtmdet_pose")
                         ? QStringLiteral("rtmdet_m_coco_person-")
                         : QStringLiteral("yolox_l-");
    } else if (type == QStringLiteral("internimage_cls")) {
        task = QStringLiteral("dfine-classify");
        prefix = QStringLiteral("internimage_l_22kto1k_384-");
    } else if (type == QStringLiteral("clrnet")) {
        task = QStringLiteral("dfine-lane");
        prefix = QStringLiteral("clrnet_tusimple_r18-");
    } else if (type == QStringLiteral("dfine") ||
               type == QStringLiteral("dfine_seg")) {
        task = type.endsWith(QStringLiteral("_seg"))
                       ? QStringLiteral("dfine-segment")
                       : QStringLiteral("dfine-detect");
        prefix = QStringLiteral("dfine");
    } else if (type == QStringLiteral("rtdetr") ||
               type == QStringLiteral("rtdetrv2")) {
        task = QStringLiteral("dfine-detect");
        prefix = type == QStringLiteral("rtdetr") ? QStringLiteral("rtdetr_")
                                                  : type;
    } else if (type == QStringLiteral("geco")) {
        task = QStringLiteral("sam3-count");
        prefix = QStringLiteral("geco-sam-hq-vit-h-");
    } else if (type == QStringLiteral("segment_anything") ||
               type == QStringLiteral("sam_hq") ||
               type == QStringLiteral("sam_med2d") ||
               type == QStringLiteral("edge_sam") ||
               type == QStringLiteral("efficientvit_sam") ||
               type == QStringLiteral("segment_anything_2") ||
               type == QStringLiteral("segment_anything_3")) {
        task = QStringLiteral("sam3-pvs");
        prefix = type == QStringLiteral("segment_anything")
                         ? QStringLiteral("sam-vit-")
                 : type == QStringLiteral("sam_hq") ? QStringLiteral("sam-hq-")
                 : type == QStringLiteral("edge_sam")
                         ? QStringLiteral("edge-sam-")
                 : type == QStringLiteral("sam_med2d")
                         ? QStringLiteral("sam-med2d-")
                 : type == QStringLiteral("segment_anything_2")
                         ? QStringLiteral("sam2")
                         : QStringLiteral("sam3-");
        if (type == QStringLiteral("efficientvit_sam")) {
            const QString variant =
                    (node(QStringLiteral("name")).scalar + QLatin1Char(' ') +
                     QFileInfo(node(QStringLiteral("model_path")).scalar)
                             .fileName())
                            .toLower();
            const bool l0 = variant.contains(QStringLiteral("l0"));
            const bool l1 = variant.contains(QStringLiteral("l1"));
            if (l0 == l1)
                return reject(
                        tr("EfficientViT-SAM recipes must identify exactly "
                           "one L0 or L1 variant in name or model_path."));
            prefix = l0 ? QStringLiteral("efficientvit-sam-l0-")
                        : QStringLiteral("efficientvit-sam-l1-");
        }
    } else if (type == QStringLiteral("grounding_dino")) {
        task = QStringLiteral("groundingdino");
    } else if (type == QStringLiteral("upn")) {
        task = QStringLiteral("upn");
        prefix = QStringLiteral("upn-large-");
    } else if (type == QStringLiteral("grounding_sam") ||
               type == QStringLiteral("grounding_sam2")) {
        task = type == QStringLiteral("grounding_sam")
                       ? QStringLiteral("grounding-sam")
                       : QStringLiteral("grounding-sam2");
    } else if (type == QStringLiteral("open_vision")) {
        task = QStringLiteral("openvision");
    } else if (type == QStringLiteral("ppocr_v4") ||
               type == QStringLiteral("ppocr_v5") ||
               type == QStringLiteral("ppocr_v6")) {
        task = QStringLiteral("ocr");
        prefix = type == QStringLiteral("ppocr_v4")
                         ? QString()
                         : QStringLiteral("ppocrv") + type.right(1);
    } else if (type == QStringLiteral("ram") ||
               type == QStringLiteral("ram_plus")) {
        task = QStringLiteral("ram");
        prefix = type + QLatin1Char('_');
    } else if (type == QStringLiteral("rmbg")) {
        task = QStringLiteral("rmbg");
    } else if (type == QStringLiteral("scrfd")) {
        task = QStringLiteral("facedetect");
        prefix = QStringLiteral("scrfd");
    } else if (type == QStringLiteral("florence2")) {
        task = QStringLiteral("florence2");
    } else if (type == QStringLiteral("yolov5_sam")) {
        task = QStringLiteral("yolov5-sam-mobile");
    } else if (type == QStringLiteral("depth_anything_v2")) {
        task = QStringLiteral("depth");
        prefix = QStringLiteral("depth-anything-v2-");
    } else {
        return reject(tr("Unsupported model recipe type '%1': native AICore "
                         "inference has no binding for this family.")
                              .arg(type));
    }
    QString path = node((type == QStringLiteral("yolox_dwpose") ||
                         type == QStringLiteral("rtmdet_pose"))
                                ? QStringLiteral("det_model_path")
                                : QStringLiteral("model_path"))
                           .scalar.trimmed();
    if (path.isEmpty())
        return reject(
                tr("The model recipe needs a local GGUF model_path; native "
                   "AICore cannot load ONNX, engine, or PyTorch weights."));
    if (QFileInfo(path).isRelative())
        path = QFileInfo(yamlPath).absoluteDir().filePath(path);
    if (QFileInfo(path).suffix().compare(QStringLiteral("gguf"),
                                         Qt::CaseInsensitive) != 0)
        return reject(tr("Native AICore requires GGUF weights; model_path '%1' "
                         "is not a GGUF file (ONNX, engine, and PyTorch "
                         "weights are unsupported).")
                              .arg(path));
    if (!QFileInfo(path).isReadable() ||
        !ecvAssetIntegrity::isVerified(
                path, {}, 64 * 1024, true,
                ecvAssetIntegrity::OnMiss::CheapChecksOnly))
        return reject(tr("model_path '%1' must be a readable, verified GGUF "
                         "file of at least 64 KiB.")
                              .arg(path));
    if ((type == QStringLiteral("yolox_dwpose") ||
         type == QStringLiteral("rtmdet_pose"))) {
        const auto* pipeline = aicore_dfine_pose_pipeline_by_detector(
                QFileInfo(path).fileName().toUtf8().constData());
        QString posePath =
                node(QStringLiteral("pose_model_path")).scalar.trimmed();
        if (QFileInfo(posePath).isRelative())
            posePath = QFileInfo(yamlPath).absoluteDir().filePath(posePath);
        if (!pipeline || posePath.isEmpty() ||
            !QFileInfo(posePath).isReadable() ||
            QFileInfo(posePath).canonicalFilePath() !=
                    QFileInfo(
                            QFileInfo(path).absoluteDir().filePath(
                                    QString::fromUtf8(pipeline->pose_filename)))
                            .canonicalFilePath())
            return reject(
                    tr("This pose recipe requires the catalog's matching "
                       "pose_model_path beside its detector GGUF."));
    }
    QString clipImagePath, clipTextPath;
    const bool chineseClip = type == QStringLiteral("edge_sam") &&
                             node(QStringLiteral("model_type")).scalar ==
                                     QStringLiteral("cn_clip");
    if (chineseClip) {
        if (node(QStringLiteral("model_arch")).scalar !=
            QStringLiteral("ViT-B-16"))
            return reject(tr("Chinese-CLIP requires model_arch ViT-B-16."));
        const auto clipPath = [&](const QString& key, int role) {
            QString value = node(key).scalar.trimmed();
            if (value.isEmpty()) return QString();
            if (QFileInfo(value).isRelative())
                value = QFileInfo(yamlPath).absoluteDir().filePath(value);
            if (aicore_dfine_model_clip_role(
                        QFileInfo(value).fileName().toUtf8().constData()) !=
                        role ||
                !QFileInfo(value).isReadable() ||
                !ecvAssetIntegrity::isVerified(
                        value, {}, 64 * 1024, true,
                        ecvAssetIntegrity::OnMiss::CheapChecksOnly))
                return QString();
            return QFileInfo(value).canonicalFilePath();
        };
        clipImagePath = clipPath(QStringLiteral("img_model_path"), 1);
        clipTextPath = clipPath(QStringLiteral("txt_model_path"), 2);
        if (clipImagePath.isEmpty() || clipTextPath.isEmpty())
            return reject(
                    tr("Chinese-CLIP requires verified native image and "
                       "text GGUF files in img_model_path and "
                       "txt_model_path."));
    }
    // Project upstream adapter types onto the existing native catalog. Never
    // fabricate a template, architecture, dependency, or downloadable binding.
    const auto compatible = [&](const Model& model) {
        return model.localPath.isEmpty() && model.task == task &&
               (prefix.isEmpty() || model.filename.startsWith(prefix)) &&
               (type != QStringLiteral("ppocr_v4") ||
                model.filename.startsWith(QStringLiteral("ppocr-rec-")) ||
                model.filename.startsWith(QStringLiteral("ppocrv4-"))) &&
               (type != QStringLiteral("ram") ||
                !model.filename.startsWith(QStringLiteral("ram_plus_"))) &&
               (type != QStringLiteral("segment_anything_3") ||
                model.supportsText);
    };
    auto base = std::find_if(
            m_models.cbegin(), m_models.cend(), [&](const Model& model) {
                return compatible(model) &&
                       model.filename == QFileInfo(path).fileName();
            });
    const bool knownFilename = std::any_of(
            m_models.cbegin(), m_models.cend(), [&](const Model& model) {
                return model.localPath.isEmpty() &&
                       model.filename == QFileInfo(path).fileName();
            });
    if (base == m_models.cend() && !knownFilename)
        base = std::find_if(m_models.cbegin(), m_models.cend(), compatible);
    if (base == m_models.cend())
        return reject(tr("Model recipe type '%1' has no compatible native "
                         "catalog template in this build.")
                              .arg(type));
    float confidence = base->confDefault;
    float iou = base->iouDefault;
    const auto threshold = [&](const QString& key, float& value) {
        const auto entry = node(key);
        if (entry.type == AnnotationYamlNode::Null) return true;
        bool ok = false;
        const float number = entry.scalar.toFloat(&ok);
        if (!ok || !std::isfinite(number) || number < 0 || number > 1)
            return false;
        value = number;
        return true;
    };
    // Frozen UPN initializes score from iou_threshold and NMS from
    // conf_threshold; the interactive controls then use their actual names.
    const QString confidenceKey =
            task == QStringLiteral("upn") ? QStringLiteral("iou_threshold")
            : node(QStringLiteral("conf_threshold")).type !=
                            AnnotationYamlNode::Null
                    ? QStringLiteral("conf_threshold")
                    : QStringLiteral("score_threshold");
    const QString iouKey = task == QStringLiteral("upn")
                                   ? QStringLiteral("conf_threshold")
                                   : QStringLiteral("iou_threshold");
    if (!threshold(confidenceKey, confidence) || !threshold(iouKey, iou))
        return reject(
                tr("Recipe confidence and IoU thresholds must be numbers "
                   "between 0 and 1."));
    QStringList classes;
    const auto classNode = node(QStringLiteral("classes"));
    if (classNode.type != AnnotationYamlNode::Null) {
        if (classNode.type != AnnotationYamlNode::Sequence &&
            classNode.type != AnnotationYamlNode::Mapping)
            return reject(
                    tr("Recipe classes must be a list or an index-to-name "
                       "mapping."));
        const auto append = [&](const AnnotationYamlNode& item) {
            if (item.type != AnnotationYamlNode::Scalar ||
                item.scalar.isEmpty())
                return false;
            if (chineseClip || !classes.contains(item.scalar))
                classes.append(item.scalar);
            return true;
        };
        for (const auto& item : classNode.sequence)
            if (!append(item))
                return reject(
                        tr("Recipe classes must contain non-empty names."));
        for (const auto& item : classNode.mapping)
            if (!append(item.second))
                return reject(
                        tr("Recipe classes must contain non-empty names."));
    }
    QString name = node(QStringLiteral("display_name")).scalar.trimmed();
    if (name.isEmpty()) name = node(QStringLiteral("name")).scalar.trimmed();
    if (name.isEmpty()) name = QFileInfo(yamlPath).completeBaseName();
    const QString family = base->family;
    const QString filename = base->filename;
    const QString imported = addCustomModel(path, family, filename, name);
    if (imported.isEmpty()) return reject(tr("Cannot import model"));
    for (auto& model : m_models) {
        if (model.family != imported) continue;
        model.confDefault = confidence;
        model.iouDefault = iou;
        model.recipeClasses = classes;
        model.clipImageModelPath = clipImagePath;
        model.clipTextModelPath = clipTextPath;
        break;
    }
    saveCustomModels();
    m_model->setCurrentText(imported);
    refreshQuantizations();
    return true;
}

QString AnnotationWindow::addCustomModel(const QString& path,
                                         const QString& family,
                                         const QString& filename,
                                         const QString& displayName) {
    const QFileInfo file(path);
    // Keep unavailable references visible so they can be located or removed.
    if (path.isEmpty()) return {};
    const QString canonical =
            file.exists() ? file.canonicalFilePath() : file.absoluteFilePath();
    for (const auto& model : m_models)
        if (model.localPath == canonical && model.templateFamily == family &&
            model.filename == filename &&
            model.recipeDisplayName == displayName)
            return model.family;
    const auto base = std::find_if(
            m_models.cbegin(), m_models.cend(), [&](const Model& model) {
                return model.localPath.isEmpty() && model.family == family &&
                       model.filename == filename;
            });
    if (base == m_models.cend()) return {};
    Model model = *base;
    model.localPath = canonical;
    model.templateFamily = family;
    model.recipeDisplayName = displayName;
    const QString title = displayName.isEmpty()
                                  ? tr("Custom: %1 [%2 / %3]")
                                            .arg(canonical, family, filename)
                                  : displayName;
    model.family = title;
    for (int suffix = 2; m_model->findText(model.family) >= 0; ++suffix)
        model.family = QStringLiteral("%1 (%2)").arg(title).arg(suffix);
    model.url.clear();
    model.digestHex.clear();
    m_models.append(model);
    m_model->addItem(model.family);
    return model.family;
}

void AnnotationWindow::saveCustomModels() const {
    QVariantList references;
    for (const auto& model : m_models) {
        if (model.localPath.isEmpty()) continue;
        QVariantMap reference;
        reference.insert(QStringLiteral("path"), model.localPath);
        reference.insert(QStringLiteral("family"), model.templateFamily);
        reference.insert(QStringLiteral("filename"), model.filename);
        reference.insert(QStringLiteral("displayName"),
                         model.recipeDisplayName);
        reference.insert(QStringLiteral("confidence"), model.confDefault);
        reference.insert(QStringLiteral("iou"), model.iouDefault);
        reference.insert(QStringLiteral("classes"), model.recipeClasses);
        reference.insert(QStringLiteral("clipImagePath"),
                         model.clipImageModelPath);
        reference.insert(QStringLiteral("clipTextPath"),
                         model.clipTextModelPath);
        references.append(reference);
    }
    QSettings().setValue(QStringLiteral("qAnyLabeling/customModels"),
                         references);
}

void AnnotationWindow::populateModels() {
    m_model->addItem(tr("No Model"));
    for (int i = 0; i < aicore_model_count(AICORE_MODEL_FAMILY_DEPTH); ++i) {
        const aicore_model_entry* entry =
                aicore_model_at(AICORE_MODEL_FAMILY_DEPTH, i);
        if (!entry || !entry->filename || !entry->role ||
            (QString::fromLatin1(entry->role) != QStringLiteral("depth") &&
             !QString::fromUtf8(entry->filename)
                      .contains(QStringLiteral("nested-anyview"))))
            continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = model.filename.contains(QStringLiteral("nested-anyview"))
                             ? QStringLiteral("depth-nested")
                             : QStringLiteral("depth");
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (const aicore_model_family family :
         {AICORE_MODEL_FAMILY_DEEPLSD, AICORE_MODEL_FAMILY_ALIKED}) {
        for (int i = 0; i < aicore_model_count(family); ++i) {
            const aicore_model_entry* entry = aicore_model_at(family, i);
            if (!entry || !entry->filename) continue;
            Model model;
            model.filename = QString::fromUtf8(entry->filename);
            model.url = QString::fromUtf8(
                    entry->download_url ? entry->download_url : "");
            model.quant = quantization(model.filename);
            model.task = family == AICORE_MODEL_FAMILY_DEEPLSD
                                 ? QStringLiteral("deeplsd")
                                 : QStringLiteral("aliked");
            model.family = modelFamily(model.filename);
            m_models.append(model);
            if (m_model->findText(model.family) < 0)
                m_model->addItem(model.family);
        }
    }
    for (int i = 0; i < aicore_yolo_model_count(AICORE_YOLO_ROLE_ANY); ++i) {
        const aicore_yolo_model_entry* entry =
                aicore_yolo_model_at(i, AICORE_YOLO_ROLE_ANY);
        if (!entry || !entry->filename) continue;
        if (QString::fromUtf8(entry->filename)
                    .startsWith(QStringLiteral("reid-")))
            continue;
        const QString task =
                QString::fromLatin1(entry->task ? entry->task : "");
        if (task != QStringLiteral("detect") &&
            task != QStringLiteral("segment") &&
            task != QStringLiteral("semantic") &&
            task != QStringLiteral("pose") && task != QStringLiteral("obb") &&
            task != QStringLiteral("classify"))
            continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        const bool yoloe = model.filename.startsWith(QStringLiteral("yoloe-"));
        const bool world = model.filename.contains(QStringLiteral("-world"));
        model.task = yoloe   ? QStringLiteral("yoloe")
                     : world ? QStringLiteral("world")
                             : task;
        model.confDefault = entry->confidence_threshold;
        model.iouDefault =
                entry->end2end && !yoloe ? -1.0f : entry->iou_threshold;
        model.supportsText = entry->text_input &&
                             !model.filename.contains(QStringLiteral("-pf-"));
        model.family = modelFamily(model.filename);
        if (task == QStringLiteral("classify") &&
            model.family.endsWith(QStringLiteral("-attention-f16")))
            model.family.chop(QStringLiteral("-attention-f16").size());
        if (task == QStringLiteral("detect")) {
            for (const QString& family : {QStringLiteral("yolo12n-source"),
                                          QStringLiteral("yolo12s-source"),
                                          QStringLiteral("yolo12x-source")}) {
                if (model.family.startsWith(family + QLatin1Char('-'))) {
                    model.family = family;
                    break;
                }
            }
        }
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    const auto mobileDetector = std::find_if(
            m_models.cbegin(), m_models.cend(), [](const Model& model) {
                return model.filename ==
                               QStringLiteral("yolov5s-source-f32.gguf") &&
                       model.task == QStringLiteral("detect");
            });
    const auto* mobileSam =
            aicore_sam3_model_by_filename("sam-mobile-source-f32.gguf");
    if (mobileDetector != m_models.cend() && mobileSam) {
        Model model = *mobileDetector;
        model.family = QStringLiteral("YOLOv5s-MobileSAM (ViT-Huge)");
        model.task = QStringLiteral("yolov5-sam-mobile");
        model.segmenterFilename = QString::fromUtf8(mobileSam->filename);
        model.groundingOutputDefault = QStringLiteral("polygon");
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_yolo_tracking_pipeline_count(); ++i) {
        const auto* recipe = aicore_yolo_tracking_pipeline_at(i);
        const auto* entry =
                aicore_yolo_model_by_filename(recipe->detector_filename);
        if (!entry) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = QString::fromUtf8(recipe->id);
        model.family = QString::fromUtf8(recipe->display_name);
        model.confDefault = entry->confidence_threshold;
        model.iouDefault = entry->iou_threshold;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_rfdetr_model_count(); ++i) {
        const aicore_rfdetr_model_entry* entry = aicore_rfdetr_model_at(i);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.confDefault = entry->confidence_threshold;
        model.task = entry->segmentation_capable
                             ? QStringLiteral("rfdetr-segment")
                             : QStringLiteral("rfdetr-detect");
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_dfine_model_count(); ++i) {
        const aicore_dfine_model_entry* entry = aicore_dfine_model_at(i);
        if (!entry || !entry->filename ||
            aicore_dfine_model_is_pose(entry->filename) ||
            aicore_dfine_model_clip_role(entry->filename))
            continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = QStringLiteral("f32");
        model.confDefault = entry->confidence_threshold;
        model.task = aicore_dfine_model_is_classification(entry->filename)
                             ? QStringLiteral("dfine-classify")
                     : aicore_dfine_model_is_lane(entry->filename)
                             ? QStringLiteral("dfine-lane")
                     : aicore_dfine_pose_pipeline_by_detector(entry->filename)
                             ? QStringLiteral("dfine-pose")
                     : aicore_dfine_model_has_oriented_boxes(entry->filename)
                             ? QStringLiteral("dfine-obb")
                     : entry->segmentation_capable
                             ? QStringLiteral("dfine-segment")
                             : QStringLiteral("dfine-detect");
        if (entry->segmentation_capable) {
            model.iouDefault = 0.7f;
            model.groundingOutputDefault = QStringLiteral("polygon");
        }
        if (model.filename.startsWith(QStringLiteral("damo_yolo_")) ||
            model.filename.startsWith(QStringLiteral("yolox_")) ||
            model.filename.startsWith(QStringLiteral("yolo_nas_")) ||
            (model.filename.startsWith(QStringLiteral("rtdetr_")) &&
             !model.filename.startsWith(QStringLiteral("rtdetr_r50-"))))
            model.iouDefault = 0.45f;
        model.family = QString::fromUtf8(entry->display_name);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_sam3_model_count(); ++i) {
        const aicore_sam3_model_entry* entry = aicore_sam3_model_at(i);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        const bool geco = model.filename.startsWith(QStringLiteral("geco-"));
        model.task = geco ? QStringLiteral("sam3-count")
                          : QStringLiteral("sam3-pvs");
        model.supportsText = entry->visual_only == 0;
        model.family = geco ? QStringLiteral("GeCo SAM-HQ ViT-H")
                            : modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_rmbg_model_count(); ++i) {
        const aicore_rmbg_model_entry* entry = aicore_rmbg_model_at(i);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = QStringLiteral("rmbg");
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_gkd_model_count(); ++i) {
        const aicore_gkd_model_entry* entry = aicore_gkd_model_at(i);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = QStringLiteral("gkd");
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int i = 0; i < aicore_facedetect_detector_model_count(); ++i) {
        const aicore_facedetect_model_entry* entry =
                aicore_facedetect_detector_model_at(i);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = QStringLiteral("default");
        model.task = QStringLiteral("facedetect");
        model.family = QFileInfo(model.filename).completeBaseName();
        model.confDefault = entry->conf_threshold;
        model.iouDefault = entry->iou_threshold;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    m_faceLandmark->addItem(tr("5 landmarks"), QString());
    for (int i = 0; i < aicore_facedetect_landmark_model_count(); ++i) {
        const aicore_facedetect_model_entry* entry =
                aicore_facedetect_landmark_model_at(i);
        if (!entry || !entry->filename) continue;
        m_faceLandmark->addItem(
                QString::fromUtf8(entry->display_name ? entry->display_name
                                                      : entry->filename),
                QString::fromUtf8(entry->filename));
    }
    // PP-OCR text detection + recognition: the picker lists the rec GGUF
    // (family = script); the paired det GGUF is resolved per quantization
    // at run time through the dependency channel, exactly like the face
    // landmark model.
    for (int i = 0; i < aicore_ocr_model_count(); ++i) {
        const aicore_ocr_model_entry* entry = aicore_ocr_model_at(i);
        if (!entry || !entry->filename || !entry->role) continue;
        if (QString::fromLatin1(entry->role) == QStringLiteral("layout")) {
            m_ocrLayout->addItem(QString::fromUtf8(entry->display_name),
                                 QString::fromUtf8(entry->filename));
        }
        if (QString::fromLatin1(entry->role) != QStringLiteral("rec")) continue;
        const auto* preset = aicore_ocr_preset_by_rec_filename(entry->filename);
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = QStringLiteral("ocr");
        model.family =
                preset ? QString::fromUtf8(preset->display_name)
                       : QStringLiteral("PP-OCRv4 (%1)")
                                 .arg(QString::fromUtf8(
                                         entry->language ? entry->language
                                                         : "ch"));
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    // Attribute model facts come from the owning public task catalog.
    for (int i = 0; i < aicore_attribute_preset_count(); ++i) {
        const auto* preset = aicore_attribute_preset_at(i);
        if (!preset) continue;
        Model model;
        model.filename = QString::fromUtf8(preset->filename);
        model.family = QString::fromUtf8(preset->display_name);
        model.quant = quantization(model.filename);
        model.task = QStringLiteral("attribute");
        if (preset->struct_size >= sizeof(*preset)) {
            model.url = QString::fromUtf8(preset->download_url);
            model.digestHex = QByteArray(preset->sha256);
        }
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int index = 0; index < aicore_vision_language_preset_count();
         ++index) {
        const auto* preset = aicore_vision_language_preset_at(index);
        Model model;
        model.url = QString::fromUtf8(
                preset->download_url ? preset->download_url : "");
        model.filename = QString::fromUtf8(preset->filename);
        model.family = QString::fromUtf8(preset->display_name);
        model.quant = QString::fromUtf8(preset->quantization);
        model.digestHex = QByteArray(preset->sha256);
        model.task = QStringLiteral("florence2");
        model.supportsText = true;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int index = 0; index < aicore_grounding_preset_count(); ++index) {
        const auto* preset = aicore_grounding_preset_at(index);
        Model model;
        model.url = QString::fromUtf8(
                preset->download_url ? preset->download_url : "");
        model.filename = QString::fromUtf8(preset->filename);
        model.family = QString::fromUtf8(preset->display_name);
        model.quant = QString::fromUtf8(preset->quantization);
        model.digestHex = QByteArray(preset->sha256);
        model.task = QStringLiteral("groundingdino");
        const bool upn = QString::fromLatin1(preset->family) ==
                         QStringLiteral("upn-large");
        if (upn) model.task = QStringLiteral("upn");
        const auto* pipeline = aicore_grounding_pipeline_by_id("openvision");
        if (pipeline &&
            model.filename == QString::fromUtf8(pipeline->detector_filename)) {
            model.task = QString::fromUtf8(pipeline->id);
            model.segmenterFilename =
                    QString::fromUtf8(pipeline->segmenter_filename);
            model.groundingOutputDefault =
                    QString::fromUtf8(pipeline->default_output_mode);
        }
        model.supportsText = !upn;
        model.confDefault = preset->box_threshold;
        if (model.task == QStringLiteral("groundingdino") || upn)
            model.iouDefault = 0.25f;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int index = 0; index < aicore_grounding_pipeline_count(); ++index) {
        const auto* pipeline = aicore_grounding_pipeline_at(index);
        if (QString::fromLatin1(pipeline->id) == QStringLiteral("openvision"))
            continue;
        const auto detector = std::find_if(
                m_models.cbegin(), m_models.cend(),
                [pipeline](const Model& model) {
                    return model.filename ==
                           QString::fromUtf8(pipeline->detector_filename);
                });
        if (detector == m_models.cend()) continue;
        Model model = *detector;
        model.family = QString::fromUtf8(pipeline->display_name);
        model.task = QString::fromUtf8(pipeline->id);
        model.segmenterFilename =
                QString::fromUtf8(pipeline->segmenter_filename);
        model.groundingOutputDefault =
                QString::fromUtf8(pipeline->default_output_mode);
        m_models.append(model);
        m_model->addItem(model.family);
    }
    for (int index = 0; index < aicore_yolo_sam2_pipeline_count(); ++index) {
        const auto* pipeline = aicore_yolo_sam2_pipeline_at(index);
        const auto detector = std::find_if(
                m_models.cbegin(), m_models.cend(),
                [pipeline](const Model& model) {
                    return model.filename ==
                           QString::fromUtf8(pipeline->detector_filename);
                });
        if (detector == m_models.cend()) continue;
        Model model = *detector;
        model.family = QString::fromUtf8(pipeline->display_name);
        model.task = QString::fromUtf8(pipeline->id);
        model.segmenterFilename =
                QString::fromUtf8(pipeline->segmenter_filename);
        model.groundingOutputDefault = QStringLiteral("polygon");
        model.confDefault = pipeline->confidence_threshold;
        model.iouDefault = pipeline->iou_threshold;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    for (int index = 0; index < aicore_yolo_detect_classify_pipeline_count();
         ++index) {
        const auto* pipeline = aicore_yolo_detect_classify_pipeline_at(index);
        const auto detector = std::find_if(
                m_models.cbegin(), m_models.cend(),
                [pipeline](const Model& model) {
                    return model.filename ==
                           QString::fromUtf8(pipeline->detector_filename);
                });
        if (detector == m_models.cend()) continue;
        Model model = *detector;
        model.family = QString::fromUtf8(pipeline->display_name);
        model.task = QString::fromUtf8(pipeline->id);
        model.classifierFilename =
                QString::fromUtf8(pipeline->classifier_filename);
        model.confDefault = pipeline->confidence_threshold;
        model.iouDefault = pipeline->iou_threshold;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    // Converted local recipes are useful before weights are published. They
    // never invent a URL; runDetection names the exact missing local file.
    for (int i = 0; i < aicore_ocr_preset_count(); ++i) {
        const auto* preset = aicore_ocr_preset_at(i);
        if (!preset) continue;
        // Half/quantized conversion candidates are withheld until their
        // source-framework accuracy gates pass. F32 is the verified route.
        for (const QString& quant : {QStringLiteral("f32")}) {
            const QString filename = QString::fromUtf8(preset->rec_stem) +
                                     QLatin1Char('-') + quant +
                                     QStringLiteral(".gguf");
            // Published files obtain quantization, URL and family from the
            // catalog; local fallback is unpublished-only.
            if (aicore_ocr_model_by_filename(filename.toUtf8().constData()))
                continue;
            Model model;
            model.filename = filename;
            model.quant = quant;
            model.task = QStringLiteral("ocr");
            model.family = QString::fromUtf8(preset->display_name);
            m_models.append(model);
            if (m_model->findText(model.family) < 0)
                m_model->addItem(model.family);
        }
    }
    for (int i = 0; i < aicore_yolo_model_count(AICORE_YOLO_ROLE_TEXT); ++i) {
        const aicore_yolo_model_entry* entry =
                aicore_yolo_model_at(i, AICORE_YOLO_ROLE_TEXT);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.family = modelFamily(model.filename);
        m_textModels.append(model);
    }
    // RAM (Recognize Anything Model) - tagging task
    for (int i = 0; i < aicore_tagging_model_count(); ++i) {
        const aicore_tagging_model_entry* entry = aicore_tagging_model_at(i);
        if (!entry || !entry->filename) continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = entry->supports_caption ? QStringLiteral("ram-caption")
                                             : QStringLiteral("ram");
        if (!entry->supports_caption)
            m_objectTagger->addItem(QString::fromUtf8(entry->display_name),
                                    model.filename);
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    // RelateAnything - relation inference
    for (int i = 0; i < aicore_relation_model_count(); ++i) {
        const aicore_relation_model_entry* entry = aicore_relation_model_at(i);
        if (!entry || !entry->filename ||
            entry->role != AICORE_RELATION_MODEL_RELATIONS)
            continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = QStringLiteral("relate");
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    // WeVisOne-VL: the picker lists the VLM GGUF only; the mmproj and
    // mask decoder of the same family are resolved per selection through
    // the dependency channel.
    for (int i = 0; i < aicore_wevisone_model_count(); ++i) {
        const aicore_wevisone_model_entry* entry = aicore_wevisone_model_at(i);
        if (!entry || !entry->filename ||
            entry->role != AICORE_WEVISONE_ROLE_VLM)
            continue;
        Model model;
        model.filename = QString::fromUtf8(entry->filename);
        model.url = QString::fromUtf8(entry->download_url ? entry->download_url
                                                          : "");
        model.quant = quantization(model.filename);
        model.task = WeVisOneLabeling::prefix();
        model.supportsText = true;
        model.family = modelFamily(model.filename);
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    {
        // The remote inference service is a pseudo-entry: no local weights
        // exist, the configured server is the inference backend (see
        // RemoteServerClient).
        Model model;
        model.filename = QStringLiteral("remote-server");
        model.task = QStringLiteral("remote-server");
        model.family = QStringLiteral("Remote Server");
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    {
        // Upstream grounding_dino_api is the same kind of pseudo-entry for
        // the vendor cloud task (see GroundingDinoApiClient); the conf/iou
        // defaults are its yaml values.
        Model model;
        model.filename = QStringLiteral("grounding_dino_api");
        model.task = QStringLiteral("grounding_dino_api");
        model.family = QStringLiteral("GroundingDINO (API)");
        model.supportsText = true;
        model.confDefault = 0.25f;
        model.iouDefault = 0.80f;
        m_models.append(model);
        if (m_model->findText(model.family) < 0) m_model->addItem(model.family);
    }
    const auto references =
            QSettings()
                    .value(QStringLiteral("qAnyLabeling/customModels"))
                    .toList();
    for (const auto& value : references) {
        const auto reference = value.toMap();
        const QString family = addCustomModel(
                reference.value(QStringLiteral("path")).toString(),
                reference.value(QStringLiteral("family")).toString(),
                reference.value(QStringLiteral("filename")).toString(),
                reference.value(QStringLiteral("displayName")).toString());
        for (auto& model : m_models) {
            if (model.family != family) continue;
            model.confDefault = reference
                                        .value(QStringLiteral("confidence"),
                                               model.confDefault)
                                        .toFloat();
            model.iouDefault =
                    reference.value(QStringLiteral("iou"), model.iouDefault)
                            .toFloat();
            model.recipeClasses =
                    reference.value(QStringLiteral("classes")).toStringList();
            model.clipImageModelPath =
                    reference.value(QStringLiteral("clipImagePath")).toString();
            model.clipTextModelPath =
                    reference.value(QStringLiteral("clipTextPath")).toString();
            break;
        }
    }
    refreshQuantizations();
    // Runtime registry projection (single point in ecvAICoreDeviceUiHelper):
    // the runtime label replaces the old upper-cased id text and carries the
    // same information the manual ToolTipRole data used to duplicate.
    ecvAICoreUi::populateDeviceCombo(m_backend);
}

void AnnotationWindow::refreshQuantizations() {
    // Apply the catalog interaction default for the selected model (the
    // upstream yaml conf per detector); the user can still override it via
    // the spinbox afterwards.
    if (m_remoteClient) m_remoteClient->cancelModelFetch();
    if (m_remoteModelRequest == RemoteModelRequest::Inference) {
        m_remoteInferenceRunning = false;
        updateActionState();
        m_status->setText(tr("Remote request discarded after input changed"));
    }
    m_remoteModelRequest = RemoteModelRequest::None;
    m_filterClasses.clear();
    m_quant->clear();
    const QString family = m_model->currentText();
    const auto selected = std::find_if(
            m_models.cbegin(), m_models.cend(),
            [&family](const Model& model) { return model.family == family; });
    if (selected != m_models.cend()) m_filterClasses = selected->recipeClasses;
    const bool gkd = selected != m_models.cend() &&
                     selected->task == QStringLiteral("gkd");
    const bool face = selected != m_models.cend() &&
                      selected->task == QStringLiteral("facedetect");
    const bool featureOnly = selected != m_models.cend() &&
                             selected->task == QStringLiteral("aliked");
    const bool openVocabulary = selected != m_models.cend() &&
                                (selected->task == QStringLiteral("world") ||
                                 selected->task == QStringLiteral("yoloe"));
    const bool sliced = selected != m_models.cend() &&
                        selected->task == QStringLiteral("detect");
    m_slicedDetection->setVisible(sliced);
    for (QWidget* widget : {static_cast<QWidget*>(m_sliceWidth),
                            static_cast<QWidget*>(m_sliceHeight),
                            static_cast<QWidget*>(m_sliceOverlap),
                            static_cast<QWidget*>(m_sliceMergeThreshold)})
        widget->setVisible(sliced);
    if (!sliced) m_slicedDetection->setChecked(false);
    const bool wevisone = selected != m_models.cend() &&
                          selected->task == WeVisOneLabeling::prefix();
    m_samText->setVisible(selected != m_models.cend() &&
                          (selected->supportsText || gkd));
    m_wevisoneTask->setVisible(wevisone);
    const bool florence = selected != m_models.cend() &&
                          selected->task == QStringLiteral("florence2");
    m_florenceTask->setVisible(florence);
    const bool openvision = selected != m_models.cend() &&
                            selected->task == QStringLiteral("openvision");
    const bool grounding = selected != m_models.cend() &&
                           selected->task == QStringLiteral("groundingdino");
    const bool groundingSam =
            selected != m_models.cend() &&
            (selected->task == QStringLiteral("grounding-sam2") ||
             selected->task == QStringLiteral("grounding-sam"));
    const bool yoloSam2 =
            selected != m_models.cend() &&
            selected->task.startsWith(QStringLiteral("yolov8-sam2-"));
    const bool yoloMobileSam = selected != m_models.cend() &&
                               annotationIsYoloMobileSam(selected->task);
    const bool dfineSeg = selected != m_models.cend() &&
                          selected->task == QStringLiteral("dfine-segment");
    const bool rfdetrSeg = selected != m_models.cend() &&
                           selected->task == QStringLiteral("rfdetr-segment");
    const bool sam = selected != m_models.cend() &&
                     selected->task == QStringLiteral("sam3-pvs");
    const bool geco = selected != m_models.cend() &&
                      selected->task == QStringLiteral("sam3-count");
    const bool sam2 =
            sam && selected->filename.startsWith(QStringLiteral("sam2"));
    const bool remote = selected != m_models.cend() &&
                        selected->task == QStringLiteral("remote-server");
    m_groundingOutput->setVisible(openvision || groundingSam || dfineSeg ||
                                  yoloSam2 || yoloMobileSam || sam);
    {
        const QSignalBlocker blocker(m_groundingOutput);
        m_groundingOutput->clear();
        if (!remote && (groundingSam || dfineSeg || rfdetrSeg || yoloSam2 ||
                        yoloMobileSam || sam))
            m_groundingOutput->addItem(tr("Polygon"),
                                       QStringLiteral("polygon"));
        m_groundingOutput->addItem(tr("Rectangle"),
                                   QStringLiteral("rectangle"));
        if (openvision)
            m_groundingOutput->addItem(tr("Polygon"),
                                       QStringLiteral("polygon"));
        if (openvision || groundingSam || yoloSam2 || sam)
            m_groundingOutput->addItem(tr("Rotation"),
                                       QStringLiteral("rotation"));
        if (sam2)
            m_groundingOutput->addItem(tr("Contour"),
                                       QStringLiteral("contour"));
        m_groundingOutput->setCurrentIndex(m_groundingOutput->findData(
                sam || rfdetrSeg ? QStringLiteral("polygon")
                : selected != m_models.cend() &&
                                !selected->groundingOutputDefault.isEmpty()
                        ? selected->groundingOutputDefault
                        : QStringLiteral("rectangle")));
    }
    m_groundingKeywords->setVisible(openvision);
    m_groundingCrop->setVisible(groundingSam || sam2);
    m_groundingCrop->setChecked(false);
    m_iou->setToolTip(grounding || groundingSam ? tr("Text token threshold")
                                                : tr("IoU threshold"));
    // Upstream grounding_dino_api widgets gd_select_combobox and
    // button_set_api_token; the prompt, conf, iou and Replace widgets are
    // the shared ones.
    const bool groundingApi =
            selected != m_models.cend() &&
            selected->task == QStringLiteral("grounding_dino_api");
    m_gdMode->setVisible(groundingApi);
    m_upnMode->setVisible(selected != m_models.cend() &&
                          selected->task == QStringLiteral("upn"));
    m_gdTokenButton->setVisible(groundingApi);
    m_gdTokenButton->setText(GroundingDinoApiClient::configuredToken().isEmpty()
                                     ? tr("Set API token...")
                                     : tr("API token (set)"));
    m_gkdSupportButton->setVisible(gkd);
    m_faceLandmark->setVisible(face);
    m_objectTagger->setVisible(selected != m_models.cend() &&
                               (selected->task == QStringLiteral("world") ||
                                selected->task == QStringLiteral("detect")));
    const bool ocr = selected != m_models.cend() &&
                     selected->task == QStringLiteral("ocr");
    m_ocrLayout->setVisible(ocr);
    m_ocrAngleClassifier->setVisible(ocr);
    m_ocrSkipButton->setVisible(ocr);
    m_ramOptionsButton->setVisible(
            selected != m_models.cend() &&
            (selected->task == QStringLiteral("ram") ||
             selected->task == QStringLiteral("ram-caption") ||
             selected->task == QStringLiteral("world") ||
             selected->task == QStringLiteral("detect")));
    // RAM selects tags with each GGUF's embedded per-class thresholds (as
    // the upstream adapter does) and RelateAnything takes its objects from
    // the selected rectangles, so neither consumes the confidence value.
    const bool ignoresConfidence =
            selected != m_models.cend() &&
            (selected->task == QStringLiteral("ram") ||
             selected->task == QStringLiteral("ram-caption") ||
             selected->task == QStringLiteral("ocr") ||
             selected->task == QStringLiteral("attribute") ||
             selected->task == QStringLiteral("relate") || wevisone ||
             florence);
    if (m_relateOptionsButton)
        m_relateOptionsButton->setVisible(selected != m_models.cend() &&
                                          selected->task ==
                                                  QStringLiteral("relate"));
    const bool detectClassify = selected != m_models.cend() &&
                                aicore_yolo_detect_classify_pipeline_by_id(
                                        selected->task.toUtf8().constData());
    m_confidence->setEnabled(!featureOnly && !ignoresConfidence);
    // The upstream RMBG adapter declares only Run; matting has no score gate.
    m_confidence->setVisible(selected != m_models.cend() &&
                             selected->task != QStringLiteral("rmbg") &&
                             !detectClassify && !geco);
    m_confidence->setToolTip(
            featureOnly ? tr("ALIKED returns its strongest keypoints")
            : ignoresConfidence
                    ? tr("This model uses its own built-in thresholds")
                    : QString());
    m_samText->setPlaceholderText(
            gkd ? tr("Keypoints, comma separated")
            : selected != m_models.cend() &&
                            selected->task == QStringLiteral("world")
                    ? tr("Classes, comma separated (empty: model vocabulary)")
            : openVocabulary ? tr("Classes, comma separated")
            : groundingApi || grounding || openvision || groundingSam
                    ? tr("Objects separated by '.' (e.g. cat.dog)")
                    : tr("SAM 3 text prompt"));
    m_textModel->clear();
    int preferredText = 0;
    if (openVocabulary && selected->supportsText) {
        const bool originalYoloe =
                selected->filename.startsWith(QStringLiteral("yoloe-11")) ||
                selected->filename.startsWith(QStringLiteral("yoloe-v8"));
        const QString prefix = selected->task == QStringLiteral("world")
                                       ? QStringLiteral("clip-ViT-B-32-")
                               : originalYoloe
                                       ? QStringLiteral("mobileclip-blt-")
                                       : QStringLiteral("mobileclip2_b-");
        for (const Model& encoder : m_textModels) {
            if (!encoder.filename.startsWith(prefix)) continue;
            m_textModel->addItem(encoder.quant.toUpper(), encoder.filename);
            if (encoder.quant == QStringLiteral("f16"))
                preferredText = m_textModel->count() - 1;
        }
    }
    m_textModel->setCurrentIndex(preferredText);
    m_textModel->setVisible(m_textModel->count() > 0);
    if (wevisone)
        updateWeVisOnePrompt();
    else if (florence) {
        const auto* task =
                aicore_vision_language_task_at(m_florenceTask->currentIndex());
        m_samText->setEnabled(task &&
                              task->input_kind == AICORE_VISION_LANGUAGE_TEXT);
        m_samText->setPlaceholderText(tr("Category or expression"));
    } else
        m_samText->setEnabled(true);
    m_confidence->setValue(selected != m_models.cend() &&
                                           selected->confDefault >= 0.0f
                                   ? selected->confDefault
                                   : 0.25);
    m_iou->setVisible(selected != m_models.cend() &&
                      selected->iouDefault >= 0.0f && !detectClassify && !geco);
    if (selected != m_models.cend() && selected->iouDefault >= 0.0f)
        m_iou->setValue(selected->iouDefault);
    // Upstream update_visible_widgets: a declared widget is shown per model.
    const bool hasModel = selected != m_models.cend();
    m_replaceToggle->setVisible(
            hasModel &&
            annotationHasReplaceToggle(selected->task, selected->filename));
    m_resetTracker->setVisible(hasModel &&
                               aicore_yolo_tracking_pipeline_by_id(
                                       selected->task.toUtf8().constData()));
    m_classesFilterButton->setVisible(
            hasModel && (aicore_yolo_tracking_pipeline_by_id(
                                 selected->task.toUtf8().constData()) ||
                         selected->task == QStringLiteral("detect") ||
                         selected->task == QStringLiteral("segment") ||
                         selected->task.startsWith(QStringLiteral("dfine-")) ||
                         selected->task.startsWith(QStringLiteral("rfdetr-"))));
    const bool fineness = hasModel && annotationHasMaskFineness(selected->task);
    m_maskFineness->setVisible(fineness);
    m_maskFinenessLabel->setVisible(fineness);
    m_automaticMasks->setVisible(
            hasModel && selected->task == QStringLiteral("sam3-pvs") &&
            selected->filename.startsWith(QStringLiteral("sam2")));
    int recommended = 0;
    for (const Model& model : m_models) {
        if (model.family != family) continue;
        m_quant->addItem(model.quant.toUpper(), model.filename);
        const QString preferred =
                model.task.startsWith(QStringLiteral("rfdetr-"))
                        ? QStringLiteral("f16")
                : model.task == QStringLiteral("rmbg") ? QStringLiteral("q8")
                                                       : QStringLiteral("q8_0");
        if (model.quant == preferred) recommended = m_quant->count() - 1;
    }
    m_quant->setCurrentIndex(recommended);
    if (auto* runButton =
                findChild<QPushButton*>(QStringLiteral("AnnotationRunModel"))) {
        runButton->setVisible(hasModel && !geco);
        runButton->setEnabled(hasModel);
    }
    m_remoteModel->setVisible(remote);
    m_remoteTask->setVisible(remote && m_remoteTask->count() > 0);
    m_quant->setVisible(hasModel && !remote);
    m_backend->setVisible(hasModel && !remote);
    for (auto* control : m_modelPanel->findChildren<QWidget*>())
        if (control->property("remoteWidget").isValid()) control->hide();
    if (!remote) {
        for (const auto& pair :
             std::initializer_list<QPair<const char*, QWidget*>>{
                     {"input_conf", m_confidence},
                     {"input_iou", m_iou},
                     {"output_label", m_groundingOutput}})
            m_modelPanel
                    ->findChild<QLabel*>(QStringLiteral("AnnotationRemote_") +
                                         pair.first)
                    ->setVisible(!pair.second->isHidden());
    }
    if (!remote && hasModel) {
        const bool interactive =
                geco || selected->task == QStringLiteral("sam3-pvs") ||
                selected->task == QStringLiteral("grounding-sam") ||
                selected->task == QStringLiteral("grounding-sam2") ||
                selected->task == QStringLiteral("openvision") ||
                annotationIsYoloMobileSam(selected->task);
        const bool sam3Text =
                selected->task == QStringLiteral("sam3-pvs") &&
                selected->filename.startsWith(QStringLiteral("sam3"));
        for (auto* button : m_modelPanel->findChildren<QPushButton*>()) {
            const QString name = button->property("remoteWidget").toString();
            if (name.isEmpty()) continue;
            const bool send = name == QLatin1String("button_send");
            const bool prompt = name == QLatin1String("button_add_point") ||
                                name == QLatin1String("button_remove_point") ||
                                name == QLatin1String("button_add_rect") ||
                                name == QLatin1String("button_clear") ||
                                name == QLatin1String("button_finish_object");
            const bool countControl =
                    name == QLatin1String("button_add_rect") ||
                    name == QLatin1String("button_clear") ||
                    name == QLatin1String("button_finish_object");
            button->setVisible((prompt && interactive && !sam3Text &&
                                (!geco || countControl)) ||
                               (send && (sam3Text || grounding ||
                                         groundingSam || openvision)));
        }
        auto* boxLabel = m_modelPanel->findChild<QLabel*>(
                QStringLiteral("AnnotationRemote_input_box_thres"));
        boxLabel->setVisible(grounding);
        m_modelPanel
                ->findChild<QLabel*>(
                        QStringLiteral("AnnotationRemote_input_conf"))
                ->setVisible(!grounding && !m_confidence->isHidden());
    }
    updatePromptButtonStyles();
    m_confidence->setSingleStep(remote ? 0.01 : 0.05);
    m_iou->setSingleStep(remote ? 0.01 : 0.05);
    m_canvas->setAutoDecode(false);
    findChild<QPushButton*>(QStringLiteral("AnnotationAutoDecode"))
            ->setVisible(hasModel &&
                         selected->task == QStringLiteral("sam3-pvs") &&
                         selected->filename.startsWith(QStringLiteral("sam2")));
    m_skipRemotePrediction = false;
    if (remote) {
        // Re-entering the service loads its defaults again, while a metadata
        // refresh during inference preserves the current interaction state.
        if (m_remoteClient) m_remoteClient->setModelId({}, {});
        fetchRemoteModels(false);
    }
}

double AnnotationWindow::maskEpsilon() const {
    return 0.0001 + (m_maskFineness->value() - 1) * (0.01 - 0.0001) / 99;
}

void AnnotationWindow::updateReplaceToggle(bool preserve) {
    m_replaceToggle->setText(preserve ? tr("Replace (Off)")
                                      : tr("Replace (On)"));
    m_replaceToggle->setToolTip(
            preserve ? tr("Existing shapes will be preserved during updates. "
                          "Click to switch to overwriting.")
                     : tr("Existing shapes will be overwritten by new shapes "
                          "during updates. Click to switch to preserving."));
}

void AnnotationWindow::updateWeVisOnePrompt() {
    if (!m_wevisoneTask) return;
    const QString taskId = m_wevisoneTask->currentData().toString();
    // Upstream hides its prompt editor for OCR, Freeform and Visual
    // Prompting, which take no text; every other task needs one.
    m_samText->setEnabled(WeVisOneLabeling::needsText(taskId));
    m_samText->setPlaceholderText(taskId == QStringLiteral("detection")
                                          ? tr("Classes, comma separated")
                                  : taskId == QStringLiteral("ocr_grounding")
                                          ? tr("Text to find")
                                          : tr("Category or expression"));
}

void AnnotationWindow::openDirectory() {
    const QString path = QFileDialog::getExistingDirectory(
            this, tr("Open folder"), m_directory);
    if (path.isEmpty()) return;
    openDirectoryPath(path);
}

bool AnnotationWindow::openDirectoryPath(const QString& path,
                                         const QString& preferredImage) {
    if (!QFileInfo(path).isDir() || !confirmSave()) return false;
    m_directory = path;
    refreshFileList();
    int row = 0;
    for (int i = 0; i < m_files->count(); ++i) {
        if (m_files->item(i)->data(Qt::UserRole).toString() == preferredImage) {
            row = i;
            break;
        }
    }
    if (m_files->count()) m_files->setCurrentRow(row);
    QSettings().setValue(QStringLiteral("qAnyLabeling/lastDirectory"), path);
    return m_files->count() > 0;
}

bool AnnotationWindow::copyDirectoryTree(const QString& from,
                                         const QString& to) {
    const QDir source(from);
    if (!source.exists() || QFileInfo(to).isSymLink() || !QDir().mkpath(to))
        return false;
    bool ok = true;
    QDirIterator it(from, QDir::Files | QDir::Dirs | QDir::NoDotAndDotDot);
    while (it.hasNext()) {
        const QString path = it.next();
        const QString dest = QDir(to).filePath(QFileInfo(path).fileName());
        if (QFileInfo(path).isDir()) {
            ok = copyDirectoryTree(path, dest) && ok;
        } else if (QFileInfo::exists(dest)) {
            // Merge new bundle members without replacing a user's edits.
            ok = QFileInfo(dest).isFile() && !QFileInfo(dest).isSymLink() && ok;
        } else {
            ok = QFile::copy(path, dest) && ok;
        }
    }
    return ok;
}

QString AnnotationWindow::currentTestDataTask() const {
    if (m_modelPanel && m_modelPanel->isVisible()) {
        const QString filename = m_quant->currentData().toString();
        const auto model =
                std::find_if(m_models.cbegin(), m_models.cend(),
                             [&filename, this](const Model& item) {
                                 return item.filename == filename &&
                                        item.family == m_model->currentText();
                             });
        if (model != m_models.cend()) {
            QString task = model->task;
            // YOLOE's interaction task covers both detection and segmentation.
            // Read the actual head from the existing public catalog, not a
            // plugin-side model-name table.
            if (task == QStringLiteral("yoloe")) {
                const auto* entry = aicore_yolo_model_by_filename(
                        filename.toUtf8().constData());
                if (entry && entry->task)
                    task += QLatin1Char('-') + QString::fromUtf8(entry->task);
            }
            if (task == QStringLiteral("attribute") &&
                filename.contains(QStringLiteral("vehicle"),
                                  Qt::CaseInsensitive))
                task = QStringLiteral("attribute-vehicle");
            return QStringLiteral("model:") + task;
        }
    }
    if (m_canvas->brushEditing()) return QStringLiteral("instance");
    const QString tool = m_canvas->tool();
    return tool == QStringLiteral("edit") ? QStringLiteral("rectangle")
                                          : QStringLiteral("tool:") + tool;
}

void AnnotationWindow::applyTestDataDirectory(const QString& task) {
    const QString demo = QDir(ecvTestDataRepository::dataRoot())
                                 .filePath(QStringLiteral("anylabeling_demo"));
    if (task.isEmpty()) {
        if (openDirectoryPath(
                    QDir(demo).filePath(QStringLiteral("image_modes"))))
            m_status->setText(
                    tr("Official test data loaded — browse image_modes"));
        return;
    }
    QFile catalog(QDir(ecvTestDataRepository::extractPath(
                               ecvTestDataRepository::Dataset::AnyLabeling))
                          .filePath(QStringLiteral("tasks.json")));
    if (!catalog.open(QIODevice::ReadOnly)) return;
    const QJsonArray tasks = QJsonDocument::fromJson(catalog.readAll())
                                     .object()
                                     .value(QStringLiteral("tasks"))
                                     .toArray();
    QString requested = task;
    if (task == QStringLiteral("choose")) {
        QStringList labels;
        for (const QJsonValue& value : tasks)
            labels.append(
                    value.toObject().value(QStringLiteral("label")).toString());
        bool ok = false;
        const QString selected = QInputDialog::getItem(
                this, tr("Official task samples"), tr("Annotation task"),
                labels, 0, false, &ok);
        if (!ok) return;
        requested = tasks.at(labels.indexOf(selected))
                            .toObject()
                            .value(QStringLiteral("id"))
                            .toString();
    }
    for (const QJsonValue& value : tasks) {
        const QJsonObject sample = value.toObject();
        bool matches =
                sample.value(QStringLiteral("id")).toString() == requested;
        for (const QString& prefix :
             {QStringLiteral("model:"), QStringLiteral("tool:")}) {
            if (!requested.startsWith(prefix)) continue;
            const auto keys = sample.value(prefix == QStringLiteral("model:")
                                                   ? QStringLiteral("models")
                                                   : QStringLiteral("tools"))
                                      .toArray();
            matches |= keys.contains(QJsonValue(requested.mid(prefix.size())));
        }
        if (!matches) continue;
        const QString image = QDir(demo).filePath(
                sample.value(QStringLiteral("image")).toString());
        if (!QFileInfo(image).isFile()) break;
        if (openDirectoryPath(QFileInfo(image).absolutePath(), image)) {
            const QString label =
                    sample.value(QStringLiteral("label")).toString();
            m_status->setText(
                    sample.value(QStringLiteral("sidecar")).toString().isEmpty()
                            ? tr("Official test data: %1 — input only; "
                                 "annotate or run the model")
                                      .arg(label)
                            : tr("Official test data: %1").arg(label));
        }
        return;
    }
    m_status->setText(tr("No bundled official sample for task %1; choose a "
                         "task sample from the menu.")
                              .arg(requested));
}

void AnnotationWindow::useTestData(TestDataTarget target) {
    if (m_testDataPreparation) return;
    m_testDataTarget = target;
    m_testDataTask = target == TestDataTarget::CurrentTask
                             ? currentTestDataTask()
                             : QString();
    m_testDataAction->setEnabled(false);
    m_testDataButton->setEnabled(false);
    m_testDataPreparation = true;
    m_status->setText(tr("Preparing official test data..."));
    // Always use the shared readiness contract: a verified zip alone still
    // needs extraction. State precedes the potentially synchronous callback.
    ecvTestDataRepository::instance().ensureDatasetReady(
            ecvTestDataRepository::Dataset::AnyLabeling);
}

void AnnotationWindow::applyTestData(TestDataTarget target) {
    const QString demo = QDir(ecvTestDataRepository::dataRoot())
                                 .filePath(QStringLiteral("anylabeling_demo"));
    if (!copyDirectoryTree(ecvTestDataRepository::extractPath(
                                   ecvTestDataRepository::Dataset::AnyLabeling),
                           demo)) {
        qany_log::log(
                QStringLiteral("[Error] Cannot prepare test data session: %1")
                        .arg(demo));
        m_status->setText(tr("Test data preparation failed (see console)"));
        return;
    }
    qany_log::log(
            QStringLiteral("[Info] Official test data session: %1").arg(demo));
    switch (target) {
        case TestDataTarget::PointCloud:
            applyTestPointCloud();
            break;
        case TestDataTarget::PointCloudSegmentation:
            applyTestPointCloud(true);
            break;
        case TestDataTarget::VideoTracking:
            applyTestVideoTracking();
            break;
        case TestDataTarget::VideoClassification:
            applyTestVideoClassification();
            break;
        case TestDataTarget::CompareView:
            applyTestCompareView();
            break;
        case TestDataTarget::CurrentTask:
            applyTestDataDirectory(m_testDataTask);
            break;
        case TestDataTarget::ChooseTask:
            applyTestDataDirectory(QStringLiteral("choose"));
            break;
        case TestDataTarget::ImageModes:
            applyTestDataDirectory();
            break;
        case TestDataTarget::Training:
            // The rectangle demo is the official Detect sample; the train
            // dialog consumes the loaded session and fills its options.
            applyTestDataDirectory(QStringLiteral("rectangle"));
            if (auto* trainDialog = findChild<UltralyticsTrainDialog*>())
                trainDialog->fillFromTestData();
            break;
    }
}

void AnnotationWindow::applyTestPointCloud(bool segmentation) {
    const QDir demo(QDir(ecvTestDataRepository::dataRoot())
                            .filePath(QStringLiteral("anylabeling_demo")));
    const QString frame = demo.filePath(
            segmentation
                    ? QStringLiteral(
                              "pointcloud/semantic/velodyne/0000000000.bin")
                    : QStringLiteral(
                              "pointcloud/KITTI_3D_det/velodyne/000008.bin"));
    openPointCloudAnnotation();
    if (m_pointCloudWindow && m_pointCloudWindow->openFile(frame)) {
        m_pointCloudWindow->setDetectionTask(!segmentation);
        QString error;
        if (!m_pointCloudWindow->loadClassDefinitions(
                    demo.filePath(QStringLiteral(
                            "pointcloud/pointcloud_classes.json")),
                    &error)) {
            m_status->setText(error);
            return;
        }
        m_status->setText(segmentation ? tr("KITTI semantic sample loaded in "
                                            "the point-cloud window")
                                       : tr("KITTI cuboid sample loaded in the "
                                            "point-cloud window"));
    }
}

void AnnotationWindow::applyTestVideoTracking() {
    const QString video =
            QDir(ecvTestDataRepository::dataRoot())
                    .filePath(QStringLiteral(
                            "anylabeling_demo/video/demo_video.mp4"));
    openVideoTracking();
    auto* tab = m_videoDialog ? m_videoDialog->findChild<VideoTab*>() : nullptr;
    if (tab) {
        tab->openVideoFile(video);
        m_status->setText(tr("Tracking demo loaded in the video tab"));
    }
}

void AnnotationWindow::applyTestVideoClassification() {
    // Upstream supplies a video, not classification segments. The existing
    // owner already accepts a missing sidecar as a new unlabeled document.
    auto* dialog = new VideoAnnotationDialog(this);
    dialog->setObjectName(QStringLiteral("AnnotationTestVideoClassifier"));
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    const QString video =
            QDir(ecvTestDataRepository::dataRoot())
                    .filePath(QStringLiteral(
                            "anylabeling_demo/video/demo_video.mp4"));
    if (dialog->openVideo(video)) {
        dialog->show();
        m_status->setText(
                tr("Official video loaded — add classification segments (no "
                   "upstream labels)"));
    } else {
        dialog->deleteLater();
    }
}

void AnnotationWindow::applyTestCompareView() {
    const QDir compare(
            QDir(ecvTestDataRepository::dataRoot())
                    .filePath(QStringLiteral("anylabeling_demo/compare_view")));
    const QString visible =
            compare.filePath(QStringLiteral("visible/LLVIP-test-190001.jpg"));
    if (!confirmSave()) return;
    openFile(visible);
    if (m_imagePath != visible) return;
    if (!m_compareDirectory.isEmpty()) closeCompareView(false);
    if (openCompareDirectory(compare.filePath(QStringLiteral("infrared"))))
        m_status->setText(tr("Compare view: slide against the infrared frame"));
}

void AnnotationWindow::updateRecentMenu() {
    if (!m_recentMenu) return;
    m_recentMenu->clear();
    QStringList valid;
    for (const QString& file : m_recentFiles) {
        const QFileInfo info(file);
        const QString absolute = info.absoluteFilePath();
        if (!info.isFile() || valid.contains(absolute)) continue;
        valid.append(absolute);
    }
    m_recentFiles = valid;
    if (!m_directory.isEmpty() && QFileInfo(m_directory).isDir()) {
        QAction* folder = m_recentMenu->addAction(
                QIcon(iconPath(QStringLiteral("folder.svg"))),
                tr("Open last folder: %1")
                        .arg(QFileInfo(m_directory).fileName()));
        connect(folder, &QAction::triggered, this,
                [this]() { openDirectoryPath(m_directory); });
        if (!m_recentFiles.isEmpty()) m_recentMenu->addSeparator();
    }
    int number = 0;
    for (const QString& file : m_recentFiles) {
        if (file == m_imagePath || file == m_openedLabelPath) continue;
        QAction* action = m_recentMenu->addAction(
                QIcon(iconPath(QStringLiteral("image.svg"))),
                QStringLiteral("&%1 %2").arg(++number).arg(
                        QFileInfo(file).fileName()));
        action->setData(file);
        connect(action, &QAction::triggered, this,
                [this, file]() { openFile(file); });
    }
    m_recentMenu->setEnabled(!m_recentMenu->actions().isEmpty());
    QSettings settings;
    settings.beginGroup(QStringLiteral("qAnyLabeling"));
    settings.setValue(QStringLiteral("recentFiles"), m_recentFiles);
    settings.endGroup();
}

void AnnotationWindow::rememberRecentFile(const QString& file) {
    const QString absolute = QFileInfo(file).absoluteFilePath();
    m_recentFiles.removeAll(absolute);
    m_recentFiles.prepend(absolute);
    while (m_recentFiles.size() > 7) m_recentFiles.removeLast();
    QSettings settings;
    settings.beginGroup(QStringLiteral("qAnyLabeling"));
    settings.setValue(QStringLiteral("recentFiles"), m_recentFiles);
    settings.endGroup();
    updateRecentMenu();
}

void AnnotationWindow::dragEnterEvent(QDragEnterEvent* event) {
    if (acceptsImageDrop(event->mimeData()))
        event->acceptProposedAction();
    else
        event->ignore();
}

void AnnotationWindow::dragMoveEvent(QDragMoveEvent* event) {
    if (acceptsImageDrop(event->mimeData()))
        event->acceptProposedAction();
    else
        event->ignore();
}

void AnnotationWindow::dropEvent(QDropEvent* event) {
    for (const QUrl& url : event->mimeData()->urls()) {
        const QString path = url.toLocalFile();
        if (QFileInfo(path).isDir()) {
            openDirectoryPath(path);
            event->acceptProposedAction();
            return;
        }
        if (!QFileInfo(path).isFile()) continue;
        const QString filter =
                QStringLiteral("*.%1").arg(QFileInfo(path).suffix().toLower());
        if (kImageFilters.contains(filter) ||
            filter == QStringLiteral("*.json")) {
            openFile(path);
            event->acceptProposedAction();
            return;
        }
    }
    event->ignore();
}

bool AnnotationWindow::eventFilter(QObject* watched, QEvent* event) {
    if (event && event->type() == QEvent::Show) {
        if (auto* widget = qobject_cast<QWidget*>(watched)) {
            // isAncestorOf stops at child windows. Apply the natural palette
            // after stylesheet polish, including newly opened workspaces.
            if (!widget->testAttribute(Qt::WA_SetPalette))
                for (auto* parent = widget->parentWidget(); parent;
                     parent = parent->parentWidget())
                    if (parent == this) {
                        widget->setPalette(m_workspacePalette);
                        break;
                    }
        }
    }
    if (m_modelControlsScroll && watched == m_modelControlsScroll->widget() &&
        event &&
        (event->type() == QEvent::LayoutRequest ||
         event->type() == QEvent::Show))
        updateModelControlsHeight();
    if (watched == m_thumbnailLabel && event) {
        if (event->type() == QEvent::Resize) updateThumbnailPixmap();
        if (event->type() == QEvent::MouseButtonPress) {
            openThumbnailPreview();
            return true;
        }
    }
    if (watched == m_canvas && event) {
        if (event->type() == QEvent::Resize && m_adjustmentPanel) {
            m_adjustmentPanel->move(
                    10, std::max(0, m_canvas->height() -
                                            m_adjustmentPanel->height() - 10));
        }
        if (event->type() == QEvent::DragEnter) {
            dragEnterEvent(static_cast<QDragEnterEvent*>(event));
            return event->isAccepted();
        }
        if (event->type() == QEvent::DragMove) {
            dragMoveEvent(static_cast<QDragMoveEvent*>(event));
            return event->isAccepted();
        }
        if (event->type() == QEvent::Drop) {
            dropEvent(static_cast<QDropEvent*>(event));
            return event->isAccepted();
        }
    }
    return QMainWindow::eventFilter(watched, event);
}

void AnnotationWindow::refreshFileList() {
    m_files->clear();
    if (m_directory.isEmpty()) return;
    const QFileInfoList entries =
            QDir(m_directory)
                    .entryInfoList(kImageFilters, QDir::Files, QDir::Name);
    for (const QFileInfo& entry : entries) {
        auto* item = new QListWidgetItem(entry.fileName(), m_files);
        item->setData(Qt::UserRole, entry.absoluteFilePath());
        item->setIcon(QIcon(iconPath(QStringLiteral("image.svg"))));
    }
    updateFileStatus();
    updateActionState();
    applyFileListCheckboxPolicy();
}

void AnnotationWindow::openFile(const QString& file) {
    if (!confirmSave()) {
        const auto found = m_files->findItems(QFileInfo(m_imagePath).fileName(),
                                              Qt::MatchExactly);
        if (!found.isEmpty()) m_files->setCurrentItem(found.first());
        return;
    }
    const auto previousAdjustment =
            qMakePair(m_brightnessSlider->value(), m_contrastSlider->value());
    const QString previousImagePath = m_imagePath;
    const bool hadPreviousImage = !previousImagePath.isEmpty();
    const double previousZoom = m_canvas ? m_canvas->zoomFactor() : 1.0;
    if (hadPreviousImage) {
        m_displayAdjustments[m_imagePath] = qMakePair(
                m_brightnessSlider->value(), m_contrastSlider->value());
    }
    const auto loaded =
            loadAnnotationDocument(file, m_outputDir, m_exifScanEnabled);
    if (!loaded.error.isEmpty()) {
        QMessageBox::warning(this, tr("Open image or annotation"),
                             loaded.error);
        return;
    }
    const QImage& image = loaded.image;
    const QString dir = QFileInfo(loaded.imagePath).absolutePath();
    if (dir != m_directory) {
        m_directory = dir;
        refreshFileList();
        QSettings settings;
        settings.beginGroup(QStringLiteral("qAnyLabeling"));
        settings.setValue(QStringLiteral("lastDirectory"), m_directory);
        settings.endGroup();
    } else {
        const QString absoluteFile = loaded.imagePath;
        bool listed = false;
        for (int i = 0; i < m_files->count(); ++i)
            listed |= m_files->item(i)->data(Qt::UserRole).toString() ==
                      absoluteFile;
        if (!listed) refreshFileList();
    }
    m_imagePath = loaded.imagePath;
    m_openedLabelPath =
            QFileInfo(file).suffix().compare(QStringLiteral("json"),
                                             Qt::CaseInsensitive) == 0
                    ? loaded.labelPath
                    : QString();
    ++m_generation;
    // A new image resets the source label-review loop state.
    m_labelLoopActive = false;
    m_labelLoopCount = -1;
    m_labelLoopTotal = 0;
    m_selectLoopCount = -1;
    m_image = image;
    m_canvas->setImage(image);
    clearRelationOverlay();
    if (m_zoomWidget) {
        m_zoomWidget->setEnabled(true);
        const QSignalBlocker blocker(m_zoomWidget);
        m_zoomWidget->setValue(qRound(m_canvas->zoomFactor() * 100.0));
    }
    if (hadPreviousImage && m_keepPreviousScale)
        m_canvas->setZoomFactor(previousZoom);
    m_canvas->setMaskOpacity(m_defaultMaskOpacity);
    m_adjustmentTimer->stop();
    auto adjustment =
            m_displayAdjustments.value(m_imagePath, qMakePair(50, 50));
    if (hadPreviousImage && m_keepPreviousBrightness)
        adjustment.first = previousAdjustment.first;
    if (hadPreviousImage && m_keepPreviousContrast)
        adjustment.second = previousAdjustment.second;
    m_displayAdjustments.insert(m_imagePath, adjustment);
    const int opacity = !m_opacityPin->isChecked() && hadPreviousImage &&
                                        previousImagePath != m_imagePath
                                ? 100
                                : m_opacitySlider->value();
    {
        const QSignalBlocker opacityBlock(m_opacitySlider);
        const QSignalBlocker brightnessBlock(m_brightnessSlider);
        const QSignalBlocker contrastBlock(m_contrastSlider);
        m_opacitySlider->setValue(opacity);
        m_brightnessSlider->setValue(adjustment.first);
        m_contrastSlider->setValue(adjustment.second);
    }
    m_opacityValue->setText(QStringLiteral("%1%").arg(opacity));
    m_canvas->setShapeOpacity(opacity);
    m_brightnessValue->setText(
            QString::number(adjustment.first / 50.0, 'f', 2));
    m_contrastValue->setText(QString::number(adjustment.second / 50.0, 'f', 2));
    m_canvas->setBrightnessContrast(adjustment.first, adjustment.second);
    m_adjustmentPanel->show();
    m_adjustmentPanel->adjustSize();
    m_adjustmentPanel->move(
            10,
            std::max(0, m_canvas->height() - m_adjustmentPanel->height() - 10));
    m_adjustmentPanel->raise();
    m_document = loaded.json;
    m_sidecarBlocked = false;
    QVector<AnnotationShape> shapes;
    for (const QJsonValue& value :
         m_document.value(QStringLiteral("shapes")).toArray())
        if (value.isObject())
            shapes.append(AnnotationShape::fromJson(value.toObject()));
    m_canvas->setShapes(shapes);
    updateNavigator();
    loadCompareImage();
    m_undo.clear();
    m_redo.clear();
    m_undoAction->setEnabled(false);
    m_redoAction->setEnabled(false);
    syncAnnotationChecked();
    updateFlags();
    updateTags();
    updateObjects();
    updateDescriptionEditor();
    // Persisted relations ride the same filter/canvas path as fresh
    // inference results.
    syncRelations();
    setDirty(false);
    applyFileListCheckboxPolicy();
    for (int i = 0; i < m_files->count(); ++i)
        if (m_files->item(i)->data(Qt::UserRole).toString() == m_imagePath)
            m_files->setCurrentRow(i);
    m_status->setText(QFileInfo(file).fileName());
    rememberRecentFile(file);
    updateThumbnailDisplay();
    ++m_sourceGeneration;
    emit annotationSourceChanged();
}

void AnnotationWindow::setAnnotationChecked(const QJsonValue& checked) {
    if (m_imagePath.isEmpty() || m_image.isNull() || m_sidecarBlocked) return;
    // This action saves even with auto-save disabled. Guard tag/brush commits
    // inside the existing save owner against recursive or duplicate saves.
    const QScopedValueRollback<bool> saving(m_autoSaveInProgress, true);
    m_document.insert(QStringLiteral("checked"), normalizedChecked(checked));
    syncAnnotationChecked();
    setDirty(true);
    saveDocument();
}

void AnnotationWindow::syncAnnotationChecked() {
    const QJsonValue checked =
            normalizedChecked(m_document.value(QStringLiteral("checked")));
    const Qt::CheckState state = checked == QJsonValue(QStringLiteral("failed"))
                                         ? Qt::PartiallyChecked
                                 : checked == QJsonValue(true) ? Qt::Checked
                                                               : Qt::Unchecked;
    // Mirror the state onto the canvas-panel check controls.
    if (m_checkStatePass) {
        const QSignalBlocker blockPass(m_checkStatePass);
        m_checkStatePass->setChecked(state == Qt::Checked);
    }
    if (m_checkStateFail) {
        const QSignalBlocker blockFail(m_checkStateFail);
        m_checkStateFail->setChecked(state == Qt::PartiallyChecked);
    }
    if (m_checkStatePending) {
        const QSignalBlocker blockPending(m_checkStatePending);
        m_checkStatePending->setChecked(state == Qt::Unchecked);
    }
    for (const auto& entry :
         {qMakePair(m_clearCheckedAction, QJsonValue(false)),
          qMakePair(m_toggleCheckedAction, QJsonValue(true)),
          qMakePair(m_failCheckedAction, QJsonValue("failed"))}) {
        if (entry.first) entry.first->setChecked(checked == entry.second);
    }
    for (int i = 0; i < m_files->count(); ++i) {
        QListWidgetItem* item = m_files->item(i);
        if (item->data(Qt::UserRole).toString() == m_imagePath)
            setFileReviewStatus(item, checked);
    }
    updateWindowTitle();
}

void AnnotationWindow::setDirty(bool dirty) {
    m_dirty = dirty;
    updateWindowTitle();
    updateActionState();
    if (dirty && m_autoSave && !m_autoSaveInProgress && !m_updating &&
        !m_imagePath.isEmpty()) {
        m_autoSaveInProgress = true;
        saveDocument();
        m_autoSaveInProgress = false;
    }
}

void AnnotationWindow::updateWindowTitle() {
    // Upstream _window_title carries the review state as a [checked] marker.
    QString checkedMarker;
    if (!m_imagePath.isEmpty()) {
        const QJsonValue checked =
                normalizedChecked(m_document.value(QStringLiteral("checked")));
        const QString checkedText =
                checked == QJsonValue(QStringLiteral("failed"))
                        ? tr("Check Failed")
                : checked == QJsonValue(true) ? tr("Check Passed")
                                              : tr("Unchecked");
        checkedMarker = QStringLiteral(" [%1]").arg(checkedText);
    }
    setWindowTitle(tr("Image Annotation - %1%2%3")
                           .arg(QFileInfo(m_imagePath).fileName(),
                                m_dirty ? QStringLiteral(" *") : QString(),
                                checkedMarker));
}

bool AnnotationWindow::confirmSave() {
    finishTagEditing();
    if (m_canvas->brushEditing()) m_canvas->setBrushEditing(false);
    if (!m_dirty) return true;
    const auto answer = QMessageBox::question(
            this, tr("Unsaved annotations"), tr("Save changes to this image?"),
            QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel,
            QMessageBox::Save);
    if (answer == QMessageBox::Cancel) return false;
    return answer == QMessageBox::Discard || saveDocument();
}

void AnnotationWindow::finishTagEditing() {
    if (m_tagsPanel) m_tagsPanel->finishForImageChange();
}

void AnnotationWindow::updateThumbnailDisplay() {
    m_thumbnailPixmap = QPixmap();
    m_thumbnailLabel->clear();
    m_thumbnailContainer->hide();
    if (m_imagePath.isEmpty()) return;
    // Upstream update_thumbnail_display: a remote_server model shows its
    // exported artifact preview (get_preview_path) and returns.
    if (m_remoteClient && m_quant &&
        m_quant->currentData().toString() == QStringLiteral("remote-server")) {
        const QPixmap pixmap(m_remoteClient->previewPath(m_imagePath));
        if (pixmap.isNull()) return;
        m_thumbnailPixmap = pixmap;
        m_thumbnailContainer->show();
        updateThumbnailPixmap();
        return;
    }
    // Upstream _THUMBNAIL_RENDER_MODELS: rmbg previews live in
    // x-anylabeling-matting and depth_anything(_v2) previews in
    // x-anylabeling-depth, both PNG siblings of the image directory.
    const QFileInfo input(m_imagePath);
    for (const QString& folder : {QStringLiteral("x-anylabeling-matting"),
                                  QStringLiteral("x-anylabeling-depth")}) {
        const QString path =
                QDir(input.absolutePath())
                        .absoluteFilePath(
                                QStringLiteral("../%1/%2.png")
                                        .arg(folder, input.completeBaseName()));
        const QPixmap pixmap(path);
        if (!pixmap.isNull()) {
            m_thumbnailPixmap = pixmap;
            m_thumbnailContainer->show();
            updateThumbnailPixmap();
            return;
        }
    }
}

void AnnotationWindow::updateThumbnailPixmap() {
    if (m_thumbnailPixmap.isNull()) return;
    const int width = m_thumbnailLabel->width();
    if (width > 0)
        m_thumbnailLabel->setPixmap(m_thumbnailPixmap.scaledToWidth(
                width, Qt::SmoothTransformation));
}

void AnnotationWindow::openThumbnailPreview() {
    // Upstream utils/qt.py:on_thumbnail_click: a modal centered preview
    // capped at 35% of the screen, dismissed by clicking anywhere.
    if (m_thumbnailPixmap.isNull()) return;
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Thumbnail - Click anywhere to close"));
    dialog.setModal(true);
    auto* mainLayout = new QVBoxLayout(&dialog);
    mainLayout->setContentsMargins(0, 0, 0, 0);
    auto* rowLayout = new QHBoxLayout;
    rowLayout->setContentsMargins(5, 5, 5, 5);
    rowLayout->setSpacing(0);
    auto* label = new QLabel(&dialog);
    const QRect screen = QApplication::primaryScreen()->availableGeometry();
    const double screenRatio = 0.35;
    const int maxWidth = int(screen.width() * screenRatio);
    const int maxHeight = int(screen.height() * screenRatio);
    const double scale = qMin(double(maxWidth) / m_thumbnailPixmap.width(),
                              double(maxHeight) / m_thumbnailPixmap.height());
    const int displayWidth = int(m_thumbnailPixmap.width() * scale);
    const int displayHeight = int(m_thumbnailPixmap.height() * scale);
    label->setPixmap(m_thumbnailPixmap.scaled(displayWidth, displayHeight,
                                              Qt::KeepAspectRatio,
                                              Qt::SmoothTransformation));
    label->setFixedSize(displayWidth, displayHeight);
    label->setAlignment(Qt::AlignCenter);
    rowLayout->addStretch(1);
    rowLayout->addWidget(label);
    rowLayout->addStretch(1);
    mainLayout->addStretch(1);
    mainLayout->addLayout(rowLayout);
    mainLayout->addStretch(1);
    auto* closer = new ThumbnailCloseFilter(&dialog);
    dialog.installEventFilter(closer);
    label->installEventFilter(closer);
    const int totalWidth = displayWidth + 50;
    const int totalHeight = displayHeight + 70;
    dialog.setFixedSize(totalWidth, totalHeight);
    dialog.move((screen.width() - totalWidth) / 2,
                (screen.height() - totalHeight) / 2);
    dialog.exec();
}

bool AnnotationWindow::saveDocument() {
    if (m_canvas->brushEditing()) m_canvas->setBrushEditing(false);
    if (m_imagePath.isEmpty()) return false;
    if (m_sidecarBlocked) {
        QMessageBox::warning(this, tr("Save annotations"),
                             tr("The image annotation JSON conflicts with "
                                "another or unreadable sidecar."));
        return false;
    }
    const QString sidecar = sidecarPathFor(m_imagePath);
    return saveDocumentTo(sidecar);
}

bool AnnotationWindow::saveDocumentTo(const QString& sidecar) {
    finishTagEditing();
    QJsonObject document = m_document;
    if (document.contains(QStringLiteral("tags"))) {
        QJsonArray tags;
        for (const QString& tag : m_tagsPanel->tags()) tags.append(tag);
        document.insert(QStringLiteral("tags"), tags);
    }
    if (!document.contains(QStringLiteral("version")))
        document.insert(QStringLiteral("version"), annotationFormatVersion());
    if (!document.contains(QStringLiteral("flags")))
        document.insert(QStringLiteral("flags"), QJsonObject());
    if (m_saveWithImageData && !m_image.isNull()) {
        QByteArray encoded;
        QBuffer buffer(&encoded);
        if (buffer.open(QIODevice::WriteOnly) && m_image.save(&buffer, "PNG"))
            document.insert(QStringLiteral("imageData"),
                            QString::fromLatin1(encoded.toBase64()));
        else
            document.insert(QStringLiteral("imageData"), QJsonValue::Null);
    } else {
        document.insert(QStringLiteral("imageData"), QJsonValue::Null);
    }
    document.insert(
            QStringLiteral("checked"),
            normalizedChecked(m_document.value(QStringLiteral("checked"))));
    document.insert(QStringLiteral("imagePath"),
                    QDir(QFileInfo(sidecar).absolutePath())
                            .relativeFilePath(m_imagePath));
    document.insert(QStringLiteral("imageHeight"), m_image.height());
    document.insert(QStringLiteral("imageWidth"), m_image.width());
    QJsonArray shapes;
    for (const AnnotationShape& shape : m_canvas->shapes())
        if (!isAutoLabelingMark(shape.label)) shapes.append(shape.toJson());
    document.insert(QStringLiteral("shapes"), shapes);
    QSaveFile output(sidecar);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(QJsonDocument(document).toJson(QJsonDocument::Indented)) <
                0 ||
        !output.commit()) {
        QMessageBox::warning(
                this, tr("Save annotations"),
                tr("Unable to save %1: %2").arg(sidecar, output.errorString()));
        return false;
    }
    m_document = document;
    setDirty(false);
    updateFileStatus();
    syncAnnotationChecked();
    m_status->setText(tr("Saved %1").arg(QFileInfo(sidecar).fileName()));
    return true;
}

void AnnotationWindow::saveDocumentAs() {
    if (m_canvas->brushEditing()) m_canvas->setBrushEditing(false);
    if (m_imagePath.isEmpty() || m_sidecarBlocked) return;
    const QString suggested = sidecarPathFor(m_imagePath);
    const QString sidecar =
            QFileDialog::getSaveFileName(this, tr("Save annotations as"),
                                         suggested, tr("JSON files (*.json)"));
    if (!sidecar.isEmpty()) saveDocumentTo(sidecar);
}

void AnnotationWindow::closeImage() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    closeCompareView(false);
    ++m_generation;
    m_image = QImage();
    m_imagePath.clear();
    m_openedLabelPath.clear();
    m_document = QJsonObject();
    m_sidecarBlocked = false;
    m_labelLoopActive = false;
    m_labelLoopCount = -1;
    m_labelLoopTotal = 0;
    m_selectLoopCount = -1;
    m_canvas->setImage(QImage());
    clearRelationOverlay();
    if (m_zoomWidget) m_zoomWidget->setEnabled(false);
    m_adjustmentTimer->stop();
    m_adjustmentPanel->hide();
    m_files->setCurrentRow(-1);
    m_objects->clear();
    m_labels->clear();
    updateFlags();
    updateDescriptionEditor();
    updateTags();
    updateThumbnailDisplay();
    syncAnnotationChecked();
    m_undo.clear();
    m_redo.clear();
    m_undoAction->setEnabled(false);
    m_redoAction->setEnabled(false);
    setDirty(false);
    m_status->setText(tr("Open an image or folder"));
    ++m_sourceGeneration;
    emit annotationSourceChanged();
}

void AnnotationWindow::deleteLabelFile() {
    if (m_imagePath.isEmpty() || m_sidecarBlocked) return;
    QString sidecar;
    for (const QString& candidate : sidecarCandidates(m_imagePath)) {
        if (QFileInfo::exists(candidate)) {
            sidecar = candidate;
            break;
        }
    }
    if (sidecar.isEmpty()) {
        m_status->setText(tr("No label file for %1")
                                  .arg(QFileInfo(m_imagePath).fileName()));
        return;
    }
    if (QMessageBox::warning(this, tr("Delete label file"),
                             tr("Delete annotations for %1?")
                                     .arg(QFileInfo(m_imagePath).fileName()),
                             QMessageBox::Yes | QMessageBox::No,
                             QMessageBox::No) != QMessageBox::Yes) {
        return;
    }
    if (!QFile::remove(sidecar)) {
        QMessageBox::warning(this, tr("Delete label file"),
                             tr("Unable to delete %1").arg(sidecar));
        return;
    }
    m_document = QJsonObject();
    m_canvas->setShapes({});
    syncAnnotationChecked();
    m_undo.clear();
    m_redo.clear();
    m_undoAction->setEnabled(false);
    m_redoAction->setEnabled(false);
    updateFlags();
    updateObjects();
    setDirty(false);
    updateFileStatus();
    m_status->setText(tr("Deleted %1").arg(QFileInfo(sidecar).fileName()));
}

void AnnotationWindow::deleteImageFile() {
    if (m_imagePath.isEmpty() || m_files->count() < 2 || !confirmSave()) return;
    const QFileInfo imageInfo(m_imagePath);
    if (QMessageBox::warning(
                this, tr("Delete image file"),
                tr("Move %1 and its label file to the _delete_ folder?")
                        .arg(imageInfo.fileName()),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes) {
        return;
    }

    const QString trashDirectory = imageInfo.absolutePath() +
                                   QDir::separator() +
                                   QStringLiteral("_delete_");
    if (!QDir().mkpath(trashDirectory)) {
        QMessageBox::warning(this, tr("Delete image file"),
                             tr("Unable to create %1").arg(trashDirectory));
        return;
    }
    QString target = QDir(trashDirectory).filePath(imageInfo.fileName());
    const QString stem = imageInfo.completeBaseName();
    const QString suffix = imageInfo.suffix();
    for (int serial = 1; QFile::exists(target); ++serial) {
        const QString name =
                suffix.isEmpty() ? QStringLiteral("%1_%2").arg(stem).arg(serial)
                                 : QStringLiteral("%1_%2.%3")
                                           .arg(stem)
                                           .arg(serial)
                                           .arg(suffix);
        target = QDir(trashDirectory).filePath(name);
    }
    if (!QFile::rename(m_imagePath, target)) {
        QMessageBox::warning(
                this, tr("Delete image file"),
                tr("Unable to move %1 to _delete_").arg(imageInfo.fileName()));
        return;
    }

    QString sidecar;
    for (const QString& candidate :
         sidecarCandidates(imageInfo.absoluteFilePath())) {
        if (QFile::exists(candidate)) {
            sidecar = candidate;
            break;
        }
    }
    const bool hadSidecar = !sidecar.isEmpty();
    const bool removedSidecar = !hadSidecar || QFile::remove(sidecar);
    const int oldRow = m_files->currentRow();
    closeImage();
    refreshFileList();
    if (m_files->count())
        m_files->setCurrentRow(std::min(oldRow, m_files->count() - 1));
    if (!removedSidecar) {
        QMessageBox::warning(this, tr("Delete image file"),
                             tr("The image was moved, but its label file could "
                                "not be removed."));
    }
    m_status->setText(tr("Moved %1 to _delete_").arg(imageInfo.fileName()));
}

void AnnotationWindow::runBatch() {
    if (m_batchRunning || m_inferenceRunning || m_downloader->isBusy() ||
        m_files->count() == 0 || m_image.isNull()) {
        return;
    }

    const QString filename = m_quant->currentData().toString();
    const auto found =
            std::find_if(m_models.cbegin(), m_models.cend(),
                         [&filename, this](const Model& model) {
                             return model.filename == filename &&
                                    model.family == m_model->currentText();
                         });
    if (found == m_models.cend()) return;

    const bool sam = found->task == QStringLiteral("sam3-pvs");
    const bool gkd = found->task == QStringLiteral("gkd");
    const bool requiresText = found->task == QStringLiteral("yoloe");
    if (found->task == QStringLiteral("relate") ||
        found->task == QStringLiteral("sam3-count")) {
        // Edges refer to rectangles selected on one image; there is nothing
        // to carry across a range, so refuse before showing the dialog.
        m_status->setText(
                tr("This model needs image-specific rectangles and is not "
                   "available in Auto Run"));
        return;
    }
    if (sam && !found->supportsText) {
        m_status->setText(tr("Auto Run requires a text-prompt SAM model"));
        return;
    }
    if ((sam || (gkd && m_gkdSupportPoints.isEmpty()) ||
         (requiresText && found->supportsText)) &&
        m_samText->text().trimmed().isEmpty()) {
        m_status->setText(gkd ? tr("Enter comma-separated keypoint names or "
                                   "select visual support points")
                              : tr("Enter comma-separated class names"));
        return;
    }

    // Native SAM2 propagation uses its dedicated video dialog rather than
    // this image range. Remote video tasks share this range but never skip.
    const bool allowSkip = !(found->task == QStringLiteral("remote-server") &&
                             m_remoteBatchMode == QStringLiteral("video"));
    QDialog range(this);
    range.setObjectName(QStringLiteral("AnnotationBatchRangeDialog"));
    range.setWindowTitle(tr("Auto Run"));
    range.setMinimumWidth(440);
    auto* layout = new QVBoxLayout(&range);
    layout->setContentsMargins(24, 24, 24, 24);
    layout->addWidget(new QLabel(tr("Image range"), &range));
    layout->addWidget(new QLabel(
            tr("Select the first and last images to process."), &range));
    auto* fields = new QGridLayout;
    auto* from = new QSpinBox(&range);
    auto* to = new QSpinBox(&range);
    from->setObjectName(QStringLiteral("AnnotationBatchFrom"));
    to->setObjectName(QStringLiteral("AnnotationBatchTo"));
    from->setRange(1, m_files->count());
    from->setValue(std::max(1, m_files->currentRow() + 1));
    to->setRange(from->value(), m_files->count());
    to->setValue(m_files->count());
    connect(from, QOverload<int>::of(&QSpinBox::valueChanged), to,
            &QSpinBox::setMinimum);
    fields->addWidget(new QLabel(tr("From"), &range), 0, 0);
    fields->addWidget(new QLabel(tr("To"), &range), 0, 1);
    fields->addWidget(from, 1, 0);
    fields->addWidget(to, 1, 1);
    // Upstream 69f8d438: skip selected review statuses during batch processing.
    // The key names match the source settings value "batch/skip_statuses".
    const QStringList skipKeys = {QStringLiteral("pending"),
                                  QStringLiteral("passed"),
                                  QStringLiteral("failed")};
    const QVector<QJsonValue> skipValues = {
            QJsonValue(false), QJsonValue(true),
            QJsonValue(QStringLiteral("failed"))};
    QSettings settings;
    const QStringList savedSkip =
            settings.value(QStringLiteral("batch/skip_statuses"))
                    .toStringList();
    auto* skipRow = new QHBoxLayout;
    skipRow->addWidget(new QLabel(tr("Skip statuses:"), &range));
    skipRow->addStretch();
    QVector<QCheckBox*> skipBoxes;
    const QStringList skipTexts = {tr("Pending"), tr("Passed"), tr("Failed")};
    for (int i = 0; i < skipKeys.size(); ++i) {
        auto* box = new QCheckBox(skipTexts[i], &range);
        box->setChecked(allowSkip && savedSkip.contains(skipKeys[i]));
        box->setEnabled(allowSkip);
        skipBoxes.append(box);
        skipRow->addWidget(box);
    }
    fields->addLayout(skipRow, 2, 0, 1, 2);
    auto* summary = new QLabel(&range);
    // Review states come from the file list, which mirrors each sidecar's
    // "checked" field.
    const auto selectedSkipStatuses = [skipBoxes, skipValues, allowSkip] {
        QVector<QJsonValue> selected;
        if (allowSkip)
            for (int i = 0; i < skipBoxes.size(); ++i)
                if (skipBoxes[i]->isChecked()) selected.append(skipValues[i]);
        return selected;
    };
    const auto updateSummary = [this, from, to, summary, selectedSkipStatuses] {
        const int selected = to->value() - from->value() + 1;
        const QVector<QJsonValue> skip = selectedSkipStatuses();
        if (skip.isEmpty()) {
            summary->setText(tr("%1 of %2 images selected")
                                     .arg(selected)
                                     .arg(m_files->count()));
            return;
        }
        int skipped = 0;
        for (int row = from->value() - 1; row < to->value(); ++row) {
            const QJsonValue checked =
                    normalizedChecked(QJsonValue::fromVariant(
                            m_files->item(row)->data(kAnnotationCheckedRole)));
            if (skip.contains(checked)) ++skipped;
        }
        summary->setText(tr("%1 to process, %2 skipped")
                                 .arg(selected - skipped)
                                 .arg(skipped));
    };
    connect(from, QOverload<int>::of(&QSpinBox::valueChanged), &range,
            updateSummary);
    connect(to, QOverload<int>::of(&QSpinBox::valueChanged), &range,
            updateSummary);
    for (QCheckBox* box : skipBoxes)
        connect(box, &QCheckBox::toggled, &range, updateSummary);
    updateSummary();
    fields->addWidget(summary, 3, 0);
    auto* buttons = new QDialogButtonBox(&range);
    buttons->addButton(tr("Cancel"), QDialogButtonBox::RejectRole);
    buttons->addButton(tr("Run"), QDialogButtonBox::AcceptRole);
    connect(buttons, &QDialogButtonBox::accepted, &range, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &range, &QDialog::reject);
    fields->addWidget(buttons, 3, 1);
    layout->addLayout(fields);
    if (range.exec() != QDialog::Accepted || !confirmSave()) return;

    QStringList savedKeys;
    const QVector<QJsonValue> skip = selectedSkipStatuses();
    for (int i = 0; i < skipBoxes.size(); ++i)
        if (skipBoxes[i]->isChecked()) savedKeys.append(skipKeys[i]);
    if (allowSkip)
        settings.setValue(QStringLiteral("batch/skip_statuses"), savedKeys);

    m_batchFiles.clear();
    for (int row = from->value() - 1; row < to->value(); ++row) {
        const QString path = m_files->item(row)->data(Qt::UserRole).toString();
        const QJsonValue checked = normalizedChecked(QJsonValue::fromVariant(
                m_files->item(row)->data(kAnnotationCheckedRole)));
        if (path.isEmpty() || skip.contains(checked)) continue;
        m_batchFiles.append(path);
    }
    if (m_batchFiles.isEmpty()) {
        QMessageBox::information(
                this, tr("Auto Run"),
                tr("No images to process with the selected skip statuses."));
        return;
    }

    m_batchIndex = 0;
    m_batchRunning = true;
    m_batchCancelRequested = false;
    m_batchProgress =
            new QProgressDialog(tr("Progress: 0/%1").arg(m_batchFiles.size()),
                                tr("Cancel"), 0, m_batchFiles.size(), this);
    m_batchProgress->setObjectName(QStringLiteral("AnnotationBatchProgress"));
    m_batchProgress->setWindowTitle(tr("Batch Processing"));
    m_batchProgress->setWindowModality(Qt::WindowModal);
    m_batchProgress->setMinimumWidth(400);
    m_batchProgress->setMinimumHeight(150);
    m_batchProgress->setMinimumDuration(0);
    m_batchProgress->setAutoClose(false);
    m_batchProgress->setAutoReset(false);
    connect(m_batchProgress, &QProgressDialog::canceled, this,
            &AnnotationWindow::cancelBatch);
    m_batchProgress->show();
    m_status->setText(tr("Auto Run 0/%1").arg(m_batchFiles.size()));
    startBatchNext();
}

void AnnotationWindow::cancelBatch() {
    if (!m_batchRunning) return;
    m_batchCancelRequested = true;
    m_runAfterDownload = false;
    if (m_downloader->isBusy()) {
        // Downloader cancellation has no finished signal to await.
        m_downloader->cancel();
        finishBatch(tr("Auto Run cancelled (%1 images completed)")
                            .arg(m_batchIndex));
        return;
    }
    if (!m_inferenceRunning)
        finishBatch(tr("Auto Run cancelled (%1 images completed)")
                            .arg(m_batchIndex));
}

void AnnotationWindow::finishBatch(const QString& message) {
    m_batchRunning = false;
    m_batchCancelRequested = false;
    m_runAfterDownload = false;
    m_batchFiles.clear();
    m_batchIndex = -1;
    if (m_batchProgress) {
        m_batchProgress->hide();
        m_batchProgress->deleteLater();
        m_batchProgress = nullptr;
    }
    m_status->setText(message);
}

void AnnotationWindow::startBatchNext() {
    if (!m_batchRunning) return;
    if (m_batchIndex < 0 || m_batchIndex >= m_batchFiles.size()) {
        const int count = m_batchFiles.size();
        finishBatch(tr("Auto Run completed (%1 images)").arg(count));
        return;
    }

    const QString path = m_batchFiles.at(m_batchIndex);
    openFile(path);
    if (!m_batchRunning) return;
    if (m_imagePath != QFileInfo(path).absoluteFilePath() || m_sidecarBlocked) {
        finishBatch(tr("Auto Run stopped while opening %1")
                            .arg(QFileInfo(path).fileName()));
        return;
    }
    m_batchProgress->setLabelText(
            tr("Progress: %1/%2").arg(m_batchIndex).arg(m_batchFiles.size()));
    if (!m_batchRunning) return;
    m_status->setText(tr("Auto Run %1/%2: %3")
                              .arg(m_batchIndex + 1)
                              .arg(m_batchFiles.size())
                              .arg(QFileInfo(path).fileName()));
    runDetection();
    if (m_batchRunning && !m_inferenceRunning && !m_downloader->isBusy())
        finishBatch(m_status->text());
}

void AnnotationWindow::importYoloLabels(YoloFormat format) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const bool pose = format == YoloFormat::Pose;
    const QString classesPath = QFileDialog::getOpenFileName(
            this,
            pose ? tr("Select pose classes file") : tr("Select classes file"),
            m_directory,
            pose ? tr("YAML files (*.yaml *.yml)") : tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Import YOLO"),
                             classesFile.errorString());
        return;
    }
    QStringList classes;
    PoseConfig poseConfig;
    if (pose) {
        poseConfig = parsePoseConfig(classesFile.readAll());
        if (!poseConfig.error.isEmpty()) {
            QMessageBox::warning(this, tr("Import YOLO"), poseConfig.error);
            return;
        }
    } else {
        QSet<QString> uniqueClasses;
        for (const QString& line : splitLabelTextLines(classesFile.readAll())) {
            const QString name = line.trimmed();
            if (name.isEmpty()) continue;
            if (uniqueClasses.contains(name)) {
                QMessageBox::warning(this, tr("Import YOLO"),
                                     tr("Duplicate class: %1").arg(name));
                return;
            }
            classes.append(name);
            uniqueClasses.insert(name);
        }
    }
    if (!pose && classes.isEmpty()) {
        QMessageBox::warning(this, tr("Import YOLO"),
                             tr("The classes file is empty"));
        return;
    }
    importLabelFolder(
            tr("Import YOLO"), {QStringLiteral(".txt")},
            [classes, format, poseConfig](const QByteArray& labels,
                                          const QFileInfo& image) {
                QImageReader reader(image.absoluteFilePath());
                const QSize size = reader.size().isValid()
                                           ? reader.size()
                                           : reader.read().size();
                const YoloImport imported = importYolo(
                        labels, classes, format, image.fileName(), size,
                        format == YoloFormat::Pose ? &poseConfig : nullptr);
                return AnnotationImport{imported.document, imported.error,
                                        imported.count};
            });
}

void AnnotationWindow::importVocDota(bool voc, bool polygons) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    importLabelFolder(
            voc ? (polygons ? tr("Import VOC segmentation")
                            : tr("Import VOC detection"))
                : tr("Import DOTA"),
            {voc ? QStringLiteral(".xml") : QStringLiteral(".txt")},
            [voc, polygons](const QByteArray& labels, const QFileInfo& image) {
                if (voc) return importVoc(labels, image.fileName(), polygons);
                QImageReader reader(image.absoluteFilePath());
                const QSize size = reader.size().isValid()
                                           ? reader.size()
                                           : reader.read().size();
                return importDota(labels, image.fileName(), size);
            });
}

void AnnotationWindow::importLabelFolder(
        const QString& title,
        const QStringList& extensions,
        const std::function<AnnotationImport(const QByteArray&,
                                             const QFileInfo&)>& convert,
        const QString& protectedInput) {
    const QString labelsDir = QFileDialog::getExistingDirectory(
            this, tr("Select labels directory"), m_directory);
    if (labelsDir.isEmpty()) return;
    QHash<QString, QJsonObject> documents;
    QSet<QString> stems;
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo image(m_files->item(i)->data(Qt::UserRole).toString());
        const QString stem = image.completeBaseName();
        QString labelPath;
        for (const QString& extension : extensions) {
            const QString candidate =
                    QDir(labelsDir).filePath(stem + extension);
            if (QFileInfo::exists(candidate)) {
                labelPath = candidate;
                break;
            }
        }
        if (labelPath.isEmpty()) continue;
        QFile labels(labelPath);
        if (stems.contains(stem.toLower())) {
            QMessageBox::warning(
                    this, title,
                    tr("Multiple images share the label name %1").arg(stem));
            return;
        }
        stems.insert(stem.toLower());
        if (!labels.open(QIODevice::ReadOnly)) {
            QMessageBox::warning(this, title, labels.errorString());
            return;
        }
        const AnnotationImport converted = convert(labels.readAll(), image);
        if (!converted.error.isEmpty()) {
            QMessageBox::warning(this, title,
                                 tr("%1: %2").arg(labelPath, converted.error));
            return;
        }
        documents.insert(image.absoluteFilePath(), converted.document);
    }
    if (documents.isEmpty()) {
        m_status->setText(tr("No matching label files found"));
        return;
    }
    writeImportedDocuments(title, documents, protectedInput);
}

void AnnotationWindow::importMasks() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Import mask images");
    const QString mappingPath = QFileDialog::getOpenFileName(
            this, tr("Select mask color map"), m_directory,
            tr("JSON files (*.json)"));
    if (mappingPath.isEmpty()) return;
    QFile mappingFile(mappingPath);
    if (!mappingFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, mappingFile.errorString());
        return;
    }
    QJsonParseError error;
    const QJsonDocument mapping =
            QJsonDocument::fromJson(mappingFile.readAll(), &error);
    if (error.error != QJsonParseError::NoError || !mapping.isObject()) {
        QMessageBox::warning(this, title, tr("Invalid mask color map JSON"));
        return;
    }
    const QJsonObject colorMap = mapping.object();
    importLabelFolder(
            title, {QStringLiteral(".png"), QStringLiteral(".jpg")},
            [colorMap](const QByteArray& data, const QFileInfo& image) {
                QImageReader reader(image.absoluteFilePath());
                const QSize size = reader.size().isValid()
                                           ? reader.size()
                                           : reader.read().size();
                return importMask(QImage::fromData(data), colorMap,
                                  image.fileName(), size);
            },
            mappingPath);
}

void AnnotationWindow::importMotLabels() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString classesPath =
            QFileDialog::getOpenFileName(this, tr("Select MOT classes file"),
                                         m_directory, tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Import MOT"), classesFile.errorString());
        return;
    }
    QStringList classes;
    for (const QString& line : splitLabelTextLines(classesFile.readAll())) {
        const QString name = line.trimmed();
        if (!name.isEmpty()) classes.append(name);
    }
    if (classes.isEmpty()) {
        QMessageBox::warning(this, tr("Import MOT"),
                             tr("The classes file is empty"));
        return;
    }
    const QString gtPath =
            QFileDialog::getOpenFileName(this, tr("Select MOT gt.txt"),
                                         m_directory, tr("Text files (*.txt)"));
    if (gtPath.isEmpty()) return;
    QFile gtFile(gtPath);
    if (!gtFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Import MOT"), gtFile.errorString());
        return;
    }
    QVector<MotImage> images;
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo info(m_files->item(i)->data(Qt::UserRole).toString());
        QImageReader reader(info.absoluteFilePath());
        const QSize size =
                reader.size().isValid() ? reader.size() : reader.read().size();
        images.append({info.fileName(), size, {}});
    }
    const MotImport converted = importMot(gtFile.readAll(), classes, images);
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, tr("Import MOT"), converted.error);
        return;
    }
    QHash<QString, QJsonObject> matched;
    for (auto it = converted.documents.cbegin();
         it != converted.documents.cend(); ++it) {
        for (const MotImage& image : images) {
            if (image.fileName == it.key()) {
                matched.insert(QDir(m_directory).filePath(it.key()),
                               it.value());
                break;
            }
        }
    }
    if (matched.isEmpty()) {
        m_status->setText(tr("No MOT frames match this folder"));
        return;
    }
    writeImportedDocuments(tr("Import MOT"), matched);
}

void AnnotationWindow::importSam3Archive() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Import SAM3 tracking archive");
    const QString manifestPath = QFileDialog::getOpenFileName(
            this, tr("Select SAM3 tracking manifest"), m_directory,
            tr("SAM3 tracking manifest (manifest.json)"));
    if (manifestPath.isEmpty()) return;
    QFile manifestFile(manifestPath);
    if (!manifestFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, manifestFile.errorString());
        return;
    }
    QVector<Sam3ArchiveImage> images;
    images.reserve(m_files->count());
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo info(m_files->item(i)->data(Qt::UserRole).toString());
        QImageReader reader(info.absoluteFilePath());
        const QSize size =
                reader.size().isValid() ? reader.size() : reader.read().size();
        images.append({info.absoluteFilePath(), size});
    }
    const Sam3ArchiveImport converted =
            ::importSam3Archive(manifestFile.readAll(),
                                QFileInfo(manifestPath).absolutePath(), images);
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, title, converted.error);
        return;
    }
    if (converted.documents.isEmpty()) {
        m_status->setText(tr("SAM3 archive has no instance masks to import"));
        return;
    }
    writeImportedDocuments(title, converted.documents, manifestPath);
}

void AnnotationWindow::openSam3ArchiveWorkspace() {
    if (!confirmSave()) return;
    const QString title = tr("Open SAM3 archive workspace");
    const QString manifestPath = QFileDialog::getOpenFileName(
            this, tr("Select SAM3 tracking manifest"), m_directory,
            tr("SAM3 tracking manifest (manifest.json)"));
    if (manifestPath.isEmpty()) return;
    QFile manifestFile(manifestPath);
    if (!manifestFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, manifestFile.errorString());
        return;
    }
    const QByteArray manifest = manifestFile.readAll();
    QJsonParseError parseError;
    const QJsonDocument parsed = QJsonDocument::fromJson(manifest, &parseError);
    if (parseError.error != QJsonParseError::NoError || !parsed.isObject()) {
        QMessageBox::warning(this, title,
                             tr("Invalid SAM3 tracking manifest JSON"));
        return;
    }
    QString videoPath =
            parsed.object().value(QStringLiteral("source")).toString();
    if (!QFileInfo(videoPath).isFile()) {
        videoPath = QFileDialog::getOpenFileName(
                this, tr("Select source video"), m_directory,
                tr("Videos (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)"));
    }
    if (videoPath.isEmpty()) return;
    const QDir archive(QFileInfo(manifestPath).absolutePath());
    QString output = archive.filePath(QStringLiteral("frames"));
    for (int index = 2; QFileInfo(output).exists(); ++index)
        output = archive.filePath(QStringLiteral("frames_%1").arg(index));
    QProgressDialog progress(
            tr("Extracting video frames..."), tr("Cancel"), 0,
            parsed.object().value(QStringLiteral("total_frames")).toInt(0),
            this);
    progress.setWindowTitle(title);
    progress.setWindowModality(Qt::WindowModal);
    progress.setAutoClose(false);
    progress.show();
    QString error;
    const bool extracted = extractSam3FrameWorkspace(
            manifest, QFileInfo(manifestPath).absolutePath(), videoPath, output,
            [&progress](int current, int total) {
                progress.setMaximum(total);
                progress.setValue(current);
                QApplication::processEvents(QEventLoop::AllEvents, 5);
                return !progress.wasCanceled();
            },
            &error);
    progress.close();
    if (!extracted) {
        QMessageBox::warning(this, title, error);
        return;
    }
    openDirectoryPath(output);
    m_status->setText(tr("Opened SAM3 frame workspace: %1").arg(output));
}

void AnnotationWindow::importCocoLabels(CocoFormat format) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title =
            format == CocoFormat::Boxes      ? tr("Import COCO detection")
            : format == CocoFormat::Segments ? tr("Import COCO segmentation")
                                             : tr("Import COCO keypoints");
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select COCO annotations"), m_directory,
            tr("JSON files (*.json)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, file.errorString());
        return;
    }
    const CocoImport parsed = importCoco(file.readAll(), format);
    if (!parsed.error.isEmpty()) {
        QMessageBox::warning(this, title, parsed.error);
        return;
    }
    importNamedDocuments(title, parsed.documents, path);
}

void AnnotationWindow::importOdvgLabels() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Import ODVG detection");
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select ODVG annotations"), m_directory,
            tr("JSON lines (*.json *.jsonl)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, file.errorString());
        return;
    }
    const OdvgImport parsed = importOdvg(file.readAll());
    if (!parsed.error.isEmpty()) {
        QMessageBox::warning(this, title, parsed.error);
        return;
    }
    importNamedDocuments(title, parsed.documents, path);
}

void AnnotationWindow::importMmgdLabels() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Import MM-Grounding-DINO");
    const QString classesPath =
            QFileDialog::getOpenFileName(this, tr("Select classes file"),
                                         m_directory, tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, classesFile.errorString());
        return;
    }
    QStringList classes = splitLabelTextLines(classesFile.readAll());
    while (!classes.isEmpty() && classes.last().trimmed().isEmpty())
        classes.removeLast();
    QSet<QString> unique;
    for (QString& name : classes) {
        name = name.trimmed();
        if (name.isEmpty() || unique.contains(name)) {
            QMessageBox::warning(this, title,
                                 tr("Class names must be nonempty and unique"));
            return;
        }
        unique.insert(name);
    }
    if (classes.isEmpty()) {
        QMessageBox::warning(this, title, tr("The classes file is empty"));
        return;
    }
    QDialog options(this);
    options.setObjectName(QStringLiteral("AnnotationMmgdOptions"));
    options.setWindowTitle(tr("Category Settings"));
    options.resize(500, 300);
    auto* layout = new QVBoxLayout(&options);
    auto* scroll = new QScrollArea(&options);
    scroll->setWidgetResizable(true);
    auto* rows = new QWidget(scroll);
    auto* form = new QFormLayout(rows);
    QVector<QCheckBox*> selected;
    QVector<QDoubleSpinBox*> thresholds;
    for (const QString& label : classes) {
        auto* check = new QCheckBox(label, rows);
        check->setObjectName(QStringLiteral("MmgdCategory"));
        check->setChecked(true);
        auto* threshold = new QDoubleSpinBox(rows);
        threshold->setObjectName(QStringLiteral("MmgdThreshold"));
        threshold->setAccessibleName(tr("Threshold for %1").arg(label));
        threshold->setRange(0.0, 1.0);
        threshold->setDecimals(2);
        threshold->setSingleStep(0.01);
        threshold->setValue(0.20);
        connect(check, &QCheckBox::toggled, threshold, &QWidget::setEnabled);
        form->addRow(check, threshold);
        selected.append(check);
        thresholds.append(threshold);
    }
    scroll->setWidget(rows);
    layout->addWidget(scroll);
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &options);
    layout->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::rejected, &options, &QDialog::reject);
    connect(buttons, &QDialogButtonBox::accepted, &options, [&]() {
        if (std::none_of(selected.cbegin(), selected.cend(),
                         [](QCheckBox* check) { return check->isChecked(); })) {
            QMessageBox::warning(&options, title,
                                 tr("Please select at least one category"));
            return;
        }
        options.accept();
    });
    if (options.exec() != QDialog::Accepted) return;
    QHash<QString, double> chosen;
    for (int i = 0; i < classes.size(); ++i)
        if (selected[i]->isChecked())
            chosen.insert(classes[i], thresholds[i]->value());
    importLabelFolder(
            title, {QStringLiteral(".json")},
            [classes, chosen](const QByteArray& json, const QFileInfo& image) {
                QImageReader reader(image.absoluteFilePath());
                const QSize size = reader.size().isValid()
                                           ? reader.size()
                                           : reader.read().size();
                return importMmgd(json, classes, chosen, image.fileName(),
                                  size);
            },
            classesPath);
}

void AnnotationWindow::importVlmLabels() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Import VLM-R1 OVD");
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select VLM-R1 annotations"), m_directory,
            tr("JSON lines (*.jsonl)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, file.errorString());
        return;
    }
    const VlmImport parsed = importVlm(file.readAll());
    if (!parsed.error.isEmpty()) {
        QMessageBox::warning(this, title, parsed.error);
        return;
    }
    importNamedDocuments(title, parsed.documents, path);
}

void AnnotationWindow::importPpocrLabels(PpocrMode mode) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = mode == PpocrMode::Rec ? tr("Import PPOCR Rec")
                                                 : tr("Import PPOCR KIE");
    const QString path = QFileDialog::getOpenFileName(
            this, title, m_directory, tr("PPOCR labels (*.txt *.json)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, file.errorString());
        return;
    }
    const PpocrImport parsed = importPpocr(file.readAll(), mode);
    if (!parsed.error.isEmpty()) {
        QMessageBox::warning(this, title, parsed.error);
        return;
    }
    importNamedDocuments(title, parsed.documents, path);
}

int AnnotationWindow::importNamedDocuments(
        const QString& title,
        const QHash<QString, QJsonObject>& namedDocuments,
        const QString& protectedInput) {
    QHash<QString, QString> available;
    for (int i = 0; i < m_files->count(); ++i) {
        const QString imagePath =
                m_files->item(i)->data(Qt::UserRole).toString();
        const QString key = QFileInfo(imagePath).fileName().toLower();
        if (available.contains(key)) {
            QMessageBox::warning(
                    this, title,
                    tr("Multiple images share the name %1").arg(key));
            return -1;
        }
        available.insert(key, imagePath);
    }
    QHash<QString, QJsonObject> documents;
    for (auto it = namedDocuments.cbegin(); it != namedDocuments.cend(); ++it) {
        const QString imagePath = available.value(it.key().toLower());
        if (imagePath.isEmpty()) continue;
        QImageReader reader(imagePath);
        const QSize actual =
                reader.size().isValid() ? reader.size() : reader.read().size();
        if (!actual.isValid() ||
            (it.value().contains(QStringLiteral("imageWidth")) &&
             actual.width() !=
                     it.value().value(QStringLiteral("imageWidth")).toInt()) ||
            (it.value().contains(QStringLiteral("imageHeight")) &&
             actual.height() !=
                     it.value().value(QStringLiteral("imageHeight")).toInt())) {
            QMessageBox::warning(
                    this, title,
                    tr("Annotation image size differs from %1").arg(imagePath));
            return -1;
        }
        QJsonObject document = it.value();
        document.insert(QStringLiteral("imageWidth"), actual.width());
        document.insert(QStringLiteral("imageHeight"), actual.height());
        documents.insert(imagePath, document);
    }
    if (documents.isEmpty()) {
        m_status->setText(tr("No annotation images match this folder"));
        return 0;
    }
    const int written =
            writeImportedDocuments(title, documents, protectedInput);
    if (written > 0 && namedDocuments.size() != written)
        m_status->setText(tr("Imported %1 images; %2 were not in this folder")
                                  .arg(written)
                                  .arg(namedDocuments.size() - written));
    return written;
}

int AnnotationWindow::writeImportedDocuments(
        const QString& title,
        const QHash<QString, QJsonObject>& documents,
        const QString& protectedInput) {
    struct Pending {
        QString path;
        QByteArray data;
    };
    QVector<Pending> pending;
    QSet<QString> sidecarNames;
    int existing = 0;
    for (auto it = documents.cbegin(); it != documents.cend(); ++it) {
        const QFileInfo image(it.key());
        const QString sidecar = QDir(image.absolutePath())
                                        .filePath(image.completeBaseName() +
                                                  QStringLiteral(".json"));
        const QString key = sidecar.toLower();
        if (sidecarNames.contains(key) ||
            (!protectedInput.isEmpty() &&
             QFileInfo(sidecar).absoluteFilePath() ==
                     QFileInfo(protectedInput).absoluteFilePath())) {
            QMessageBox::warning(
                    this, title,
                    tr("Conflicting annotation file: %1").arg(sidecar));
            return -1;
        }
        sidecarNames.insert(key);
        QFile old(sidecar);
        if (old.exists()) {
            if (!old.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, title, old.errorString());
                return -1;
            }
            QJsonParseError error;
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(old.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(
                        this, title,
                        tr("Conflicting annotation file: %1").arg(sidecar));
                return -1;
            }
            ++existing;
        }
        pending.append({sidecar, QJsonDocument(it.value()).toJson()});
    }
    if (existing &&
        QMessageBox::question(
                this, title,
                tr("Replace %1 existing image annotation files?").arg(existing),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return 0;
    int written = 0;
    for (const Pending& item : pending) {
        QSaveFile output(item.path);
        if (!output.open(QIODevice::WriteOnly) ||
            output.write(item.data) != item.data.size() || !output.commit()) {
            QMessageBox::warning(
                    this, title,
                    tr("Imported %1 files, then failed to write %2: %3")
                            .arg(written)
                            .arg(item.path, output.errorString()));
            return -1;
        }
        ++written;
    }
    openFile(m_imagePath);
    updateFileStatus();
    m_status->setText(tr("Imported %1 annotations").arg(written));
    return written;
}

void AnnotationWindow::exportYolo(YoloFormat format) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const bool pose = format == YoloFormat::Pose;
    const QString classesPath = QFileDialog::getOpenFileName(
            this,
            pose ? tr("Select pose classes file") : tr("Select classes file"),
            m_directory,
            pose ? tr("YAML files (*.yaml *.yml)") : tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Export YOLO"),
                             classesFile.errorString());
        return;
    }
    QStringList classes;
    PoseConfig poseConfig;
    if (pose) {
        poseConfig = parsePoseConfig(classesFile.readAll());
        if (!poseConfig.error.isEmpty()) {
            QMessageBox::warning(this, tr("Export YOLO"), poseConfig.error);
            return;
        }
        for (const PoseClass& item : poseConfig.classes)
            classes.append(item.name);
    } else {
        QSet<QString> uniqueClasses;
        for (const QString& line : splitLabelTextLines(classesFile.readAll())) {
            const QString name = line.trimmed();
            if (name.isEmpty()) continue;
            if (uniqueClasses.contains(name)) {
                QMessageBox::warning(this, tr("Export YOLO"),
                                     tr("Duplicate class: %1").arg(name));
                return;
            }
            classes.append(name);
            uniqueClasses.insert(name);
        }
    }
    if (classes.isEmpty()) {
        QMessageBox::warning(this, tr("Export YOLO"),
                             tr("The classes file is empty"));
        return;
    }
    const QString outputDir = QFileDialog::getExistingDirectory(
            this, tr("Export directory"),
            m_outputDir.isEmpty()
                    ? QDir(m_directory).filePath(QStringLiteral("../labels"))
                    : m_outputDir);
    if (outputDir.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QDir(outputDir).canonicalPath();
    if (source == destination ||
        source.startsWith(destination + QDir::separator()) ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, tr("Export YOLO"),
                tr("Choose a directory outside the source image directory"));
        return;
    }
    QDialog dialog(this);
    dialog.setWindowTitle(tr("YOLO export options"));
    QVBoxLayout options(&dialog);
    const ExportReviewOptions reviewOptions =
            makeExportReviewOptions<AnnotationWindow>(&dialog);
    QCheckBox keepObb(tr("Keep out-of-bounds oriented boxes"), &dialog);
    keepObb.setChecked(true);
    options.addLayout(reviewOptions.layout);
    if (format == YoloFormat::OrientedBoxes) options.addWidget(&keepObb);
    QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel,
                             &dialog);
    options.addWidget(&buttons);
    connect(&buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(&buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return;
    const auto& includeImages = *reviewOptions.includeImages;
    const auto& skipEmpty = *reviewOptions.skipEmpty;
    const auto skipStatus = [&reviewOptions](const QJsonObject& document) {
        return reviewOptions.skipStatus(document);
    };

    QStringList images;
    for (int i = 0; i < m_files->count(); ++i)
        images.append(m_files->item(i)->data(Qt::UserRole).toString());
    if (images.isEmpty()) images.append(m_imagePath);
    QSet<QString> labelNames;
    for (const QString& imagePath : images) {
        const QString stem = QFileInfo(imagePath).completeBaseName().toLower();
        if (labelNames.contains(stem)) {
            QMessageBox::warning(
                    this, tr("Export YOLO"),
                    tr("Multiple images share the label name %1.txt")
                            .arg(stem));
            return;
        }
        labelNames.insert(stem);
        const QString labelPath = QDir(outputDir).filePath(
                QFileInfo(imagePath).completeBaseName() +
                QStringLiteral(".txt"));
        if (QFileInfo(labelPath).absoluteFilePath() ==
            QFileInfo(classesPath).absoluteFilePath()) {
            QMessageBox::warning(
                    this, tr("Export YOLO"),
                    tr("The export would overwrite the classes file"));
            return;
        }
    }
    int exported = 0;
    QProgressDialog progress(tr("Exporting annotations"), tr("Cancel"), 0,
                             images.size(), this);
    progress.setWindowModality(Qt::WindowModal);
    for (int index = 0; index < images.size(); ++index) {
        progress.setValue(index);
        QCoreApplication::processEvents();
        if (progress.wasCanceled()) {
            m_status->setText(
                    tr("Export canceled after %1 images").arg(exported));
            return;
        }
        const QString& imagePath = images[index];
        const QFileInfo imageInfo(imagePath);
        const QString sidecar = QDir(imageInfo.absolutePath())
                                        .filePath(imageInfo.completeBaseName() +
                                                  QStringLiteral(".json"));
        QJsonObject document;
        QFile input(sidecar);
        if (input.exists()) {
            QJsonParseError error;
            if (!input.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, tr("Export YOLO"),
                                     input.errorString());
                return;
            }
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(input.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(
                        this, tr("Export YOLO"),
                        tr("Invalid annotation file: %1").arg(sidecar));
                return;
            }
            document = parsed.object();
        }
        if (skipStatus(document)) continue;
        if (document.value(QStringLiteral("imageWidth")).toInt() <= 0 ||
            document.value(QStringLiteral("imageHeight")).toInt() <= 0) {
            QImageReader reader(imagePath);
            const QSize size = reader.size().isValid() ? reader.size()
                                                       : reader.read().size();
            document.insert(QStringLiteral("imageWidth"), size.width());
            document.insert(QStringLiteral("imageHeight"), size.height());
        }
        const YoloConversion converted =
                convertYolo(document, classes, format, keepObb.isChecked(),
                            pose ? &poseConfig : nullptr);
        if (!converted.error.isEmpty()) {
            QMessageBox::warning(this, tr("Export YOLO"),
                                 tr("%1: %2").arg(imagePath, converted.error));
            return;
        }
        if (skipEmpty.isChecked() && !converted.count) continue;
        QSaveFile label(QDir(outputDir).filePath(imageInfo.completeBaseName() +
                                                 QStringLiteral(".txt")));
        if (!label.open(QIODevice::WriteOnly) ||
            label.write(converted.text) != converted.text.size() ||
            !label.commit()) {
            QMessageBox::warning(this, tr("Export YOLO"), label.errorString());
            return;
        }
        if (includeImages.isChecked()) {
            if (!copyExportedImage(imagePath, QDir(outputDir).filePath(
                                                      imageInfo.fileName()))) {
                QMessageBox::warning(this, tr("Export YOLO"),
                                     tr("Unable to copy %1").arg(imagePath));
                return;
            }
        }
        ++exported;
    }
    progress.setValue(images.size());
    m_status->setText(
            tr("Exported %1 YOLO labels to %2").arg(exported).arg(outputDir));
}

void AnnotationWindow::exportVocDota(bool voc, bool polygons) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString outputDir = QFileDialog::getExistingDirectory(
            this, tr("Export directory"),
            m_outputDir.isEmpty()
                    ? QDir(m_directory).filePath(QStringLiteral("../labels"))
                    : m_outputDir);
    if (outputDir.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QDir(outputDir).canonicalPath();
    if (source == destination ||
        source.startsWith(destination + QDir::separator()) ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, tr("Export annotations"),
                tr("Choose a directory outside the source image directory"));
        return;
    }
    // Upstream export_voc_annotation shares the export option checkboxes
    // with the YOLO export; the DOTA export has no options.
    bool includeImages = false, skipEmpty = false, skipUnchecked = false,
         skipPassed = false, skipFailed = false;
    if (voc) {
        QDialog dialog(this);
        dialog.setWindowTitle(tr("VOC export options"));
        QVBoxLayout options(&dialog);
        const ExportReviewOptions reviewOptions =
                makeExportReviewOptions<AnnotationWindow>(&dialog);
        options.addLayout(reviewOptions.layout);
        QDialogButtonBox buttons(
                QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
        options.addWidget(&buttons);
        connect(&buttons, &QDialogButtonBox::accepted, &dialog,
                &QDialog::accept);
        connect(&buttons, &QDialogButtonBox::rejected, &dialog,
                &QDialog::reject);
        if (dialog.exec() != QDialog::Accepted) return;
        includeImages = reviewOptions.includeImages->isChecked();
        skipEmpty = reviewOptions.skipEmpty->isChecked();
        skipUnchecked = reviewOptions.skipUnchecked->isChecked();
        skipPassed = reviewOptions.skipPassed->isChecked();
        skipFailed = reviewOptions.skipFailed->isChecked();
    }
    QStringList images;
    for (int i = 0; i < m_files->count(); ++i)
        images.append(m_files->item(i)->data(Qt::UserRole).toString());
    if (images.isEmpty()) images.append(m_imagePath);
    QSet<QString> stems;
    for (const QString& image : images) {
        const QString stem = QFileInfo(image).completeBaseName().toLower();
        if (stems.contains(stem)) {
            QMessageBox::warning(
                    this, tr("Export annotations"),
                    tr("Multiple images share the output name %1").arg(stem));
            return;
        }
        stems.insert(stem);
    }
    int exported = 0;
    QProgressDialog progress(tr("Exporting annotations"), tr("Cancel"), 0,
                             images.size(), this);
    progress.setWindowModality(Qt::WindowModal);
    for (int index = 0; index < images.size(); ++index) {
        progress.setValue(index);
        QCoreApplication::processEvents();
        if (progress.wasCanceled()) break;
        const QFileInfo info(images[index]);
        const QString sidecar = QDir(info.absolutePath())
                                        .filePath(info.completeBaseName() +
                                                  QStringLiteral(".json"));
        QJsonObject document;
        QFile input(sidecar);
        if (input.exists()) {
            QJsonParseError error;
            if (!input.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, tr("Export annotations"),
                                     input.errorString());
                return;
            }
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(input.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(
                        this, tr("Export annotations"),
                        tr("Invalid image annotation: %1").arg(sidecar));
                return;
            }
            document = parsed.object();
        }
        if (voc &&
            skipExportStatus(document, skipUnchecked, skipPassed, skipFailed))
            continue;
        if (document.value(QStringLiteral("imageWidth")).toInt() <= 0 ||
            document.value(QStringLiteral("imageHeight")).toInt() <= 0) {
            QImageReader reader(images[index]);
            const QSize size = reader.size().isValid() ? reader.size()
                                                       : reader.read().size();
            document.insert(QStringLiteral("imageWidth"), size.width());
            document.insert(QStringLiteral("imageHeight"), size.height());
        }
        const YoloConversion converted =
                voc ? convertVoc(document, info.fileName(), outputDir, polygons)
                    : convertDota(document);
        if (!converted.error.isEmpty()) {
            QMessageBox::warning(
                    this, tr("Export annotations"),
                    tr("%1: %2").arg(images[index], converted.error));
            return;
        }
        if (skipEmpty && !converted.count) continue;
        const QString output = QDir(outputDir).filePath(
                info.completeBaseName() +
                (voc ? QStringLiteral(".xml") : QStringLiteral(".txt")));
        QSaveFile file(output);
        if (!file.open(QIODevice::WriteOnly) ||
            file.write(converted.text) != converted.text.size() ||
            !file.commit()) {
            QMessageBox::warning(this, tr("Export annotations"),
                                 file.errorString());
            return;
        }
        if (includeImages &&
            !copyExportedImage(images[index],
                               QDir(outputDir).filePath(info.fileName()))) {
            QMessageBox::warning(this, tr("Export annotations"),
                                 tr("Unable to copy %1").arg(images[index]));
            return;
        }
        ++exported;
    }
    progress.setValue(images.size());
    m_status->setText(
            tr("Exported %1 annotations to %2").arg(exported).arg(outputDir));
}

void AnnotationWindow::exportCoco(bool polygons, bool pose) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString classesPath = QFileDialog::getOpenFileName(
            this,
            pose ? tr("Select pose classes file") : tr("Select classes file"),
            m_directory,
            pose ? tr("YAML files (*.yaml *.yml)") : tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Export COCO"),
                             classesFile.errorString());
        return;
    }
    QStringList classes;
    PoseConfig poseConfig;
    if (pose) {
        poseConfig = parsePoseConfig(classesFile.readAll());
        if (!poseConfig.error.isEmpty()) {
            QMessageBox::warning(this, tr("Export COCO"), poseConfig.error);
            return;
        }
        for (const PoseClass& item : poseConfig.classes)
            classes.append(item.name);
    } else {
        QSet<QString> unique;
        for (const QString& line : splitLabelTextLines(classesFile.readAll())) {
            const QString name = line.trimmed();
            if (name.isEmpty()) continue;
            if (unique.contains(name)) {
                QMessageBox::warning(this, tr("Export COCO"),
                                     tr("Duplicate class: %1").arg(name));
                return;
            }
            unique.insert(name);
            classes.append(name);
        }
    }
    if (classes.isEmpty()) {
        QMessageBox::warning(this, tr("Export COCO"),
                             tr("The classes file is empty"));
        return;
    }
    const QString outputDir = QFileDialog::getExistingDirectory(
            this, tr("Export directory"),
            m_outputDir.isEmpty()
                    ? QDir(m_directory).filePath(QStringLiteral("../labels"))
                    : m_outputDir);
    if (outputDir.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QDir(outputDir).canonicalPath();
    if (source == destination ||
        source.startsWith(destination + QDir::separator()) ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, tr("Export COCO"),
                tr("Choose a directory outside the source image directory"));
        return;
    }
    const QString output = QDir(outputDir).filePath(
            pose       ? QStringLiteral("coco_keypoints.json")
            : polygons ? QStringLiteral("coco_instance_segmentation.json")
                       : QStringLiteral("coco_detection.json"));
    if (QFileInfo(output).absoluteFilePath() ==
        QFileInfo(classesPath).absoluteFilePath()) {
        QMessageBox::warning(this, tr("Export COCO"),
                             tr("The export would overwrite the classes file"));
        return;
    }
    QVector<CocoImage> images;
    QProgressDialog progress(tr("Exporting annotations"), tr("Cancel"), 0,
                             m_files->count(), this);
    progress.setWindowModality(Qt::WindowModal);
    for (int i = 0; i < m_files->count(); ++i) {
        progress.setValue(i);
        QCoreApplication::processEvents();
        if (progress.wasCanceled()) return;
        const QFileInfo info(m_files->item(i)->data(Qt::UserRole).toString());
        const QString sidecar = QDir(info.absolutePath())
                                        .filePath(info.completeBaseName() +
                                                  QStringLiteral(".json"));
        QFile input(sidecar);
        if (!input.exists()) continue;
        if (!input.open(QIODevice::ReadOnly)) {
            QMessageBox::warning(this, tr("Export COCO"), input.errorString());
            return;
        }
        QJsonParseError error;
        const QJsonDocument parsed =
                QJsonDocument::fromJson(input.readAll(), &error);
        if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
            parsed.object().value(QStringLiteral("type")).toString() ==
                    QStringLiteral("video_classification")) {
            QMessageBox::warning(
                    this, tr("Export COCO"),
                    tr("Invalid image annotation: %1").arg(sidecar));
            return;
        }
        images.append({info.fileName(), parsed.object()});
    }
    progress.setValue(m_files->count());
    const CocoConversion converted =
            pose ? convertCocoPose(images, poseConfig)
                 : convertCoco(images, classes, polygons);
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, tr("Export COCO"), converted.error);
        return;
    }
    const QByteArray data =
            QJsonDocument(converted.document).toJson(QJsonDocument::Indented);
    QSaveFile file(output);
    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() ||
        !file.commit()) {
        QMessageBox::warning(this, tr("Export COCO"), file.errorString());
        return;
    }
    m_status->setText(tr("Exported %1 COCO annotations to %2")
                              .arg(converted.count)
                              .arg(output));
}

void AnnotationWindow::exportMasks() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString mapPath = QFileDialog::getOpenFileName(
            this, tr("Select mask color map"), m_directory,
            tr("JSON files (*.json)"));
    if (mapPath.isEmpty()) return;
    QFile mapFile(mapPath);
    if (!mapFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Export masks"), mapFile.errorString());
        return;
    }
    QJsonParseError error;
    const QJsonDocument parsedMap =
            QJsonDocument::fromJson(mapFile.readAll(), &error);
    if (error.error != QJsonParseError::NoError || !parsedMap.isObject()) {
        QMessageBox::warning(this, tr("Export masks"),
                             tr("Invalid mask color map"));
        return;
    }
    const QString outputDir = QFileDialog::getExistingDirectory(
            this, tr("Export directory"),
            m_outputDir.isEmpty()
                    ? QDir(m_directory).filePath(QStringLiteral("../masks"))
                    : m_outputDir);
    if (outputDir.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QDir(outputDir).canonicalPath();
    if (source == destination ||
        source.startsWith(destination + QDir::separator()) ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, tr("Export masks"),
                tr("Choose a directory outside the source image directory"));
        return;
    }
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Mask export options"));
    QVBoxLayout options(&dialog);
    QCheckBox includeEmpty(tr("Include images without labels"), &dialog);
    QCheckBox checkedOnly(tr("Only checked images"), &dialog);
    options.addWidget(&includeEmpty);
    options.addWidget(&checkedOnly);
    QDialogButtonBox buttons(QDialogButtonBox::Ok | QDialogButtonBox::Cancel,
                             &dialog);
    options.addWidget(&buttons);
    connect(&buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(&buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return;

    QSet<QString> stems;
    for (int i = 0; i < m_files->count(); ++i) {
        const QString stem =
                QFileInfo(m_files->item(i)->data(Qt::UserRole).toString())
                        .completeBaseName()
                        .toLower();
        if (stems.contains(stem)) {
            QMessageBox::warning(
                    this, tr("Export masks"),
                    tr("Multiple images share the mask name %1.png").arg(stem));
            return;
        }
        stems.insert(stem);
    }
    int exported = 0;
    QProgressDialog progress(tr("Exporting masks"), tr("Cancel"), 0,
                             m_files->count(), this);
    progress.setWindowModality(Qt::WindowModal);
    for (int i = 0; i < m_files->count(); ++i) {
        progress.setValue(i);
        QCoreApplication::processEvents();
        if (progress.wasCanceled()) break;
        QListWidgetItem* item = m_files->item(i);
        if (checkedOnly.isChecked() && item->checkState() != Qt::Checked)
            continue;
        const QFileInfo image(item->data(Qt::UserRole).toString());
        const QString sidecar = QDir(image.absolutePath())
                                        .filePath(image.completeBaseName() +
                                                  QStringLiteral(".json"));
        QFile input(sidecar);
        QJsonObject document;
        if (input.exists()) {
            if (!input.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, tr("Export masks"),
                                     input.errorString());
                return;
            }
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(input.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(
                        this, tr("Export masks"),
                        tr("Invalid image annotation: %1").arg(sidecar));
                return;
            }
            document = parsed.object();
        } else if (!includeEmpty.isChecked() || checkedOnly.isChecked())
            continue;
        if (document.value(QStringLiteral("imageWidth")).toInt() <= 0 ||
            document.value(QStringLiteral("imageHeight")).toInt() <= 0) {
            QImageReader reader(image.absoluteFilePath());
            const QSize size = reader.size().isValid() ? reader.size()
                                                       : reader.read().size();
            document.insert(QStringLiteral("imageWidth"), size.width());
            document.insert(QStringLiteral("imageHeight"), size.height());
        }
        const MaskConversion converted =
                convertMask(document, parsedMap.object());
        if (!converted.error.isEmpty()) {
            QMessageBox::warning(
                    this, tr("Export masks"),
                    tr("%1: %2").arg(image.fileName(), converted.error));
            return;
        }
        QSaveFile output(QDir(outputDir).filePath(image.completeBaseName() +
                                                  QStringLiteral(".png")));
        if (!output.open(QIODevice::WriteOnly) ||
            !converted.image.save(&output, "PNG") || !output.commit()) {
            QMessageBox::warning(this, tr("Export masks"),
                                 output.errorString());
            return;
        }
        ++exported;
    }
    progress.setValue(m_files->count());
    m_status->setText(
            tr("Exported %1 masks to %2").arg(exported).arg(outputDir));
}

void AnnotationWindow::exportMot(bool segmentation) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = segmentation ? tr("Export MOTS") : tr("Export MOT");
    const QString classesPath =
            QFileDialog::getOpenFileName(this, tr("Select MOT classes file"),
                                         m_directory, tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, classesFile.errorString());
        return;
    }
    QStringList classes;
    for (const QString& line : splitLabelTextLines(classesFile.readAll())) {
        const QString name = line.trimmed();
        if (!name.isEmpty()) classes.append(name);
    }
    if (classes.isEmpty() || hasDuplicateNames(classes)) {
        QMessageBox::warning(this, title,
                             tr("MOT classes must be nonempty and unique"));
        return;
    }
    const QString outputDir = QFileDialog::getExistingDirectory(
            this, tr("Export directory"),
            m_outputDir.isEmpty()
                    ? QDir(m_directory)
                              .filePath(segmentation ? QStringLiteral("../mots")
                                                     : QStringLiteral("../mot"))
                    : m_outputDir);
    if (outputDir.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QDir(outputDir).canonicalPath();
    if (source == destination ||
        source.startsWith(destination + QDir::separator()) ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, title,
                tr("Choose a directory outside the source image directory"));
        return;
    }
    QVector<MotImage> images;
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo image(m_files->item(i)->data(Qt::UserRole).toString());
        QImageReader reader(image.absoluteFilePath());
        const QSize size =
                reader.size().isValid() ? reader.size() : reader.read().size();
        QJsonObject document;
        QFile sidecar(QDir(image.absolutePath())
                              .filePath(image.completeBaseName() +
                                        QStringLiteral(".json")));
        if (sidecar.exists()) {
            if (!sidecar.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, title, sidecar.errorString());
                return;
            }
            QJsonParseError error;
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(sidecar.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(this, title,
                                     tr("Invalid image annotation: %1")
                                             .arg(sidecar.fileName()));
                return;
            }
            document = parsed.object();
        }
        if (!segmentation || document.contains(QStringLiteral("shapes")))
            images.append({image.fileName(), size, document});
    }
    const MotConversion converted =
            segmentation
                    ? convertMots(images, classes, QDir(outputDir).dirName())
                    : convertMot(images, classes, QDir(outputDir).dirName());
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, title, converted.error);
        return;
    }
    QVector<QPair<QString, QByteArray>> files{
            {QStringLiteral("seqinfo.ini"), converted.sequence}};
    if (segmentation)
        files.append({QStringLiteral("custom_gt.txt"), converted.groundTruth});
    else {
        files.append({QStringLiteral("det.txt"), converted.detections});
        files.append({QStringLiteral("gt.txt"), converted.groundTruth});
    }
    int existing = 0;
    for (const auto& file : files)
        if (QFileInfo::exists(QDir(outputDir).filePath(file.first))) ++existing;
    if (existing &&
        QMessageBox::question(
                this, title,
                tr("Replace %1 existing output files?").arg(existing),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    for (const auto& file : files) {
        QSaveFile output(QDir(outputDir).filePath(file.first));
        if (!output.open(QIODevice::WriteOnly) ||
            output.write(file.second) != file.second.size() ||
            !output.commit()) {
            QMessageBox::warning(
                    this, title,
                    tr("Unable to write %1: %2")
                            .arg(output.fileName(), output.errorString()));
            return;
        }
    }
    m_status->setText(tr("Exported %1 %2 tracks to %3")
                              .arg(converted.count)
                              .arg(segmentation ? QStringLiteral("MOTS")
                                                : QStringLiteral("MOT"))
                              .arg(outputDir));
}

void AnnotationWindow::exportOdvg() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Export ODVG");
    const QString classesPath =
            QFileDialog::getOpenFileName(this, tr("Select classes file"),
                                         m_directory, tr("Text files (*.txt)"));
    if (classesPath.isEmpty()) return;
    QFile classesFile(classesPath);
    if (!classesFile.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, title, classesFile.errorString());
        return;
    }
    QStringList classes;
    for (const QString& line : splitLabelTextLines(classesFile.readAll())) {
        const QString name = line.trimmed();
        if (!name.isEmpty()) classes.append(name);
    }
    if (classes.isEmpty() || hasDuplicateNames(classes)) {
        QMessageBox::warning(this, title,
                             tr("Classes must be nonempty and unique"));
        return;
    }
    const QString outputDir = QFileDialog::getExistingDirectory(
            this, tr("Export directory"),
            m_outputDir.isEmpty()
                    ? QDir(m_directory).filePath(QStringLiteral("../odvg"))
                    : m_outputDir);
    if (outputDir.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QDir(outputDir).canonicalPath();
    if (source == destination ||
        source.startsWith(destination + QDir::separator()) ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, title,
                tr("Choose a directory outside the source image directory"));
        return;
    }
    QVector<CocoImage> images;
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo image(m_files->item(i)->data(Qt::UserRole).toString());
        QImageReader reader(image.absoluteFilePath());
        const QSize size =
                reader.size().isValid() ? reader.size() : reader.read().size();
        QJsonObject document;
        QFile sidecar(QDir(image.absolutePath())
                              .filePath(image.completeBaseName() +
                                        QStringLiteral(".json")));
        if (sidecar.exists()) {
            if (!sidecar.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, title, sidecar.errorString());
                return;
            }
            QJsonParseError error;
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(sidecar.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(this, title,
                                     tr("Invalid image annotation: %1")
                                             .arg(sidecar.fileName()));
                return;
            }
            document = parsed.object();
        }
        document.insert(QStringLiteral("imageWidth"), size.width());
        document.insert(QStringLiteral("imageHeight"), size.height());
        images.append({image.fileName(), document});
    }
    const OdvgConversion converted = convertOdvg(images, classes);
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, title, converted.error);
        return;
    }
    const QVector<QPair<QString, QByteArray>> files{
            {QStringLiteral("label_map.json"), converted.labelMap},
            {QStringLiteral("od.json"), converted.annotations}};
    int existing = 0;
    for (const auto& file : files)
        if (QFileInfo::exists(QDir(outputDir).filePath(file.first))) ++existing;
    if (existing &&
        QMessageBox::question(
                this, title,
                tr("Replace %1 existing ODVG output files?").arg(existing),
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    for (const auto& file : files) {
        QSaveFile output(QDir(outputDir).filePath(file.first));
        if (!output.open(QIODevice::WriteOnly) ||
            output.write(file.second) != file.second.size() ||
            !output.commit()) {
            QMessageBox::warning(
                    this, title,
                    tr("Unable to write %1: %2")
                            .arg(output.fileName(), output.errorString()));
            return;
        }
    }
    m_status->setText(tr("Exported %1 ODVG boxes to %2")
                              .arg(converted.count)
                              .arg(outputDir));
}

void AnnotationWindow::exportVlm() {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = tr("Export VLM-R1 OVD");
    QDialog options(this);
    options.setWindowTitle(title);
    auto* layout = new QVBoxLayout(&options);
    layout->addWidget(new QLabel(tr("Image path prefix"), &options));
    auto* prefix = new QLineEdit(&options);
    layout->addWidget(prefix);
    layout->addWidget(new QLabel(tr("Classes file (optional)"), &options));
    auto* classesPath = new QLineEdit(&options);
    auto* classesRow = new QHBoxLayout;
    classesRow->addWidget(classesPath);
    auto* browse = new QPushButton(tr("Browse"), &options);
    classesRow->addWidget(browse);
    layout->addLayout(classesRow);
    connect(browse, &QPushButton::clicked, &options, [this, classesPath]() {
        const QString path = QFileDialog::getOpenFileName(
                this, tr("Select classes file"), m_directory,
                tr("Text files (*.txt)"));
        if (!path.isEmpty()) classesPath->setText(path);
    });
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &options);
    layout->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &options, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &options, &QDialog::reject);
    if (options.exec() != QDialog::Accepted) return;
    QStringList classes;
    if (!classesPath->text().trimmed().isEmpty()) {
        QFile file(classesPath->text().trimmed());
        if (!file.open(QIODevice::ReadOnly)) {
            QMessageBox::warning(this, title, file.errorString());
            return;
        }
        for (const QString& line : splitLabelTextLines(file.readAll())) {
            const QString name = line.trimmed();
            if (!name.isEmpty()) classes.append(name);
        }
        if (classes.isEmpty() || hasDuplicateNames(classes)) {
            QMessageBox::warning(this, title,
                                 tr("Classes must be nonempty and unique"));
            return;
        }
    }
    const QString outputPath = QFileDialog::getSaveFileName(
            this, title,
            QDir(m_directory).filePath(QStringLiteral("../vlm_r1_ovd.jsonl")),
            tr("JSON lines (*.jsonl)"));
    if (outputPath.isEmpty()) return;
    const QString source = QDir(m_directory).canonicalPath();
    const QString destination = QFileInfo(outputPath).absolutePath();
    if (source == destination ||
        destination.startsWith(source + QDir::separator())) {
        QMessageBox::warning(
                this, title,
                tr("Choose a file outside the source image directory"));
        return;
    }
    QVector<CocoImage> images;
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo image(m_files->item(i)->data(Qt::UserRole).toString());
        QImageReader reader(image.absoluteFilePath());
        const QSize size =
                reader.size().isValid() ? reader.size() : reader.read().size();
        QJsonObject document;
        QFile sidecar(QDir(image.absolutePath())
                              .filePath(image.completeBaseName() +
                                        QStringLiteral(".json")));
        if (sidecar.exists()) {
            if (!sidecar.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, title, sidecar.errorString());
                return;
            }
            QJsonParseError error;
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(sidecar.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(this, title,
                                     tr("Invalid image annotation: %1")
                                             .arg(sidecar.fileName()));
                return;
            }
            document = parsed.object();
        }
        document.insert(QStringLiteral("imageWidth"), size.width());
        document.insert(QStringLiteral("imageHeight"), size.height());
        images.append({image.fileName(), document});
    }
    const VlmConversion converted =
            convertVlm(images, classes, prefix->text().trimmed());
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, title, converted.error);
        return;
    }
    if (QFile::exists(outputPath) &&
        QMessageBox::question(this, title,
                              tr("Replace the existing VLM-R1 JSONL file?"),
                              QMessageBox::Yes | QMessageBox::No,
                              QMessageBox::No) != QMessageBox::Yes)
        return;
    QSaveFile output(outputPath);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(converted.annotations) != converted.annotations.size() ||
        !output.commit()) {
        QMessageBox::warning(this, title, output.errorString());
        return;
    }
    m_status->setText(tr("Exported %1 VLM-R1 boxes to %2")
                              .arg(converted.count)
                              .arg(outputPath));
}

void AnnotationWindow::exportPpocr(PpocrMode mode) {
    if (m_imagePath.isEmpty() || !confirmSave()) return;
    const QString title = mode == PpocrMode::Rec ? tr("Export PPOCR Rec")
                                                 : tr("Export PPOCR KIE");
    if (mode == PpocrMode::Rec) {
        const QString outputDirectory = QFileDialog::getExistingDirectory(
                this, title, m_outputDir.isEmpty() ? m_directory : m_outputDir,
                QFileDialog::ShowDirsOnly);
        if (outputDirectory.isEmpty()) return;
        if ((QFile::exists(QDir(outputDirectory)
                                   .filePath(QStringLiteral("Label.txt"))) ||
             QFile::exists(QDir(outputDirectory)
                                   .filePath(QStringLiteral("rec_gt.txt"))) ||
             QDir(QDir(outputDirectory).filePath(QStringLiteral("crop_img")))
                     .exists()) &&
            QMessageBox::question(this, title,
                                  tr("Replace the existing PPOCR Rec dataset?"),
                                  QMessageBox::Yes | QMessageBox::No,
                                  QMessageBox::No) != QMessageBox::Yes)
            return;
        QVector<PpocrDatasetImage> dataset;
        for (int i = 0; i < m_files->count(); ++i) {
            const QString imagePath =
                    m_files->item(i)->data(Qt::UserRole).toString();
            const QFileInfo info(imagePath);
            QFile sidecar(QDir(info.absolutePath())
                                  .filePath(info.completeBaseName() +
                                            QStringLiteral(".json")));
            if (!sidecar.exists()) continue;
            if (!sidecar.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, title, sidecar.errorString());
                return;
            }
            QJsonParseError error;
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(sidecar.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject()) {
                QMessageBox::warning(this, title,
                                     tr("Invalid image annotation: %1")
                                             .arg(sidecar.fileName()));
                return;
            }
            dataset.push_back({imagePath, parsed.object()});
        }
        const PpocrRecExport exported =
                exportPpocrRecDataset(dataset, outputDirectory);
        if (!exported.error.isEmpty()) {
            QMessageBox::warning(this, title, exported.error);
            return;
        }
        m_status->setText(tr("Exported %1 PPOCR annotations and %2 crops to %3")
                                  .arg(exported.annotationCount)
                                  .arg(exported.cropCount)
                                  .arg(outputDirectory));
        return;
    }
    const QString outputPath = QFileDialog::getSaveFileName(
            this, title,
            QDir(m_directory).filePath(QStringLiteral("ppocr_kie.json")),
            tr("Text files (*.txt *.json)"));
    if (outputPath.isEmpty()) return;
    const QString expectedSuffix = QStringLiteral("json");
    if (QFileInfo(outputPath)
                .suffix()
                .compare(expectedSuffix, Qt::CaseInsensitive) != 0) {
        QMessageBox::warning(
                this, title,
                tr("Choose a .%1 output file").arg(expectedSuffix));
        return;
    }
    QVector<CocoImage> images;
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo image(m_files->item(i)->data(Qt::UserRole).toString());
        QJsonObject document;
        QFile sidecar(QDir(image.absolutePath())
                              .filePath(image.completeBaseName() +
                                        QStringLiteral(".json")));
        if (sidecar.exists()) {
            if (!sidecar.open(QIODevice::ReadOnly)) {
                QMessageBox::warning(this, title, sidecar.errorString());
                return;
            }
            QJsonParseError error;
            const QJsonDocument parsed =
                    QJsonDocument::fromJson(sidecar.readAll(), &error);
            if (error.error != QJsonParseError::NoError || !parsed.isObject() ||
                parsed.object().value(QStringLiteral("type")).toString() ==
                        QStringLiteral("video_classification")) {
                QMessageBox::warning(this, title,
                                     tr("Invalid image annotation: %1")
                                             .arg(sidecar.fileName()));
                return;
            }
            document = parsed.object();
        }
        images.append({image.fileName(), document});
    }
    const PpocrConversion converted = convertPpocr(images, mode);
    if (!converted.error.isEmpty()) {
        QMessageBox::warning(this, title, converted.error);
        return;
    }
    for (int i = 0; i < m_files->count(); ++i) {
        const QFileInfo image(m_files->item(i)->data(Qt::UserRole).toString());
        const QString sidecar = QDir(image.absolutePath())
                                        .filePath(image.completeBaseName() +
                                                  QStringLiteral(".json"));
        if (QFileInfo(outputPath).absoluteFilePath() ==
            QFileInfo(sidecar).absoluteFilePath()) {
            QMessageBox::warning(
                    this, title,
                    tr("PPOCR output cannot overwrite an image sidecar"));
            return;
        }
    }
    if (QFile::exists(outputPath) &&
        QMessageBox::question(this, title,
                              tr("Replace the existing PPOCR file?"),
                              QMessageBox::Yes | QMessageBox::No,
                              QMessageBox::No) != QMessageBox::Yes)
        return;
    QSaveFile output(outputPath);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(converted.text) != converted.text.size() ||
        !output.commit()) {
        QMessageBox::warning(this, title, output.errorString());
        return;
    }
    m_status->setText(tr("Exported %1 PPOCR annotations to %2")
                              .arg(converted.count)
                              .arg(outputPath));
}

void AnnotationWindow::toggleAllShapesVisibility() {
    const auto& shapes = m_canvas->shapes();
    if (shapes.isEmpty()) return;
    // Upstream toggle semantics: the target state is "not any(...)", so a
    // fully visible list hides everything and any hidden shape restores all.
    const bool visible = !std::any_of(
            shapes.cbegin(), shapes.cend(),
            [](const AnnotationShape& shape) { return shape.visible; });
    snapshot();
    QVector<AnnotationShape> next = shapes;
    for (AnnotationShape& shape : next) shape.visible = visible;
    m_canvas->setShapes(next);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::toggleAllShapesLock() {
    const auto& shapes = m_canvas->shapes();
    if (shapes.isEmpty()) return;
    const bool locked = !std::any_of(
            shapes.cbegin(), shapes.cend(),
            [](const AnnotationShape& shape) { return shape.locked; });
    snapshot();
    QVector<AnnotationShape> next = shapes;
    for (AnnotationShape& shape : next) shape.locked = locked;
    m_canvas->setShapes(next);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::toggleAllLabelsVisibility() {
    const auto& shapes = m_canvas->shapes();
    if (shapes.isEmpty()) return;
    QSet<QString> labels;
    for (int i = 0; i < m_labels->count(); ++i)
        labels.insert(m_labels->item(i)->text());
    // Mirror the shapes toggle: target "not any visible" among the shapes
    // whose label is listed in the Labels panel.
    const bool visible = !std::any_of(
            shapes.cbegin(), shapes.cend(), [&](const AnnotationShape& shape) {
                return labels.contains(shape.label) && shape.visible;
            });
    snapshot();
    QVector<AnnotationShape> next = shapes;
    for (AnnotationShape& shape : next)
        if (labels.contains(shape.label)) shape.visible = visible;
    m_canvas->setShapes(next);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::toggleAllLabelsLock() {
    const auto& shapes = m_canvas->shapes();
    if (shapes.isEmpty()) return;
    QSet<QString> labels;
    for (int i = 0; i < m_labels->count(); ++i)
        labels.insert(m_labels->item(i)->text());
    const bool locked = !std::any_of(
            shapes.cbegin(), shapes.cend(), [&](const AnnotationShape& shape) {
                return labels.contains(shape.label) && shape.locked;
            });
    snapshot();
    QVector<AnnotationShape> next = shapes;
    for (AnnotationShape& shape : next)
        if (labels.contains(shape.label)) shape.locked = locked;
    m_canvas->setShapes(next);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::refreshShapeBulkButtons() {
    const auto& shapes = m_canvas->shapes();
    // Upstream 8f092a58: the lock button reads checked when any shape is
    // locked; the visibility button mirrors any hidden shape.
    if (m_objectsVisibilityButton && m_objectsLockButton) {
        m_objectsVisibilityButton->setChecked(std::any_of(
                shapes.cbegin(), shapes.cend(),
                [](const AnnotationShape& shape) { return !shape.visible; }));
        m_objectsLockButton->setChecked(std::any_of(
                shapes.cbegin(), shapes.cend(),
                [](const AnnotationShape& shape) { return shape.locked; }));
    }
    if (m_labelsVisibilityButton && m_labelsLockButton) {
        QSet<QString> labels;
        for (int i = 0; i < m_labels->count(); ++i)
            labels.insert(m_labels->item(i)->text());
        m_labelsVisibilityButton->setChecked(std::any_of(
                shapes.cbegin(), shapes.cend(),
                [&](const AnnotationShape& shape) {
                    return labels.contains(shape.label) && !shape.visible;
                }));
        m_labelsLockButton->setChecked(std::any_of(
                shapes.cbegin(), shapes.cend(),
                [&](const AnnotationShape& shape) {
                    return labels.contains(shape.label) && shape.locked;
                }));
    }
}

void AnnotationWindow::updateObjects() {
    const int selected = m_canvas->selectedIndex();
    m_objects->blockSignals(true);
    m_objects->clear();
    QStringList names;
    for (int i = 0; i < m_labels->count(); ++i)
        names.append(m_labels->item(i)->text());
    for (const AnnotationShape& shape : m_canvas->shapes())
        if (!shape.label.isEmpty() && !names.contains(shape.label))
            names.append(shape.label);
    m_canvas->setLabelOrder(names);
    QHash<QString, int> classIds;
    int index = 0;
    for (const AnnotationShape& shape : m_canvas->shapes()) {
        const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
        const QString groupText =
                group.isDouble() ? QStringLiteral(" [%1]").arg(group.toInt())
                                 : QString();
        auto* item = new QListWidgetItem(
                QStringLiteral("%1  %2%3  (%4)")
                        .arg(++index)
                        .arg(shape.label, groupText, shape.type),
                m_objects);
        item->setBackground(QColor(m_canvas->shapeColor(shape).red(),
                                   m_canvas->shapeColor(shape).green(),
                                   m_canvas->shapeColor(shape).blue(), 128));
        item->setForeground(Qt::black);
        if (!shape.visible)
            item->setIcon(QIcon(iconPath(QStringLiteral("eye-off.svg"))));
        else if (shape.locked)
            item->setIcon(QIcon(iconPath(QStringLiteral("lock.svg"))));
        if (!shape.label.isEmpty() && !names.contains(shape.label))
            names.append(shape.label);
        const QJsonValue classId =
                shape.extra.value(QStringLiteral("class_id"));
        if (classId.isDouble() && !classIds.contains(shape.label))
            classIds.insert(shape.label, classId.toInt());
    }
    if (m_selectToggleShapesAction) {
        const QVector<AnnotationShape>& shapes = m_canvas->shapes();
        const bool allVisible = !shapes.isEmpty() &&
                                std::all_of(shapes.cbegin(), shapes.cend(),
                                            [](const AnnotationShape& shape) {
                                                return shape.visible;
                                            });
        const QString tooltip =
                allVisible ? tr("Hide all shapes") : tr("Show all shapes");
        m_selectToggleShapesAction->setEnabled(!shapes.isEmpty());
        m_selectToggleShapesAction->setIcon(
                newIcon(allVisible ? QStringLiteral("eye")
                                   : QStringLiteral("eye-off")));
        m_selectToggleShapesAction->setToolTip(tooltip);
        m_selectToggleShapesAction->setStatusTip(tooltip);
    }
    for (int row : m_canvas->selectedIndices())
        if (row >= 0 && row < m_objects->count())
            m_objects->item(row)->setSelected(true);
    m_objects->setCurrentRow(selected, QItemSelectionModel::NoUpdate);
    m_objects->blockSignals(false);
    m_labels->blockSignals(true);
    m_labels->clear();
    m_labels->addItems(names);
    for (int i = 0; i < names.size(); ++i) {
        AnnotationShape shape;
        shape.label = names[i];
        QColor color = m_canvas->shapeColor(shape);
        color.setAlpha(128);
        m_labels->item(i)->setBackground(color);
        m_labels->item(i)->setForeground(Qt::black);
    }
    m_labels->blockSignals(false);
    if (m_brushTarget) {
        const QString previous =
                selected >= 0 && selected < m_canvas->shapes().size()
                        ? m_canvas->shapes().at(selected).label
                        : m_brushTarget->currentText();
        const QSignalBlocker blocked(m_brushTarget);
        m_brushTarget->clear();
        for (const QString& name : names)
            m_brushTarget->addItem(name,
                                   classIds.contains(name)
                                           ? QVariant(classIds.value(name))
                                           : QVariant());
        m_brushTarget->setEditText(previous);
        m_canvas->setBrushLabel(previous);
        m_canvas->setBrushClassId(
                selected >= 0 && selected < m_canvas->shapes().size()
                        ? m_canvas->shapes()
                                  .at(selected)
                                  .extra.value(QStringLiteral("class_id"))
                                  .toInt(-1)
                        : -1);
    }
    updateNavigator();
    updateDescriptionEditor();
    applyObjectFilter();
    refreshShapeBulkButtons();
}

void AnnotationWindow::updateDescriptionEditor() {
    if (!m_description) return;
    const QSignalBlocker blocked(m_description);
    if (m_imagePath.isEmpty()) {
        m_descriptionTitle->setText(tr("Description"));
        m_description->clear();
        m_description->setEnabled(false);
        return;
    }
    m_description->setEnabled(true);
    const QSet<int> selected = m_canvas->selectedIndices();
    const int selectedIndex =
            selected.size() == 1 ? *selected.constBegin() : -1;
    if (selectedIndex >= 0 && selectedIndex < m_canvas->shapes().size()) {
        m_descriptionTitle->setText(tr("Object Description"));
        m_description->setPlainText(
                m_canvas->shapes()
                        .at(selectedIndex)
                        .extra.value(QStringLiteral("description"))
                        .toString());
    } else {
        m_descriptionTitle->setText(tr("Image Description"));
        m_description->setPlainText(
                m_document.value(QStringLiteral("description")).toString());
    }
}

void AnnotationWindow::importImageFlags() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a specific flags file"), QString(),
            tr("Image Flags Files (*.txt);;All Files (*)"));
    if (path.isEmpty()) return;

    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Image Flags"),
                             tr("Unable to read %1").arg(path));
        return;
    }
    const QByteArray bytes = file.readAll();
    QString contents = QString::fromUtf8(bytes.constData(), bytes.size());
    if (contents.toUtf8() != bytes) {
        QMessageBox::warning(this, tr("Image Flags"),
                             tr("The flags file is not valid UTF-8."));
        return;
    }

    contents.replace(QStringLiteral("\r\n"), QStringLiteral("\n"));
    contents.replace(QChar('\r'), QChar('\n'));
    if (contents.isEmpty()) {
        m_imageFlagNames.clear();
    } else {
        // Default split behavior keeps empty parts (Qt 5.12 has no
        // Qt::KeepEmptyParts).
        m_imageFlagNames = contents.split(QChar('\n'));
        if (contents.endsWith(QChar('\n'))) m_imageFlagNames.removeLast();
    }
    updateFlags();
    m_status->setText(
            tr("Image flags loaded from %1").arg(QFileInfo(path).fileName()));
}

void AnnotationWindow::updateFlags() {
    m_updating = true;
    m_flags->clear();
    QJsonObject flags = m_document.value(QStringLiteral("flags")).toObject();
    QStringList names = m_imageFlagNames;
    for (const QString& name : flags.keys())
        if (!names.contains(name)) names.append(name);
    for (const QString& name : m_imageFlagNames)
        if (!flags.contains(name)) flags.insert(name, false);
    if (!m_imagePath.isEmpty() && !m_sidecarBlocked)
        m_document.insert(QStringLiteral("flags"), flags);
    for (const QString& name : names) {
        auto* item = new QListWidgetItem(name, m_flags);
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(flags.value(name).toBool() ? Qt::Checked
                                                       : Qt::Unchecked);
    }
    m_flagsDock->setVisible(!m_imageFlagNames.isEmpty());
    m_updating = false;
}

void AnnotationWindow::updateTags() {
    QStringList tags;
    QSet<QString> seen;
    for (const QJsonValue& value :
         m_document.value(QStringLiteral("tags")).toArray()) {
        if (!value.isString()) continue;
        const QString tag = value.toString().trimmed();
        if (tag.isEmpty() || tag.contains(QChar('\r')) ||
            tag.contains(QChar('\n')) || seen.contains(tag))
            continue;
        seen.insert(tag);
        tags.append(tag);
    }
    m_tagsPanel->setTags(tags);
    if (!m_tagsVisibilityExplicit) {
        // The panel stays visible by default (upstream v4.2.1 behavior);
        // only an explicit user toggle decides otherwise.
        const QSignalBlocker actionBlocked(m_tagsAction);
        m_tagsAction->setChecked(true);
        m_tagsPanel->setVisible(true);
    }
    m_tagsPanel->setInteractionsEnabled(!m_imagePath.isEmpty());
}

void AnnotationWindow::syncTagsToDocument() {
    if (m_imagePath.isEmpty()) return;
    QJsonArray tags;
    for (const QString& tag : m_tagsPanel->tags()) tags.append(tag);
    if (m_document.value(QStringLiteral("tags")) == QJsonValue(tags)) return;
    m_document.insert(QStringLiteral("tags"), tags);
    setDirty(true);
}

QString AnnotationWindow::sidecarPathFor(const QString& imagePath) const {
    if (!m_openedLabelPath.isEmpty() &&
        QFileInfo(imagePath).absoluteFilePath() == m_imagePath)
        return m_openedLabelPath;
    // Source contract: when an output directory is active only that
    // directory is consulted for the per-image sidecar (load, save and
    // checked-state discovery); otherwise the sidecar sits beside the
    // image.
    const QFileInfo info(imagePath);
    if (!m_outputDir.isEmpty())
        return QDir(m_outputDir)
                .filePath(info.completeBaseName() + QStringLiteral(".json"));
    return QDir(info.absolutePath())
            .filePath(info.completeBaseName() + QStringLiteral(".json"));
}

QStringList AnnotationWindow::sidecarCandidates(
        const QString& imagePath) const {
    QStringList candidates{sidecarPathFor(imagePath)};
    const QFileInfo info(imagePath);
    if (!m_outputDir.isEmpty())
        candidates.append(QDir(m_outputDir)
                                  .filePath(info.completeBaseName() +
                                            QStringLiteral(".json")));
    const QString local = QDir(info.absolutePath())
                                  .filePath(info.completeBaseName() +
                                            QStringLiteral(".json"));
    if (!candidates.contains(local)) candidates.append(local);
    return candidates;
}

void AnnotationWindow::changeOutputDir() {
    QString suggested = m_outputDir;
    if (suggested.isEmpty())
        suggested = m_imagePath.isEmpty()
                            ? m_directory
                            : QFileInfo(m_imagePath).absolutePath();
    const QString dir = QFileDialog::getExistingDirectory(
            this, tr("Change Output Dir"), suggested,
            QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (dir.isEmpty()) return;
    m_outputDir = dir;
    m_openedLabelPath.clear();
    // The source re-imports the folder without reloading and keeps the
    // current selection; the in-memory document stays as-is and the next
    // save goes to the new directory.
    const QString currentImage = m_imagePath;
    refreshFileList();
    if (!currentImage.isEmpty()) {
        const auto found = m_files->findItems(
                QFileInfo(currentImage).fileName(), Qt::MatchExactly);
        if (!found.isEmpty()) m_files->setCurrentItem(found.first());
    }
    updateActionState();
    m_status->setText(tr("Annotations will be saved/loaded in %1").arg(dir));
}

void AnnotationWindow::updateFileStatus() {
    for (int i = 0; i < m_files->count(); ++i) {
        QListWidgetItem* item = m_files->item(i);
        const QStringList candidates =
                sidecarCandidates(item->data(Qt::UserRole).toString());
        const QString sidecar = candidates.first();
        item->setForeground(QFile::exists(sidecar) ? QColor(24, 130, 91)
                                                   : palette().text().color());
        QJsonValue checked(false);
        // candidates.first() already resolves to the active output directory
        // when one is set, matching _refresh_uploaded_file_items.
        QFile input(sidecar);
        if (input.open(QIODevice::ReadOnly)) {
            const QJsonDocument document =
                    QJsonDocument::fromJson(input.readAll());
            if (document.isObject())
                checked = normalizedChecked(
                        document.object().value(QStringLiteral("checked")));
        }
        item->setCheckState(QFileInfo::exists(sidecar) ? Qt::Checked
                                                       : Qt::Unchecked);
        setFileReviewStatus(item, checked);
    }
    applyFileListCheckboxPolicy();
}

void AnnotationWindow::snapshot() {
    m_undo.append(m_canvas->shapes());
    if (m_undo.size() > 50) m_undo.removeFirst();
    m_redo.clear();
    m_undoAction->setEnabled(true);
    m_redoAction->setEnabled(false);
}

void AnnotationWindow::undo() {
    if (m_canvas->creating()) {
        m_canvas->undoLastPoint();
        return;
    }
    if (m_canvas->brushEditing()) {
        m_canvas->brushUndo();
        return;
    }
    if (m_undo.isEmpty()) return;
    m_redo.append(m_canvas->shapes());
    m_canvas->setShapes(m_undo.takeLast());
    m_undoAction->setEnabled(!m_undo.isEmpty());
    m_redoAction->setEnabled(true);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::redo() {
    if (m_canvas->brushEditing()) {
        m_canvas->brushRedo();
        return;
    }
    if (m_redo.isEmpty()) return;
    m_undo.append(m_canvas->shapes());
    m_canvas->setShapes(m_redo.takeLast());
    m_undoAction->setEnabled(true);
    m_redoAction->setEnabled(!m_redo.isEmpty());
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::groupSelectedShapes() {
    const QList<QListWidgetItem*> selected = m_objects->selectedItems();
    if (selected.isEmpty()) return;
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    QSet<int> groupIds;
    QVector<int> rows;
    bool hasUngrouped = false;
    int newGroup = 0;
    for (QListWidgetItem* item : selected) {
        const int row = m_objects->row(item);
        if (row < 0 || row >= shapes.size()) continue;
        rows.append(row);
        const QJsonValue group =
                shapes[row].extra.value(QStringLiteral("group_id"));
        if (group.isDouble())
            groupIds.insert(group.toInt());
        else
            hasUngrouped = true;
    }
    if (rows.isEmpty()) return;
    for (int row : rows)
        if (shapes[row].locked) return;
    if (!groupIds.isEmpty()) {
        newGroup = *std::min_element(groupIds.cbegin(), groupIds.cend());
    } else {
        for (const AnnotationShape& shape : shapes) {
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            if (group.isDouble())
                newGroup = std::max(newGroup, group.toInt() + 1);
        }
    }
    if (!hasUngrouped && groupIds.size() == 1) return;
    snapshot();
    for (int row : rows) {
        shapes[row].extra.insert(QStringLiteral("group_id"), newGroup);
    }
    for (AnnotationShape& shape : shapes) {
        const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
        if (group.isDouble() && groupIds.contains(group.toInt()) &&
            group.toInt() != newGroup)
            shape.extra.insert(QStringLiteral("group_id"), newGroup);
    }
    m_canvas->setShapes(shapes);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::ungroupSelectedShapes() {
    const QList<QListWidgetItem*> selected = m_objects->selectedItems();
    if (selected.isEmpty()) return;
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    QSet<int> groupIds;
    for (QListWidgetItem* item : selected) {
        const int row = m_objects->row(item);
        if (row < 0 || row >= shapes.size()) continue;
        const QJsonValue group =
                shapes[row].extra.value(QStringLiteral("group_id"));
        if (group.isDouble()) groupIds.insert(group.toInt());
    }
    if (groupIds.isEmpty()) return;
    for (QListWidgetItem* item : selected) {
        const int row = m_objects->row(item);
        if (row >= 0 && row < shapes.size() && shapes[row].locked) return;
    }
    snapshot();
    for (AnnotationShape& shape : shapes) {
        const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
        if (!shape.locked && group.isDouble() &&
            groupIds.contains(group.toInt()))
            shape.extra.insert(QStringLiteral("group_id"), QJsonValue::Null);
    }
    m_canvas->setShapes(shapes);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::relationDialog(int index) {
    // Upstream _relation_dialog: pick a subject/object pair and a predicate,
    // then persist {subject_id, object_id, label, score} in the sidecar's
    // relations array. An existing relation (index >= 0) opens pre-filled
    // with a Delete button (done(2)).
    const QVector<AnnotationShape> shapes = m_canvas->shapes();
    QVector<int> usable;
    for (int i = 0; i < shapes.size(); ++i)
        if (!shapes[i].points.isEmpty()) usable.append(i);
    if (usable.size() < 2) {
        QMessageBox::information(this, tr("Create Relation"),
                                 tr("At least two shapes are required."));
        return;
    }
    QJsonArray relations =
            m_document.value(QStringLiteral("relations")).toArray();
    if (index >= relations.size()) index = -1;
    const QJsonObject relation =
            index >= 0 ? relations.at(index).toObject() : QJsonObject();
    // Resolve the persisted ids (or legacy positional indices) for prefill.
    int currentSubject = -1;
    int currentObject = -1;
    if (index >= 0) {
        for (const QJsonValue& value : relationOverlay()) {
            const QJsonObject row = value.toObject();
            if (row.value(QStringLiteral("source_index")).toInt(-1) != index)
                continue;
            currentSubject =
                    row.value(QStringLiteral("subject_index")).toInt(-1);
            currentObject = row.value(QStringLiteral("object_index")).toInt(-1);
            break;
        }
    }
    const QString currentLabel = relationLabel(relation);
    const QSet<int> selected = m_canvas->selectedIndices();
    QDialog dialog(this);
    dialog.setWindowTitle(index >= 0 ? tr("Edit Relation")
                                     : tr("Create Relation"));
    auto* form = new QFormLayout(&dialog);
    auto* subjectCombo = new QComboBox(&dialog);
    auto* objectCombo = new QComboBox(&dialog);
    for (int shapeIndex : usable) {
        const QString entry = QStringLiteral("%1: %2")
                                      .arg(shapeIndex)
                                      .arg(shapes[shapeIndex].label);
        subjectCombo->addItem(entry, shapeIndex);
        objectCombo->addItem(entry, shapeIndex);
    }
    const auto preselect = [&usable](QComboBox* combo, int wanted) {
        const int row = usable.indexOf(wanted);
        if (row >= 0) combo->setCurrentIndex(row);
    };
    if (index >= 0) {
        preselect(subjectCombo, currentSubject);
        preselect(objectCombo, currentObject);
    } else if (selected.size() == 2) {
        const QList<int> pair = selected.values();
        subjectCombo->setCurrentIndex(usable.indexOf(pair.first()));
        objectCombo->setCurrentIndex(usable.indexOf(pair.last()));
    } else {
        objectCombo->setCurrentIndex(1);
    }
    auto* predicateEdit = new QLineEdit(&dialog);
    predicateEdit->setPlaceholderText(tr("Relation label"));
    predicateEdit->setText(currentLabel);
    form->addRow(tr("Subject"), subjectCombo);
    form->addRow(tr("Predicate"), predicateEdit);
    form->addRow(tr("Object"), objectCombo);
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    if (index >= 0) {
        auto* remove =
                buttons->addButton(tr("Delete"), QDialogButtonBox::ActionRole);
        remove->setIcon(newIcon(QStringLiteral("trash")));
        connect(remove, &QPushButton::clicked, &dialog,
                [&dialog] { dialog.done(2); });
    }
    form->addRow(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    while (true) {
        const int result = dialog.exec();
        if (result == 2) {
            deleteRelation(index);
            return;
        }
        if (result != QDialog::Accepted) return;
        const int subject = subjectCombo->currentData().toInt();
        const int object = objectCombo->currentData().toInt();
        const QString predicate = predicateEdit->text().trimmed();
        if (subject == object || predicate.isEmpty()) {
            QMessageBox::warning(
                    &dialog, tr("Create Relation"),
                    tr("Choose two different shapes and enter a relation "
                       "label."));
            continue;
        }
        // An unchanged edit is not a modification (upstream returns as well).
        if (index >= 0 && subject == currentSubject &&
            object == currentObject && predicate == currentLabel)
            return;
        // Upstream assigns other_data["shape_id"] lazily when a shape
        // joins a relation.
        const auto shapeId = [&](int shapeIndex) {
            const QJsonValue existing =
                    shapes[shapeIndex].extra.value(QStringLiteral("shape_id"));
            if (existing.isString() && !existing.toString().isEmpty())
                return existing.toString();
            const QString created = newRelationShapeId();
            m_canvas->setShapeId(shapeIndex, created);
            return created;
        };
        QJsonObject edge;
        edge.insert(QStringLiteral("subject_id"), shapeId(subject));
        edge.insert(QStringLiteral("object_id"), shapeId(object));
        edge.insert(QStringLiteral("label"), predicate);
        edge.insert(QStringLiteral("score"), QJsonValue::Null);
        if (index >= 0)
            relations.replace(index, edge);
        else
            relations.append(edge);
        break;
    }
    m_document.insert(QStringLiteral("relations"), relations);
    // Relations are part of the annotation: creating or editing one resets the
    // review state like the source CHECKED_FIELD reset.
    m_document.insert(QStringLiteral("checked"), false);
    syncAnnotationChecked();
    syncRelations();
    setDirty(true);
}

void AnnotationWindow::deleteRelation(int index) {
    // Upstream delete_selected_relation: drop the relation and uncheck the
    // annotation so the review state reflects the edited content.
    QJsonArray relations =
            m_document.value(QStringLiteral("relations")).toArray();
    if (index < 0 || index >= relations.size()) return;
    relations.removeAt(index);
    m_document.insert(QStringLiteral("relations"), relations);
    m_document.insert(QStringLiteral("checked"), false);
    syncAnnotationChecked();
    syncRelations();
    setDirty(true);
}

void AnnotationWindow::syncRelations() {
    // Publish the sidecar's relations through the filter; the canvas overlay
    // draws the filter's visible rows.
    const QJsonArray overlay = relationOverlay();
    m_relationFilter->loadRelations(overlay);
    if (!overlay.isEmpty()) {
        m_relationFilterDock->setVisible(true);
        m_relationFilterDock->parentWidget()->setVisible(true);
    }
    m_canvas->setRelations(m_relationFilter->visibleRelations());
}

QJsonArray AnnotationWindow::relationOverlay() const {
    // Upstream _relation_segments resolves subject_id/object_id through the
    // shapes' other_data["shape_id"] and skips an edge whose endpoint is
    // missing or equal; the filter and canvas keep consuming index rows.
    const QVector<AnnotationShape> shapes = m_canvas->shapes();
    QHash<QString, int> byId;
    for (int i = 0; i < shapes.size(); ++i) {
        const QJsonValue id = shapes[i].extra.value(QStringLiteral("shape_id"));
        if (id.isString()) byId.insert(id.toString(), i);
    }
    QJsonArray overlay;
    const QJsonArray relations =
            m_document.value(QStringLiteral("relations")).toArray();
    for (int i = 0; i < relations.size(); ++i) {
        const QJsonObject relation = relations.at(i).toObject();
        const int subject = relationShapeIndex(
                relation, QStringLiteral("subject_id"),
                QStringLiteral("subject_index"), byId, shapes.size());
        const int object = relationShapeIndex(
                relation, QStringLiteral("object_id"),
                QStringLiteral("object_index"), byId, shapes.size());
        if (subject < 0 || object < 0 || subject == object) continue;
        QJsonObject row = relation;
        row.insert(QStringLiteral("source_index"), i);
        row.insert(QStringLiteral("subject_index"), subject);
        row.insert(QStringLiteral("object_index"), object);
        row.insert(QStringLiteral("subject"), shapes[subject].label);
        row.insert(QStringLiteral("object"), shapes[object].label);
        row.insert(QStringLiteral("predicate"), relationLabel(relation));
        const QJsonValue type = relation.value(QStringLiteral("type"));
        row.insert(QStringLiteral("type"),
                   type.isString() ? type
                                   : QJsonValue(QStringLiteral("semantic")));
        const QJsonValue score = relation.value(QStringLiteral("score"));
        row.insert(QStringLiteral("score"),
                   score.isDouble() ? score : QJsonValue(1.0));
        overlay.append(row);
    }
    return overlay;
}

int AnnotationWindow::relationIndexAt(int row) const {
    // The canvas only holds the filter's visible subset, so an overlay row
    // maps back onto the sidecar index by its source_index (-1 for a
    // transient inference row).
    const QJsonArray visible = m_relationFilter->visibleRelations();
    if (row < 0 || row >= visible.size()) return -1;
    return visible.at(row)
            .toObject()
            .value(QStringLiteral("source_index"))
            .toInt(-1);
}

void AnnotationWindow::manageRelations() {
    // Upstream manage_relations: list every saved relation, preview the
    // selected one on the canvas and edit or delete it via the relation
    // dialog. Rows whose shapes are gone are skipped like the source.
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Manage Relations"));
    dialog.resize(480, 320);
    auto* layout = new QVBoxLayout(&dialog);
    auto* list = new QListWidget(&dialog);
    layout->addWidget(list);
    auto* edit = new QPushButton(tr("Edit"), &dialog);
    edit->setIcon(newIcon(QStringLiteral("edit")));
    edit->setEnabled(false);
    auto* close = new QPushButton(tr("Close"), &dialog);
    auto* buttons = new QHBoxLayout;
    buttons->addWidget(edit);
    buttons->addStretch();
    buttons->addWidget(close);
    layout->addLayout(buttons);
    const auto refresh = [this, list] {
        list->clear();
        const QVector<AnnotationShape> shapes = m_canvas->shapes();
        const QJsonArray overlay = relationOverlay();
        for (const QJsonValue& value : overlay) {
            const QJsonObject edge = value.toObject();
            auto* item = new QListWidgetItem(
                    QStringLiteral("%1 [%2] %3 %4 [%5] (%6)")
                            .arg(shapes[edge.value(QStringLiteral(
                                                           "subject_index"))
                                                .toInt()]
                                         .label)
                            .arg(edge.value(QStringLiteral("subject_index"))
                                         .toInt())
                            .arg(edge.value(QStringLiteral("predicate"))
                                         .toString())
                            .arg(shapes[edge.value(QStringLiteral(
                                                           "object_index"))
                                                .toInt()]
                                         .label)
                            .arg(edge.value(QStringLiteral("object_index"))
                                         .toInt())
                            .arg(edge.value(QStringLiteral("score")).toDouble(),
                                 0, 'f', 2),
                    list);
            item->setData(Qt::UserRole,
                          edge.value(QStringLiteral("source_index")).toInt(-1));
        }
    };
    const auto preview = [this](int index) {
        // A filtered-out row simply does not highlight on the canvas.
        int row = -1;
        const int visibleCount = m_relationFilter->visibleRelations().size();
        for (int i = 0; i < visibleCount; ++i)
            if (relationIndexAt(i) == index) row = i;
        m_canvas->setHighlightedRelation(row);
    };
    const auto editCurrent = [this, list, refresh] {
        QListWidgetItem* item = list->currentItem();
        if (!item) return;
        relationDialog(item->data(Qt::UserRole).toInt());
        refresh();
    };
    refresh();
    connect(list, &QListWidget::itemSelectionChanged, &dialog,
            [list, edit, preview] {
                QListWidgetItem* item = list->currentItem();
                edit->setEnabled(item != nullptr);
                preview(item ? item->data(Qt::UserRole).toInt() : -1);
            });
    connect(list, &QListWidget::itemDoubleClicked, &dialog,
            [editCurrent](QListWidgetItem*) { editCurrent(); });
    connect(edit, &QPushButton::clicked, &dialog, editCurrent);
    connect(close, &QPushButton::clicked, &dialog, &QDialog::reject);
    dialog.exec();
    m_canvas->setHighlightedRelation(-1);
}

void AnnotationWindow::unionSelectedShapes() {
    const QList<QListWidgetItem*> selected = m_objects->selectedItems();
    if (selected.size() < 2) return;
    const QVector<AnnotationShape> source = m_canvas->shapes();
    QVector<int> rows;
    rows.reserve(selected.size());
    for (QListWidgetItem* item : selected) {
        const int row = m_objects->row(item);
        if (row >= 0 && row < source.size()) rows.append(row);
    }
    if (rows.size() < 2) return;
    for (int row : rows)
        if (source[row].locked) return;
    AnnotationShape merged = source[rows.last()];
    bool hasRectangle = false;
    double minX = std::numeric_limits<double>::infinity();
    double minY = std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();
    for (int row : rows) {
        const AnnotationShape& shape = source[row];
        if (shape.type == QStringLiteral("rectangle") &&
            shape.points.size() >= 4) {
            hasRectangle = true;
            for (const QPointF& point : shape.points) {
                minX = std::min(minX, point.x());
                minY = std::min(minY, point.y());
                maxX = std::max(maxX, point.x());
                maxY = std::max(maxY, point.y());
            }
        }
    }
    if (hasRectangle) {
        merged.type = QStringLiteral("rectangle");
        merged.points = {QPointF(minX, minY), QPointF(maxX, minY),
                         QPointF(maxX, maxY), QPointF(minX, maxY)};
    } else {
        QPainterPath path;
        bool first = true;
        for (int row : rows) {
            const QVector<QPointF>& points = source[row].points;
            if (points.size() < 3) continue;
            QPolygonF polygon;
            for (const QPointF& point : points) polygon.append(point);
            QPainterPath part;
            part.addPolygon(polygon);
            if (first) {
                path = part;
                first = false;
            } else
                path = path.united(part);
        }
        const QList<QPolygonF> polygons = path.toSubpathPolygons();
        if (polygons.isEmpty()) return;
        auto area = [](const QPolygonF& polygon) {
            double value = 0;
            for (int i = 0; i < polygon.size(); ++i) {
                const QPointF& a = polygon[i];
                const QPointF& b = polygon[(i + 1) % polygon.size()];
                value += a.x() * b.y() - b.x() * a.y();
            }
            return std::abs(value);
        };
        const QPolygonF* largest = &polygons.first();
        for (const QPolygonF& polygon : polygons)
            if (area(polygon) > area(*largest)) largest = &polygon;
        merged.type = QStringLiteral("polygon");
        merged.points.clear();
        for (const QPointF& point : *largest) merged.points.append(point);
    }
    snapshot();
    QVector<AnnotationShape> shapes;
    shapes.reserve(source.size() - rows.size() + 1);
    const QSet<int> removed = qtCompatQSetFromVector(rows);
    for (int i = 0; i < source.size(); ++i)
        if (!removed.contains(i)) shapes.append(source[i]);
    shapes.append(merged);
    m_canvas->setShapes(shapes);
    m_canvas->selectShape(shapes.size() - 1);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::copyShapes() {
    QJsonArray items;
    for (QListWidgetItem* item : m_objects->selectedItems()) {
        const int index = m_objects->row(item);
        if (index >= 0 && index < m_canvas->shapes().size())
            items.append(m_canvas->shapes()[index].toJson());
    }
    if (items.isEmpty() && m_canvas->selectedIndex() >= 0)
        items.append(m_canvas->shapes()[m_canvas->selectedIndex()].toJson());
    if (items.isEmpty()) return;
    m_internalShapeClipboard = items;
    if (m_systemClipboard) {
        auto* payload = new QMimeData;
        payload->setData("application/x-xanylabeling-shapes+json",
                         QJsonDocument(items).toJson(QJsonDocument::Compact));
        QApplication::clipboard()->setMimeData(payload);
    }
    m_pasteCount = 0;
    if (m_pasteAction) m_pasteAction->setEnabled(true);
    m_status->setText(tr("Copied %1 objects").arg(items.size()));
}

void AnnotationWindow::copyShapeCoordinates() {
    if (m_imagePath.isEmpty()) return;
    const int index = m_canvas->selectedIndex();
    if (index < 0 || index >= m_canvas->shapes().size()) return;
    const AnnotationShape& shape = m_canvas->shapes()[index];
    QStringList parts;
    if (shape.type == QStringLiteral("rectangle")) {
        // Source format: integer [x1, y1, x2, y2] from the outer corners.
        if (shape.points.size() < 3) return;
        parts << QString::number(int(shape.points[0].x()))
              << QString::number(int(shape.points[0].y()))
              << QString::number(int(shape.points[2].x()))
              << QString::number(int(shape.points[2].y()));
    } else {
        for (const QPointF& point : shape.points) {
            parts << QString::number(point.x()) << QString::number(point.y());
        }
    }
    QApplication::clipboard()->setText(
            QStringLiteral("[%1]").arg(parts.join(", ")));
    m_status->setText(tr("Copied shape coordinates"));
}

void AnnotationWindow::populateLabelFilterMenu(QMenu* menu) {
    menu->clear();
    auto* group = new QActionGroup(menu);
    group->setExclusive(true);
    QSet<QString> labels;
    if (m_canvas)
        for (const AnnotationShape& shape : m_canvas->shapes())
            if (!shape.label.isEmpty()) labels.insert(shape.label);
    const auto addOption = [menu, group](const QString& text, bool checked,
                                         const std::function<void()>& run) {
        QAction* action = menu->addAction(text);
        action->setCheckable(true);
        action->setChecked(checked);
        QObject::connect(action, &QAction::triggered, menu, [run]() { run(); });
        group->addAction(action);
    };
    addOption(tr("All Labels"), m_labelFilter.isEmpty(), [this]() {
        m_labelFilter.clear();
        applyObjectFilter();
    });
    for (const QString& label : labels.values()) {
        addOption(label, m_labelFilter == label, [this, label]() {
            m_labelFilter = label;
            applyObjectFilter();
        });
    }
}

void AnnotationWindow::populateGidFilterMenu(QMenu* menu) {
    menu->clear();
    auto* group = new QActionGroup(menu);
    group->setExclusive(true);
    QSet<int> gids;
    if (m_canvas)
        for (const AnnotationShape& shape : m_canvas->shapes()) {
            const QJsonValue value =
                    shape.extra.value(QStringLiteral("group_id"));
            if (value.isDouble()) gids.insert(value.toInt());
            // Shapes without a group id are only visible under
            // "All Group IDs", matching the source filter semantics, so
            // they get no dedicated entry.
        }
    const auto addOption = [menu, group](const QString& text, bool checked,
                                         const std::function<void()>& run) {
        QAction* action = menu->addAction(text);
        action->setCheckable(true);
        action->setChecked(checked);
        QObject::connect(action, &QAction::triggered, menu, [run]() { run(); });
        group->addAction(action);
    };
    addOption(tr("All Group IDs"), m_gidFilter < 0, [this]() {
        m_gidFilter = -1;
        applyObjectFilter();
    });
    QList<int> sorted = gids.values();
    std::sort(sorted.begin(), sorted.end());
    for (int gid : sorted) {
        addOption(QString::number(gid), m_gidFilter == gid, [this, gid]() {
            m_gidFilter = gid;
            applyObjectFilter();
        });
    }
}

void AnnotationWindow::applyObjectFilter() {
    if (!m_objects) return;
    const QVector<AnnotationShape> shapes =
            m_canvas ? m_canvas->shapes() : QVector<AnnotationShape>();
    for (int row = 0; row < m_objects->count(); ++row) {
        bool visible = true;
        if (row < shapes.size()) {
            const AnnotationShape& shape = shapes[row];
            if (!m_labelFilter.isEmpty() && shape.label != m_labelFilter)
                visible = false;
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            if (m_gidFilter >= 0 &&
                !(group.isDouble() && group.toInt() == m_gidFilter))
                visible = false;
        }
        m_objects->item(row)->setHidden(!visible);
    }
}

void AnnotationWindow::applyFileListCheckboxPolicy() {
    if (!m_files) return;
    for (int row = 0; row < m_files->count(); ++row) {
        QListWidgetItem* item = m_files->item(row);
        Qt::ItemFlags flags = item->flags();
        flags.setFlag(Qt::ItemIsUserCheckable, m_fileListCheckboxEditable);
        item->setFlags(flags);
    }
}

QString AnnotationWindow::openLabelDialog(const QString& initial,
                                          bool* accepted,
                                          QJsonObject* flagsOut,
                                          const QJsonObject& currentFlags,
                                          const QString& reviewStatus,
                                          QString* reviewOut,
                                          const AnnotationLabelContext& context,
                                          AnnotationLabelContext* contextOut,
                                          bool centered) {
    QStringList labels;
    for (int i = 0; i < m_labels->count(); ++i)
        labels.append(m_labels->item(i)->text());
    if (!initial.isEmpty() && !labels.contains(initial)) labels.append(initial);
    AnnotationLabelDialog dialog(labels, m_sortLabels, m_showLabelTextField,
                                 m_labelCompletion, m_fitToContentColumn,
                                 m_fitToContentRow, initial, this);
    // Upstream 02c8bd91: the object review selector only participates when
    // the caller tracks it; the dialog itself always defaults to pending.
    dialog.setReviewStatus(reviewStatus.isEmpty() ? QStringLiteral("pending")
                                                  : reviewStatus);
    dialog.setLabelContext(context);
    // The Label Flags template renders checkbox fields that follow the
    // label being chosen; the edited shape's current values apply only
    // while its label is still selected.
    if (flagsOut) {
        QString appliedLabel;
        const auto syncFlags = [this, &dialog, &appliedLabel, initial,
                                &currentFlags](const QString& label) {
            if (label.isEmpty() || label == appliedLabel) return;
            appliedLabel = label;
            dialog.setFlagFields(
                    m_labelFlags.value(label),
                    label == initial ? currentFlags : QJsonObject{});
        };
        syncFlags(initial);
        connect(dialog.findChild<QListWidget*>(
                        QStringLiteral("AnnotationLabelDialogList")),
                &QListWidget::currentTextChanged, this,
                [&syncFlags](const QString& label) { syncFlags(label); });
    }
    dialog.adjustSize();
    QScreen* screen = QGuiApplication::screenAt(QCursor::pos());
    if (!screen) screen = QGuiApplication::primaryScreen();
    if (screen) {
        const QRect bounds = screen->geometry();
        QRect frame = dialog.frameGeometry();
        if (centered || m_moveMode == QStringLiteral("center")) {
            frame.moveCenter(bounds.center());
        } else {
            frame.moveTopLeft(QCursor::pos());
            if (frame.right() > bounds.right()) frame.moveRight(bounds.right());
            if (frame.bottom() > bounds.bottom())
                frame.moveBottom(bounds.bottom());
        }
        dialog.move(frame.topLeft());
    }
    const int code = dialog.exec();
    if (accepted) *accepted = code == QDialog::Accepted;
    if (flagsOut) *flagsOut = dialog.selectedFlags();
    if (reviewOut)
        *reviewOut = code == QDialog::Accepted ? dialog.selectedReviewStatus()
                                               : QString();
    if (contextOut && code == QDialog::Accepted)
        *contextOut = dialog.labelContext();
    if (code == QDialog::Accepted && !dialog.selectedLabel().isEmpty()) {
        m_lastLabel = dialog.selectedLabel();
        m_lastGroupId = dialog.labelContext().groupId;
    }
    return code == QDialog::Accepted ? dialog.selectedLabel() : QString();
}

void AnnotationWindow::clearAutoLabelingMarks() {
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    shapes.erase(std::remove_if(shapes.begin(), shapes.end(),
                                [](const AnnotationShape& shape) {
                                    return isAutoLabelingMark(shape.label);
                                }),
                 shapes.end());
    m_canvas->clearPrompt();
    for (int i = m_labels->count() - 1; i >= 0; --i)
        if (isAutoLabelingMark(m_labels->item(i)->text()))
            delete m_labels->takeItem(i);
    if (shapes.size() == m_canvas->shapes().size()) return;
    snapshot();
    m_canvas->setShapes(shapes);
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::finishAutoLabelingObject() {
    if (m_inferenceRunning || (m_downloader && m_downloader->isBusy())) return;
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    const auto pending = std::find_if(
            shapes.begin(), shapes.end(), [](const AnnotationShape& shape) {
                return shape.label == QLatin1String("AUTOLABEL_OBJECT");
            });
    if (pending == shapes.end()) return;
    QString lastLabel = m_lastLabel;
    const int selected = m_canvas->selectedIndex();
    if (lastLabel.isEmpty() && selected >= 0 && selected < shapes.size())
        lastLabel = shapes[selected].label;
    if (lastLabel.isEmpty() || isAutoLabelingMark(lastLabel)) {
        lastLabel.clear();
        for (auto it = shapes.crbegin(); it != shapes.crend(); ++it)
            if (!isAutoLabelingMark(it->label)) {
                lastLabel = it->label;
                break;
            }
    }
    AnnotationLabelContext context;
    if (QSettings()
                .value(QStringLiteral("qAnyLabeling/autoUseLastGid"), false)
                .toBool()) {
        context.groupId = m_lastGroupId;
        if (!context.groupId.isValid())
            for (auto it = shapes.crbegin(); it != shapes.crend(); ++it)
                if (!isAutoLabelingMark(it->label) &&
                    it->extra.value(QStringLiteral("group_id")).isDouble()) {
                    context.groupId =
                            it->extra.value(QStringLiteral("group_id")).toInt();
                    break;
                }
    }
    QString label;
    QJsonObject flags;
    QString review = QStringLiteral("pending");
    if (m_autoUseLastLabel && !lastLabel.isEmpty()) {
        label = lastLabel;
    } else if (pending->extra.value(QStringLiteral("cache_label")).isString()) {
        label = pending->extra.value(QStringLiteral("cache_label")).toString();
        context.groupId.clear();
        context.description =
                pending->extra.value(QStringLiteral("cache_description"))
                        .toString();
    } else {
        bool accepted = false;
        label = openLabelDialog(lastLabel, &accepted, &flags, {}, review,
                                &review, context, &context);
        if (!accepted || label.isEmpty()) return;
    }
    if (!validateLabel(label)) {
        QMessageBox::warning(this, tr("Invalid label"),
                             tr("Invalid label '%1'").arg(label));
        return;
    }
    // The source initializes the first pending object before relabeling all.
    label = resetShapeAttributes(label, pending->extra);
    snapshot();
    for (auto& shape : shapes)
        if (shape.label == QLatin1String("AUTOLABEL_OBJECT")) {
            shape.label = label;
            shape.extra.insert(QStringLiteral("flags"), flags);
            shape.extra.insert(QStringLiteral("review_status"), review);
            applyLabelContext(shape.extra, context);
        }
    m_lastLabel = label;
    m_lastGroupId = context.groupId;
    shapes.erase(std::remove_if(shapes.begin(), shapes.end(),
                                [](const AnnotationShape& shape) {
                                    return isAutoLabelingMark(shape.label);
                                }),
                 shapes.end());
    m_canvas->setShapes(shapes);
    clearAutoLabelingMarks();
    updateObjects();
    setDirty(true);
}

void AnnotationWindow::uploadLabelFlags() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a specific flags file"), m_directory,
            tr("Label Flags Files (*.yaml);;All Files (*)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Label Flags"), file.errorString());
        return;
    }
    const AnnotationYamlResult parsed =
            parseAnnotationYaml(QString::fromUtf8(file.readAll()));
    if (!parsed.error.isEmpty() ||
        parsed.root.type != AnnotationYamlNode::Mapping) {
        QMessageBox::warning(this, tr("Label Flags"),
                             parsed.error.isEmpty()
                                     ? tr("The flags file must be a mapping "
                                          "of label to flag list")
                                     : parsed.error);
        return;
    }
    QHash<QString, QStringList> flags;
    for (const auto& entry : parsed.root.mapping) {
        if (entry.second.type != AnnotationYamlNode::Sequence ||
            entry.second.sequence.isEmpty()) {
            QMessageBox::warning(this, tr("Label Flags"),
                                 tr("Label %1 needs a non-empty list of flags")
                                         .arg(entry.first));
            return;
        }
        QStringList list;
        for (const AnnotationYamlNode& item : entry.second.sequence) {
            if (item.type != AnnotationYamlNode::Scalar ||
                item.scalar.isEmpty()) {
                QMessageBox::warning(
                        this, tr("Label Flags"),
                        tr("Label %1 needs a non-empty list of flags")
                                .arg(entry.first));
                return;
            }
            list.append(item.scalar);
        }
        flags.insert(entry.first, list);
        // Missing labels join the label list like the source upload does.
        bool exists = false;
        for (int i = 0; i < m_labels->count(); ++i)
            exists |= m_labels->item(i)->text() == entry.first;
        if (!exists) m_labels->addItem(entry.first);
    }
    m_labelFlags = flags;
    m_status->setText(tr("Uploading flags file successfully!"));
}

void AnnotationWindow::uploadShapeAttributes() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a specific shape attributes file"), m_directory,
            tr("Shape Attributes Files (*.json);;All Files (*)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Attributes"), file.errorString());
        return;
    }
    const QByteArray raw = file.readAll().trimmed();
    QJsonParseError parseError;
    const QJsonDocument parsed = QJsonDocument::fromJson(raw, &parseError);
    const auto invalid = [this](const QString& detail) {
        QMessageBox::warning(
                this, tr("Attributes"),
                tr("Invalid shape attribute configuration: %1").arg(detail));
    };
    if (parseError.error != QJsonParseError::NoError || !parsed.isObject()) {
        invalid(QStringLiteral("the root must be a JSON object"));
        return;
    }
    // Mirrors the source validate_shape_attributes_config contract.
    static const QSet<QString> kWidgetTypes{
            QStringLiteral("combobox"), QStringLiteral("radiobutton"),
            QStringLiteral("group_id"), QStringLiteral("lineedit")};
    const QJsonObject root = parsed.object();
    QHash<QString, QJsonObject> attributes;
    for (auto it = root.constBegin(); it != root.constEnd(); ++it) {
        if (it.key().startsWith(QStringLiteral("__"))) continue;
        if (!it.value().isObject()) {
            invalid(QStringLiteral("label %1 needs a property object")
                            .arg(it.key()));
            return;
        }
        attributes.insert(it.key(), it.value().toObject());
    }
    const QJsonObject widgetTypes =
            root.value(QStringLiteral("__widget_types__")).toObject();
    if (!root.value(QStringLiteral("__widget_types__")).isUndefined() &&
        !root.value(QStringLiteral("__widget_types__")).isObject()) {
        invalid(QStringLiteral("__widget_types__ must be a mapping"));
        return;
    }
    for (auto labelIt = widgetTypes.constBegin();
         labelIt != widgetTypes.constEnd(); ++labelIt) {
        if (!attributes.contains(labelIt.key())) {
            invalid(QStringLiteral("widget type label %1 is not defined")
                            .arg(labelIt.key()));
            return;
        }
        const QJsonObject properties = labelIt.value().toObject();
        for (auto propIt = properties.constBegin();
             propIt != properties.constEnd(); ++propIt) {
            if (!attributes.value(labelIt.key()).contains(propIt.key())) {
                invalid(QStringLiteral("widget type property %1 is not "
                                       "defined for label %2")
                                .arg(propIt.key(), labelIt.key()));
                return;
            }
            if (!kWidgetTypes.contains(propIt.value().toString())) {
                invalid(QStringLiteral("property %1 needs one of combobox, "
                                       "radiobutton, group_id or lineedit")
                                .arg(propIt.key()));
                return;
            }
        }
    }
    for (auto labelIt = attributes.constBegin();
         labelIt != attributes.constEnd(); ++labelIt) {
        const QJsonObject types = widgetTypes.value(labelIt.key()).toObject();
        for (auto propIt = labelIt.value().constBegin();
             propIt != labelIt.value().constEnd(); ++propIt) {
            const QString type = types.value(propIt.key())
                                         .toString(QStringLiteral("combobox"));
            const QJsonValue value = propIt.value();
            if ((type == QStringLiteral("combobox") ||
                 type == QStringLiteral("radiobutton"))) {
                if (!value.isArray()) {
                    invalid(QStringLiteral("%1/%2 needs a list of options")
                                    .arg(labelIt.key(), propIt.key()));
                    return;
                }
                for (const QJsonValue& option : value.toArray())
                    if (!option.isString() || option.toString().isEmpty()) {
                        invalid(QStringLiteral("%1/%2 needs a list of "
                                               "option strings")
                                        .arg(labelIt.key(), propIt.key()));
                        return;
                    }
                if (value.toArray().isEmpty()) {
                    invalid(QStringLiteral("%1/%2 needs a non-empty list")
                                    .arg(labelIt.key(), propIt.key()));
                    return;
                }
            } else if (type == QStringLiteral("lineedit")) {
                if (!value.isString()) {
                    invalid(QStringLiteral("%1/%2 needs a string default")
                                    .arg(labelIt.key(), propIt.key()));
                    return;
                }
            } else if (type == QStringLiteral("group_id")) {
                if (!value.isArray() || !value.toArray().isEmpty()) {
                    invalid(QStringLiteral("%1/%2 must be an empty list")
                                    .arg(labelIt.key(), propIt.key()));
                    return;
                }
            }
        }
    }
    m_attributes = attributes;
    m_attributeLabels.clear();
    for (const auto& member : AnnotationOrderedJson::members(raw))
        if (m_attributes.contains(member.first)) {
            m_attributeLabels.append(member.first);
            bool exists = false;
            for (int i = 0; i < m_labels->count(); ++i)
                exists |= m_labels->item(i)->text() == member.first;
            if (!exists) m_labels->addItem(member.first);
        }
    m_attributeWidgetTypes.clear();
    for (auto it = widgetTypes.constBegin(); it != widgetTypes.constEnd(); ++it)
        m_attributeWidgetTypes.insert(it.key(), it.value().toObject());
    m_status->setText(tr("Uploading shape attributes file successfully!"));
}

void AnnotationWindow::uploadLabelClasses() {
    const QString path = QFileDialog::getOpenFileName(
            this, tr("Select a specific label classes file"), m_directory,
            tr("Label Files (*.txt);;All Files (*)"));
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, tr("Label Classes"), file.errorString());
        return;
    }
    QStringList labels;
    QSet<QString> unique;
    for (const QString& line : splitLabelTextLines(file.readAll())) {
        const QString name = line.trimmed();
        if (name.isEmpty() || unique.contains(name)) continue;
        unique.insert(name);
        labels.append(name);
    }
    if (labels.isEmpty()) {
        QMessageBox::warning(this, tr("Label Classes"),
                             tr("No labels found in the file!"));
        return;
    }
    if (QMessageBox::warning(this, tr("Warning"),
                             tr("Current labels will be lost"),
                             QMessageBox::Ok | QMessageBox::Cancel,
                             QMessageBox::Cancel) != QMessageBox::Ok)
        return;
    m_labels->clear();
    m_labels->addItems(labels);
    m_canvas->setLabelOrder(labels);
    m_status->setText(tr("Successfully loaded %1 labels!").arg(labels.size()));
}

QString AnnotationWindow::resetShapeAttributes(QString label,
                                               QJsonObject& extra) {
    if (m_attributes.isEmpty() || isAutoLabelingMark(label)) return label;
    if (!m_attributes.contains(label)) {
        QString closest = m_attributeLabels.first();
        double best = 0;
        for (const QString& candidate : m_attributeLabels) {
            const double similarity =
                    AnnotationChatConfig::modelNameSimilarity(label, candidate);
            if (similarity > best) {
                closest = candidate;
                best = similarity;
            }
        }
        QMessageBox::warning(
                this, tr("Invalid label"),
                tr("Invalid label '%1' with validation type: %2!\n"
                   "Reset the label as %3.")
                        .arg(label,
                             m_attributeLabels.join(QStringLiteral(", ")),
                             closest));
        label = closest;
    }
    QJsonObject defaults;
    const QJsonObject definitions = m_attributes.value(label);
    for (auto it = definitions.constBegin(); it != definitions.constEnd(); ++it)
        defaults.insert(it.key(),
                        it.value().isArray() && !it.value().toArray().isEmpty()
                                ? it.value().toArray().first()
                                : it.value());
    extra.insert(QStringLiteral("attributes"), defaults);
    return label;
}

void AnnotationWindow::editShapeAttributes() {
    int index = m_canvas->selectedIndex();
    const QList<QListWidgetItem*> selected = m_objects->selectedItems();
    if (!selected.isEmpty()) index = m_objects->row(selected.first());
    if (index < 0 || index >= m_canvas->shapes().size()) return;
    const AnnotationShape current = m_canvas->shapes().at(index);
    const QJsonObject definitions = m_attributes.value(current.label);
    const QJsonObject types = m_attributeWidgetTypes.value(current.label);
    const QJsonObject existing =
            current.extra.value(QStringLiteral("attributes")).toObject();
    QDialog dialog(this);
    dialog.setWindowTitle(tr("Shape attributes - %1").arg(current.label));
    auto* form = new QFormLayout(&dialog);
    struct Field {
        QString property;
        QString type;
        QWidget* widget;
    };
    QVector<Field> fields;
    QSpinBox* gidBox = nullptr;
    for (auto it = definitions.constBegin(); it != definitions.constEnd();
         ++it) {
        const QString type =
                types.value(it.key()).toString(QStringLiteral("combobox"));
        if (type == QStringLiteral("group_id")) {
            gidBox = new QSpinBox(&dialog);
            gidBox->setRange(0, 999999);
            gidBox->setValue(
                    current.extra.value(QStringLiteral("group_id")).toInt());
            form->addRow(it.key(), gidBox);
            fields.append({it.key(), type, gidBox});
            continue;
        }
        if (type == QStringLiteral("lineedit")) {
            auto* edit =
                    new QLineEdit(existing.value(it.key()).toString(), &dialog);
            form->addRow(it.key(), edit);
            fields.append({it.key(), type, edit});
            continue;
        }
        auto* combo = new QComboBox(&dialog);
        for (const QJsonValue& option : it.value().toArray())
            combo->addItem(option.toString());
        combo->setCurrentText(existing.value(it.key()).toString());
        form->addRow(it.key(), combo);
        fields.append({it.key(), type, combo});
    }
    if (fields.isEmpty()) return;
    auto* buttons = new QDialogButtonBox(
            QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
    form->addRow(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    if (dialog.exec() != QDialog::Accepted) return;
    snapshot();
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    QJsonObject attributes =
            shapes[index].extra.value(QStringLiteral("attributes")).toObject();
    for (const Field& field : fields) {
        if (field.type == QStringLiteral("group_id")) {
            shapes[index].extra.insert(QStringLiteral("group_id"),
                                       gidBox->value());
            continue;
        }
        if (field.type == QStringLiteral("lineedit"))
            attributes.insert(field.property,
                              static_cast<QLineEdit*>(field.widget)->text());
        else
            attributes.insert(
                    field.property,
                    static_cast<QComboBox*>(field.widget)->currentText());
    }
    shapes[index].extra.insert(QStringLiteral("attributes"), attributes);
    m_canvas->setShapes(shapes);
    m_canvas->selectShape(index);
    updateObjects();
    setDirty(true);
    m_status->setText(tr("Shape attributes updated"));
}

void AnnotationWindow::onRelationSelected(const QJsonObject& relation) {
    const int subject =
            relation.value(QStringLiteral("subject_index")).toInt(-1);
    m_canvas->setHighlightedRelation(
            relation.value(QStringLiteral("row")).toInt(-1));
    if (subject >= 0 && subject < m_canvas->shapes().size())
        m_canvas->selectShape(subject);
    m_status->setText(
            tr("%1 %2 %3")
                    .arg(relation.value(QStringLiteral("subject")).toString(),
                         relation.value(QStringLiteral("predicate")).toString(),
                         relation.value(QStringLiteral("object")).toString()));
}

int AnnotationWindow::selectedRelateRectangles() const {
    int count = 0;
    for (int index : m_canvas->selectedIndices()) {
        if (index < 0 || index >= m_canvas->shapes().size()) continue;
        const AnnotationShape& shape = m_canvas->shapes().at(index);
        if (!shape.visible || shape.points.size() < 2 ||
            (shape.type != QStringLiteral("rectangle") &&
             shape.type != QStringLiteral("rotation")))
            continue;
        const QRectF bounds = QPolygonF(shape.points).boundingRect();
        if (bounds.width() >= 1.0 && bounds.height() >= 1.0) ++count;
    }
    return count;
}

QString AnnotationWindow::relateDetectorFilename() const {
    return m_relateOptions.detector.isEmpty()
                   ? RelateDetectors::defaultFilename()
                   : m_relateOptions.detector;
}

QString AnnotationWindow::relateDetectorPath() const {
    // The chosen detector (the YOLOE prompt-free segmenter of the official
    // image demo by default). Only cached, integrity-verified files are used
    // here; runDetection() downloads missing ones before the run starts.
    const auto assets = RelateDetectors::assets(relateDetectorFilename());
    if (assets.isEmpty()) return {};
    for (const auto& asset : assets) {
        const ecvAssetIntegrity::Anchor anchor{
                QCryptographicHash::Sha256,
                ecvAssetIntegrity::PinnedDigest(asset.filename)};
        if (!ecvAssetIntegrity::isVerified(asset.path, anchor, 1024 * 1024,
                                           true))
            return {};
    }
    return assets.first().path;
}

void AnnotationWindow::openRelateOptions() {
    RelateOptionsDialog dialog(m_relateOptions, RelateDetectors::catalog(),
                               this);
    if (dialog.exec() != QDialog::Accepted) return;
    m_relateOptions = dialog.options();
    QSettings settings;
    settings.beginGroup(QStringLiteral("qAnyLabeling"));
    settings.setValue(QStringLiteral("relateProfile"),
                      int(m_relateOptions.profile));
    settings.setValue(QStringLiteral("relateRelationThreshold"),
                      m_relateOptions.relationThreshold);
    settings.setValue(QStringLiteral("relateSpatialThreshold"),
                      m_relateOptions.spatialThreshold);
    settings.setValue(QStringLiteral("relateMaxRelations"),
                      m_relateOptions.maxRelations);
    settings.setValue(QStringLiteral("relateMaxSpatial"),
                      m_relateOptions.maxSpatial);
    settings.setValue(QStringLiteral("relateDecompose"),
                      m_relateOptions.decompose);
    settings.setValue(QStringLiteral("relateDetectConfidence"),
                      m_relateOptions.detectConfidence);
    settings.setValue(QStringLiteral("relateDetectIou"),
                      m_relateOptions.detectIou);
    settings.setValue(QStringLiteral("relateMaxBoxFraction"),
                      m_relateOptions.maxBoxFraction);
    settings.setValue(QStringLiteral("relateMaxBoxes"),
                      m_relateOptions.maxBoxes);
    settings.setValue(QStringLiteral("relateDetector"),
                      m_relateOptions.detector);
    settings.setValue(QStringLiteral("relatePredicates"),
                      m_relateOptions.predicates);
    settings.endGroup();
    // The options change what a run returns, so a result computed with the
    // old ones must not be applied.
    ++m_generation;
}

void AnnotationWindow::clearRelationOverlay() {
    if (m_canvas) m_canvas->clearRelations();
    if (m_relationFilter) m_relationFilter->clear();
    if (m_relationFilterDock) {
        m_relationFilterDock->hide();
        m_relationFilterDock->parentWidget()->hide();
    }
}

void AnnotationWindow::pasteShapes() {
    if (m_image.isNull()) return;
    QJsonArray items;
    if (m_systemClipboard) {
        const QMimeData* payload = QApplication::clipboard()->mimeData();
        if (!payload ||
            !payload->hasFormat("application/x-xanylabeling-shapes+json"))
            return;
        QJsonParseError error;
        const QJsonDocument document = QJsonDocument::fromJson(
                payload->data("application/x-xanylabeling-shapes+json"),
                &error);
        if (error.error != QJsonParseError::NoError || !document.isArray())
            return;
        items = document.array();
    } else {
        items = m_internalShapeClipboard;
    }
    if (items.isEmpty()) return;
    QVector<AnnotationShape> copied;
    QRectF bounds;
    bool hasPoint = false;
    for (const QJsonValue& value : items) {
        if (!value.isObject()) return;
        AnnotationShape shape = AnnotationShape::fromJson(value.toObject());
        if (shape.points.isEmpty()) return;
        // Upstream end_move(copy): a copied shape drops its shape_id and gets
        // a fresh one when it joins a relation.
        shape.extra.remove(QStringLiteral("shape_id"));
        for (const QPointF& point : shape.points) {
            if (!hasPoint) {
                bounds = QRectF(point, QSizeF(0, 0));
                hasPoint = true;
            } else
                bounds |= QRectF(point, QSizeF(0, 0));
        }
        copied.append(shape);
    }
    if (copied.isEmpty()) return;
    if (bounds.width() > m_image.width() ||
        bounds.height() > m_image.height()) {
        m_status->setText(tr("Copied objects exceed image bounds"));
        return;
    }
    const double requested = 10.0 * (++m_pasteCount);
    const QPointF delta(std::clamp(requested, -bounds.left(),
                                   double(m_image.width()) - bounds.right()),
                        std::clamp(requested, -bounds.top(),
                                   double(m_image.height()) - bounds.bottom()));
    snapshot();
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    int nextGroup = 0;
    for (const AnnotationShape& shape : shapes) {
        const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
        if (group.isDouble())
            nextGroup = std::max(nextGroup, group.toInt() + 1);
    }
    QHash<int, int> groups;
    for (AnnotationShape& shape : copied) {
        for (QPointF& point : shape.points) point += delta;
        const QJsonValue group = shape.extra.value(QStringLiteral("group_id"));
        if (group.isDouble()) {
            const int oldId = group.toInt();
            if (!groups.contains(oldId)) groups.insert(oldId, nextGroup++);
            shape.extra.insert(QStringLiteral("group_id"), groups.value(oldId));
        }
        shapes.append(shape);
    }
    m_canvas->setShapes(shapes);
    m_canvas->selectShape(shapes.size() - 1);
    updateObjects();
    setDirty(true);
    m_status->setText(tr("Pasted %1 objects").arg(copied.size()));
}

void AnnotationWindow::editSelectedLabel() {
    int index = m_canvas->selectedIndex();
    QVector<int> selected;
    for (int row = 0; row < m_objects->count(); ++row)
        if (m_objects->item(row)->isSelected()) selected.append(row);
    if (!selected.isEmpty()) index = selected.first();
    if (index < 0 || index >= m_canvas->shapes().size()) return;
    if (selected.isEmpty()) selected.append(index);
    const bool batch = selected.size() > 1;
    if (batch && !m_batchEditWarningShown) {
        if (QMessageBox::question(
                    this, tr("Batch Edit"),
                    tr("You are about to edit multiple shapes in batch mode. "
                       "This operation cannot be undone.\n\n"
                       "This warning will only be shown once. Do you want to "
                       "continue?"),
                    QMessageBox::Yes | QMessageBox::No,
                    QMessageBox::No) != QMessageBox::Yes)
            return;
        m_batchEditWarningShown = true;
    }
    const AnnotationShape current = m_canvas->shapes().at(index);
    bool accepted = false;
    QJsonObject chosenFlags;
    QString reviewStatus;
    const QJsonValue previousReviewValue =
            current.extra.value(QStringLiteral("review_status"));
    const QString previousReview = previousReviewValue.isString()
                                           ? previousReviewValue.toString()
                                           : QStringLiteral("pending");
    const AnnotationLabelContext currentContext =
            labelContextFromExtra(current.extra);
    AnnotationLabelContext chosenContext;
    QString label = openLabelDialog(
            current.label, &accepted, &chosenFlags,
            current.extra.value(QStringLiteral("flags")).toObject(),
            previousReview, &reviewStatus, currentContext, &chosenContext,
            batch);
    if (!accepted || label.isEmpty()) return;
    if (!validateLabel(label)) {
        QMessageBox::warning(this, tr("Invalid label"),
                             tr("Invalid label '%1'").arg(label));
        return;
    }
    if (!batch && label == current.label &&
        chosenFlags ==
                current.extra.value(QStringLiteral("flags")).toObject() &&
        reviewStatus == previousReview &&
        chosenContext.groupId == currentContext.groupId &&
        chosenContext.description == currentContext.description &&
        chosenContext.difficult == currentContext.difficult &&
        chosenContext.kieLinking == currentContext.kieLinking)
        return;

    if (!batch) snapshot();
    QVector<AnnotationShape> shapes = m_canvas->shapes();
    for (int row : selected) {
        if (label != shapes[row].label)
            label = resetShapeAttributes(label, shapes[row].extra);
        shapes[row].label = label;
        if (batch || !chosenFlags.isEmpty() ||
            shapes[row].extra.contains(QStringLiteral("flags")))
            shapes[row].extra.insert(QStringLiteral("flags"), chosenFlags);
        // The source batch popup applies its review state to every shape.
        if (!reviewStatus.isEmpty() &&
            (batch || reviewStatus != previousReview))
            shapes[row].extra.insert(QStringLiteral("review_status"),
                                     reviewStatus);
        applyLabelContext(shapes[row].extra, chosenContext);
    }
    m_lastLabel = label;
    m_canvas->setShapes(shapes);
    m_canvas->setSelectedShapes(selected);
    updateObjects();
    setDirty(true);
}

QVector<AnnotationShape> AnnotationWindow::remoteShapes(
        const QJsonArray& shapes, const QSize& imageSize) const {
    Q_UNUSED(imageSize);
    QVector<AnnotationShape> result;
    for (const QJsonValue& value : shapes) {
        const QJsonObject item = value.toObject();
        AnnotationShape shape;
        shape.label = item.value(QStringLiteral("label")).toString();
        shape.type = item.value(QStringLiteral("shape_type")).toString();
        if (shape.type.isEmpty()) shape.type = QStringLiteral("rectangle");
        const QJsonArray points =
                item.value(QStringLiteral("points")).toArray();
        for (const QJsonValue& point : points) {
            const QJsonArray xy = point.toArray();
            if (xy.size() >= 2)
                shape.points.append(
                        QPointF(xy.at(0).toDouble(), xy.at(1).toDouble()));
        }
        if (shape.points.isEmpty()) continue;
        const QJsonValue score = item.value(QStringLiteral("score"));
        if (score.isDouble())
            shape.extra.insert(QStringLiteral("score"), score);
        const QJsonValue difficult = item.value(QStringLiteral("difficult"));
        if (difficult.isBool())
            shape.extra.insert(QStringLiteral("difficult"), difficult);
        const QJsonValue description =
                item.value(QStringLiteral("description"));
        if (description.isString() && !description.toString().isEmpty())
            shape.extra.insert(QStringLiteral("description"), description);
        const QJsonValue groupId = item.value(QStringLiteral("group_id"));
        if (groupId.isDouble())
            shape.extra.insert(QStringLiteral("group_id"), groupId);
        const QJsonValue attributes = item.value(QStringLiteral("attributes"));
        if (attributes.isObject())
            shape.extra.insert(QStringLiteral("attributes"), attributes);
        // Upstream Shape(direction, flags, kie_linking) plus other_data
        // shape_id; direction serializes for rotation shapes only.
        if (shape.type == QStringLiteral("rotation") &&
            item.contains(QStringLiteral("direction")))
            shape.extra.insert(QStringLiteral("direction"),
                               item.value(QStringLiteral("direction")));
        const QJsonValue flags = item.value(QStringLiteral("flags"));
        if (flags.isObject())
            shape.extra.insert(QStringLiteral("flags"), flags);
        const QJsonValue kieLinking = item.value(QStringLiteral("kie_linking"));
        if (kieLinking.isArray())
            shape.extra.insert(QStringLiteral("kie_linking"), kieLinking);
        const QJsonValue shapeId = item.value(QStringLiteral("shape_id"));
        if (jsonTruthy(shapeId))
            shape.extra.insert(QStringLiteral("shape_id"), shapeId);
        result.append(shape);
    }
    return result;
}

void AnnotationWindow::startGroundingDinoInference() {
    if (m_image.isNull() || m_remoteInferenceRunning) return;
    if (!m_groundingDinoClient) {
        m_groundingDinoClient = new GroundingDinoApiClient(this);
        connect(m_groundingDinoClient, &GroundingDinoApiClient::finished, this,
                [this](const QJsonArray& shapes, const QString& error) {
                    m_remoteInferenceRunning = false;
                    updateActionState();
                    if (!error.isEmpty()) {
                        qany_log::log(
                                QStringLiteral("[Error] GroundingDINO API: %1")
                                        .arg(error));
                        m_status->setText(error);
                        return;
                    }
                    // Stale results (image or prompt changed mid-flight) are
                    // discarded without touching the canvas.
                    if (m_generation != m_remoteGeneration ||
                        m_promptRevision != m_remotePromptRevision)
                        return;
                    AnnotationInference result;
                    result.generation = m_generation;
                    result.promptRevision = m_promptRevision;
                    result.imagePath = m_imagePath;
                    result.modelPath = QStringLiteral("grounding_dino_api");
                    result.task = QStringLiteral("grounding_dino_api");
                    result.shapes = remoteShapes(shapes, m_image.size());
                    // Upstream replace = not
                    // toggle_preserve_existing_annotations.
                    result.replaceShapes = !m_replaceToggle->isChecked();
                    onInference(result);
                });
    }
    m_groundingDinoClient->setToken(GroundingDinoApiClient::configuredToken());
    // Validation failures are reported synchronously, so the busy flag and
    // the generation stamps are set before the request starts.
    m_remoteInferenceRunning = true;
    updateActionState();
    m_remoteGeneration = m_generation;
    m_remotePromptRevision = m_promptRevision;
    m_status->setText(tr("Running GroundingDINO API inference..."));
    m_groundingDinoClient->predict(
            m_image, m_samText->text(), float(m_confidence->value()),
            float(m_iou->value()), m_gdMode->currentData().toString());
}

void AnnotationWindow::ensureRemoteClient() {
    if (!m_remoteClient) {
        m_remoteClient = new RemoteServerClient(this);
        connect(m_remoteClient, &RemoteServerClient::predictResult, this,
                [this](const QJsonObject& data, const QString& error) {
                    m_remoteInferenceRunning = false;
                    updateActionState();
                    // Stale results (image or prompt changed mid-flight) are
                    // discarded without touching the canvas.
                    const bool stale =
                            m_generation != m_remoteGeneration ||
                            m_promptRevision != m_remotePromptRevision;
                    if (stale) {
                        m_status->setText(
                                tr("Remote request discarded after input "
                                   "changed"));
                        runPromptPreview();
                        return;
                    }
                    updateThumbnailDisplay();
                    if (!error.isEmpty()) {
                        qany_log::log(
                                QStringLiteral("[Error] Remote inference: %1")
                                        .arg(error));
                        m_status->setText(error);
                        return;
                    }
                    AnnotationInference result;
                    result.generation = m_generation;
                    result.promptRevision = m_promptRevision;
                    result.imagePath = m_imagePath;
                    result.modelPath = QStringLiteral("remote-server");
                    result.task = QStringLiteral("remote-server");
                    result.shapes = remoteShapes(
                            data.value(QStringLiteral("shapes")).toArray(),
                            m_image.size());
                    // Upstream: None and a missing "replace" both use the
                    // model's state, which the panel toggle drives.
                    const auto replace = data.value(QStringLiteral("replace"));
                    if (!replace.isNull() && !replace.isUndefined())
                        result.replaceShapes = jsonTruthy(replace);
                    else
                        result.replaceShapes = !m_replaceToggle->isChecked();
                    if (data.contains(QStringLiteral("description"))) {
                        result.description =
                                data.value(QStringLiteral("description"))
                                        .toString();
                        result.hasDescription = true;
                    }
                    result.relations =
                            data.value(QStringLiteral("relations")).toArray();
                    onInference(result);
                });
        connectRemoteVideoSignals();
    }
    QSettings settings;
    RemoteServerClient::Settings remote;
    remote.serverUrl =
            settings.value(QStringLiteral("qAnyLabeling/remoteServerUrl"),
                           QStringLiteral("http://127.0.0.1:8000"))
                    .toString();
    remote.apiKey =
            settings.value(QStringLiteral("qAnyLabeling/remoteServerApiKey"))
                    .toString();
    remote.timeoutSec =
            settings.value(QStringLiteral("qAnyLabeling/remoteServerTimeout"),
                           remote.timeoutSec)
                    .toInt();
    m_remoteClient->applySettings(remote);
}

void AnnotationWindow::startRemoteInference() {
    if (m_image.isNull() || m_remoteInferenceRunning || m_remoteVideoRunning)
        return;
    ensureRemoteClient();
    if (m_remoteClient->settings().serverUrl.isEmpty() ||
        m_remoteModelId.isEmpty()) {
        m_remoteClient->cancelModelFetch();
        m_remoteModelRequest = RemoteModelRequest::None;
        openRemoteServerSettings();
        return;
    }
    fetchRemoteModels(true);
}

void AnnotationWindow::fetchRemoteModels(bool predict) {
    ensureRemoteClient();
    if (m_remoteModelRequest == RemoteModelRequest::Inference)
        m_remoteInferenceRunning = false;
    updateActionState();
    m_remoteModelRequest = predict ? RemoteModelRequest::Inference
                                   : RemoteModelRequest::Controls;
    if (predict) {
        m_remoteInferenceRunning = true;
        updateActionState();
        m_remoteGeneration = m_generation;
        m_remotePromptRevision = m_promptRevision;
    }
    // The batch mode is a server-side contract declared in /v1/models
    // (upstream get_batch_processing_mode parity), so every run starts with
    // a cheap probe that routes between the plain predict and the
    // video-session flow.
    m_status->setText(
            tr("Resolving remote model (%1)...").arg(m_remoteModelId));
    m_remoteClient->fetchModels();
}

void AnnotationWindow::onRemoteModelsFetched(const QJsonObject& data,
                                             const QString& error) {
    const bool predict = m_remoteModelRequest == RemoteModelRequest::Inference;
    m_remoteModelRequest = RemoteModelRequest::None;
    if (predict) m_remoteInferenceRunning = false;
    updateActionState();
    if (predict && (m_generation != m_remoteGeneration ||
                    m_promptRevision != m_remotePromptRevision)) {
        m_status->setText(tr("Remote request discarded after input changed"));
        runPromptPreview();
        return;
    }
    {
        const QSignalBlocker blocker(m_remoteModel);
        m_remoteModel->clear();
        for (const auto& id : m_remoteClient->annotationModelIds(data)) {
            const auto model = data.value(id).toObject();
            m_remoteModel->addItem(
                    model.value(QStringLiteral("display_name")).toString(id),
                    id);
            const int row = m_remoteModel->count() - 1;
            m_remoteModel->setItemData(row, model, Qt::UserRole + 1);
            m_remoteModel->setItemData(row, m_remoteModel->itemText(row),
                                       Qt::ToolTipRole);
        }
        const int restore = m_remoteModel->findData(m_remoteModelId);
        m_remoteModel->setCurrentIndex(restore < 0 ? 0 : restore);
    }
    m_remoteModelId = m_remoteModel->currentData().toString();
    updateRemoteControls();
    if (!error.isEmpty()) {
        qany_log::log(
                QStringLiteral("[Error] Remote model list: %1").arg(error));
        m_status->setText(error);
        return;
    }
    if (m_remoteModelId.isEmpty()) {
        m_status->setText(tr("No remote annotation models available"));
        return;
    }
    if (!predict) {
        m_status->setText(tr("Remote models ready"));
        return;
    }
    if (m_remoteBatchMode == QLatin1String("video")) {
        startRemoteVideoFlow();
        return;
    }
    runRemotePredict();
}

void AnnotationWindow::updateRemoteControls() {
    m_remoteModel->setToolTip(m_remoteModel->currentText());
    const QJsonObject model =
            m_remoteModel->currentData(Qt::UserRole + 1).toJsonObject();
    // Upstream set_model_id + set_task before get_batch_processing_mode: a
    // persisted task the server no longer declares falls back to the first
    // available task (update_task_mode_ui selects index 0).
    // Resolving metadata before each frame must not reset the user's class
    // selection. setModelId owns defaults when the model/metadata changes.
    const bool modelChanged = m_remoteClient->modelId() != m_remoteModelId ||
                              m_remoteClient->modelInfo() != model;
    if (modelChanged) m_remoteClient->setModelId(m_remoteModelId, model);
    QString taskId = m_remoteTaskId;
    const QJsonArray tasks =
            model.value(QStringLiteral("available_tasks")).toArray();
    if (!tasks.isEmpty() && !taskId.isEmpty()) {
        bool declared = false;
        for (const auto& value : tasks)
            declared |= value.toObject().value(QStringLiteral("id")) == taskId;
        if (!declared) taskId.clear();
    }
    if (taskId.isEmpty() && !tasks.isEmpty())
        taskId = tasks.at(0).toObject().value(QStringLiteral("id")).toString();
    {
        const QSignalBlocker blocker(m_remoteTask);
        m_remoteTask->clear();
        for (const auto& value : tasks) {
            const auto task = value.toObject();
            const QString id = task.value(QStringLiteral("id")).toString();
            m_remoteTask->addItem(
                    task.value(QStringLiteral("name")).toString(id), id);
            m_remoteTask->setItemData(
                    m_remoteTask->count() - 1,
                    m_remoteTask->itemText(m_remoteTask->count() - 1),
                    Qt::ToolTipRole);
        }
        m_remoteTask->setCurrentIndex(m_remoteTask->findData(taskId));
    }
    m_remoteTask->setVisible(!tasks.isEmpty());
    m_remoteTask->setToolTip(m_remoteTask->currentText());
    m_remoteTaskId = taskId;
    QSettings settings;
    settings.setValue(QStringLiteral("qAnyLabeling/remoteServerModel"),
                      m_remoteModelId);
    settings.setValue(QStringLiteral("qAnyLabeling/remoteServerTask"),
                      m_remoteTaskId);
    m_remoteClient->setTask(taskId);
    QJsonObject active;
    if (tasks.isEmpty()) {
        for (const auto& value :
             model.value(QStringLiteral("widgets")).toArray()) {
            const auto widget = value.toObject();
            active.insert(widget.value(QStringLiteral("name")).toString(),
                          widget);
        }
    } else {
        for (const auto& value : tasks) {
            const auto task = value.toObject();
            if (task.value(QStringLiteral("id")) == taskId)
                active =
                        task.value(QStringLiteral("active_widgets")).toObject();
        }
    }
    QHash<QString, QWidget*> controls{
            {QStringLiteral("button_run"),
             findChild<QPushButton*>(QStringLiteral("AnnotationRunModel"))},
            {QStringLiteral("edit_conf"), m_confidence},
            {QStringLiteral("edit_iou"), m_iou},
            {QStringLiteral("edit_text"), m_samText},
            {QStringLiteral("button_classes_filter"), m_classesFilterButton},
            {QStringLiteral("button_reset_tracker"), m_resetTracker},
            {QStringLiteral("toggle_preserve_existing_annotations"),
             m_replaceToggle},
            {QStringLiteral("mask_fineness_slider"), m_maskFineness},
            {QStringLiteral("mask_fineness_value_label"), m_maskFinenessLabel},
            {QStringLiteral("output_select_combobox"), m_groundingOutput}};
    for (auto* control : m_modelPanel->findChildren<QWidget*>()) {
        const QString name = control->property("remoteWidget").toString();
        if (!name.isEmpty()) controls.insert(name, control);
    }
    if (modelChanged) {
        for (const auto& item :
             model.value(QStringLiteral("widgets")).toArray()) {
            const auto widget = item.toObject();
            const auto value = widget.value(QStringLiteral("value"));
            auto* control = controls.value(
                    widget.value(QStringLiteral("name")).toString());
            if (!control || value.isNull() || value.isUndefined()) continue;
            if (control == m_confidence || control == m_iou ||
                control == m_maskFineness)
                control->setProperty("value", value.toVariant());
            else if (control == m_replaceToggle)
                m_replaceToggle->setChecked(jsonTruthy(value));
            else if (control == m_samText)
                m_samText->setText(value.toVariant().toString());
            else if (auto* label = qobject_cast<QLabel*>(control))
                label->setText(value.toVariant().toString());
        }
    }
    for (auto it = controls.constBegin(); it != controls.constEnd(); ++it) {
        it.value()->setVisible(active.contains(it.key()));
        const auto widget = active.value(it.key()).toObject();
        if (widget.contains(QStringLiteral("tooltip")))
            it.value()->setToolTip(
                    widget.value(QStringLiteral("tooltip")).toString());
    }
    const auto text = active.value(QStringLiteral("edit_text")).toObject();
    if (text.contains(QStringLiteral("placeholder")))
        m_samText->setPlaceholderText(
                text.value(QStringLiteral("placeholder")).toString());
    m_remoteBatchMode = m_remoteClient->batchProcessingMode();
}

void AnnotationWindow::runRemotePredict() {
    m_remoteInferenceRunning = true;
    updateActionState();
    m_remoteGeneration = m_generation;
    m_remotePromptRevision = m_promptRevision;
    QVariantMap params;
    params.insert(QStringLiteral("conf_threshold"), m_confidence->value());
    params.insert(QStringLiteral("iou_threshold"), m_iou->value());
    params.insert(QStringLiteral("epsilon_factor"), maskEpsilon());
    const QString textPrompt = m_samText->text();
    if (!textPrompt.isEmpty())
        params.insert(QStringLiteral("text_prompt"), textPrompt);
    QVariantList marks;
    for (const auto& mark : m_canvas->promptMarks()) {
        QVariantList coordinates{int(mark.points[0].x()),
                                 int(mark.points[0].y())};
        if (mark.type == QLatin1String("rectangle"))
            coordinates << int(mark.points[2].x()) << int(mark.points[2].y());
        marks.append(QVariantMap{
                {QStringLiteral("type"), mark.type},
                {QStringLiteral("data"), coordinates},
                {QStringLiteral("label"),
                 mark.label == QLatin1String("AUTOLABEL_ADD") ? 1 : 0}});
    }
    if (!marks.isEmpty()) params.insert(QStringLiteral("marks"), marks);
    // current_task / filter_classes and the prompt rule are owned by the
    // client (setModelId / setTask), exactly as upstream predict_shapes.
    m_status->setText(
            tr("Running remote inference (%1)...").arg(m_remoteModelId));
    m_remoteClient->predict(m_image, m_imagePath, m_remoteModelId, params);
}

void AnnotationWindow::connectRemoteVideoSignals() {
    connect(m_remoteClient, &RemoteServerClient::modelsFetched, this,
            &AnnotationWindow::onRemoteModelsFetched);

    // Session init finished: prompt the current frame with the text box or
    // the canvas points (converted to relative coords, upstream parity).
    connect(m_remoteClient, &RemoteServerClient::videoInitFinished, this,
            [this](const QString& sessionId, const QString& error) {
                Q_UNUSED(sessionId);
                m_remoteInferenceRunning = false;
                updateActionState();
                if (!error.isEmpty()) {
                    m_remoteVideoRunning = false;
                    updateActionState();
                    qany_log::log(
                            QStringLiteral("[Error] Remote video init: %1")
                                    .arg(error));
                    m_status->setText(error);
                    return;
                }
                m_remoteInferenceRunning = true;
                updateActionState();
                m_remoteGeneration = m_generation;
                m_remotePromptRevision = m_promptRevision;
                QVariantMap params;
                params.insert(QStringLiteral("conf_threshold"),
                              m_confidence->value());
                params.insert(QStringLiteral("epsilon_factor"), maskEpsilon());
                const QString textPrompt = m_samText->text();
                if (!textPrompt.isEmpty()) {
                    m_status->setText(tr("Prompting frame %1 with text...")
                                              .arg(m_remotePromptFrame));
                    m_remoteClient->videoPromptText(textPrompt,
                                                    m_remotePromptFrame,
                                                    m_remoteModelId, params);
                    return;
                }
                const AnnotationPrompt prompt = m_canvas->prompt();
                if (!prompt.positive.isEmpty() || !prompt.negative.isEmpty()) {
                    const QSize size = m_image.size();
                    QVariantList points;
                    QVariantList labels;
                    for (const QPointF& point : prompt.positive) {
                        points.append(QVariantList{point.x() / size.width(),
                                                   point.y() / size.height()});
                        labels.append(1);
                    }
                    for (const QPointF& point : prompt.negative) {
                        points.append(QVariantList{point.x() / size.width(),
                                                   point.y() / size.height()});
                        labels.append(0);
                    }
                    m_status->setText(tr("Prompting frame %1 with points...")
                                              .arg(m_remotePromptFrame));
                    m_remoteClient->videoPromptPoints(points, labels,
                                                      m_remotePromptFrame,
                                                      m_remoteModelId, params);
                    return;
                }
                m_remoteVideoRunning = false;
                updateActionState();
                m_status->setText(
                        tr("Add a text or point prompt for the remote video "
                           "model"));
            });

    // Prompt finished: the prompt-frame shapes go through the regular
    // inference path, then propagation fills the remaining frames.
    connect(m_remoteClient, &RemoteServerClient::videoPromptFinished, this,
            [this](const QJsonArray& masks, const QString& error) {
                if (!error.isEmpty()) {
                    m_remoteVideoRunning = false;
                    updateActionState();
                    m_remoteInferenceRunning = false;
                    updateActionState();
                    qany_log::log(
                            QStringLiteral("[Error] Remote video prompt: %1")
                                    .arg(error));
                    m_status->setText(error);
                    return;
                }
                if (m_generation != m_remoteGeneration ||
                    m_promptRevision != m_remotePromptRevision) {
                    m_remoteVideoRunning = false;
                    updateActionState();
                    m_remoteInferenceRunning = false;
                    updateActionState();
                    m_status->setText(
                            tr("Inference inputs changed; run again"));
                    return;
                }
                m_remoteInferenceRunning = false;
                updateActionState();
                AnnotationInference result;
                result.generation = m_generation;
                result.promptRevision = m_promptRevision;
                result.imagePath = m_imagePath;
                result.modelPath = QStringLiteral("remote-server");
                result.task = QStringLiteral("remote-server");
                result.shapes = remoteShapes(masks, m_image.size());
                onInference(result);
                m_status->setText(tr("Propagating masks across frames..."));
                m_remoteClient->videoPropagate(m_remoteModelId, 0, -1);
            });

    connect(m_remoteClient, &RemoteServerClient::videoPropagateStarted, this,
            [this](int totalFrames, int startFrameIndex) {
                m_status->setText(tr("Propagating %1 frames from %2...")
                                          .arg(totalFrames)
                                          .arg(startFrameIndex));
            });
    connect(m_remoteClient, &RemoteServerClient::videoPropagateProgress, this,
            [this](int frame) {
                m_status->setText(tr("Propagating frame %1...").arg(frame + 1));
            });

    // Propagation finished: save every frame's masks into its sidecar
    // (upstream save_auto_labeling_result parity); the prompt frame is
    // already on the canvas, and the session is released either way.
    connect(m_remoteClient, &RemoteServerClient::videoPropagateFinished, this,
            [this](const QJsonObject& results, const QString& error) {
                m_remoteVideoRunning = false;
                updateActionState();
                m_remoteInferenceRunning = false;
                updateActionState();
                if (!error.isEmpty()) {
                    qany_log::log(
                            QStringLiteral("[Error] Remote propagation: %1")
                                    .arg(error));
                    m_status->setText(error);
                    return;
                }
                int saved = 0;
                for (auto it = results.constBegin(); it != results.constEnd();
                     ++it) {
                    bool ok = false;
                    const int frameIndex = it.key().toInt(&ok);
                    if (!ok || frameIndex < 0 ||
                        frameIndex >= m_remoteFramePaths.size() ||
                        frameIndex == m_remotePromptFrame)
                        continue;
                    const QJsonArray masks =
                            it.value()
                                    .toObject()
                                    .value(QStringLiteral("masks"))
                                    .toArray();
                    if (masks.isEmpty()) continue;
                    saveRemoteShapesToSidecar(m_remoteFramePaths.at(frameIndex),
                                              remoteShapes(masks, QSize()));
                    ++saved;
                }
                m_status->setText(
                        tr("Remote propagation saved %1 frames").arg(saved));
            });
}

void AnnotationWindow::startRemoteVideoFlow() {
    if (m_remoteVideoRunning) return;
    // Frame set: the file list mirrors the upstream image_list; a lone
    // image degrades to a single-frame session.
    QStringList frames;
    if (m_files) {
        for (int i = 0; i < m_files->count(); ++i) {
            const QString path =
                    m_files->item(i)->data(Qt::UserRole).toString();
            if (!path.isEmpty()) frames.append(path);
        }
    }
    if (frames.isEmpty()) frames.append(m_imagePath);
    if (!frames.contains(m_imagePath)) frames.append(m_imagePath);
    // Safety bound: /v1/video/init posts every frame's file bytes at once
    // (upstream parity), so cap the request before the base64 payload can
    // exhaust the process on very large folders.
    if (frames.size() > 2000) {
        m_remoteVideoRunning = false;
        updateActionState();
        m_status->setText(tr("Remote video sessions support at most 2000 "
                             "frames (got %1)")
                                  .arg(frames.size()));
        return;
    }
    m_remotePromptFrame = frames.indexOf(m_imagePath);
    m_remoteFramePaths = frames;
    m_remoteVideoRunning = true;
    updateActionState();
    m_status->setText(tr("Uploading %1 frames to the remote session...")
                              .arg(frames.size()));
    const QStringList uris = m_remoteClient->frameDataUris(frames);
    m_remoteClient->videoInit(uris, m_remoteModelId);
}

void AnnotationWindow::saveRemoteShapesToSidecar(
        const QString& imagePath, const QVector<AnnotationShape>& shapes) {
    const QString sidecar = sidecarPathFor(imagePath);
    QJsonObject document;
    QFile input(sidecar);
    if (input.exists() && input.open(QIODevice::ReadOnly)) {
        const QJsonDocument parsed = QJsonDocument::fromJson(input.readAll());
        if (parsed.isObject()) document = parsed.object();
    }
    int imageHeight = document.value(QStringLiteral("imageHeight")).toInt();
    int imageWidth = document.value(QStringLiteral("imageWidth")).toInt();
    if (imageHeight <= 0 || imageWidth <= 0) {
        // Header fields only — QImageReader avoids a full decode.
        QImageReader reader(imagePath);
        const QSize size = reader.size();
        imageHeight = size.height();
        imageWidth = size.width();
    }
    QJsonArray shapeArray;
    for (const AnnotationShape& shape : shapes)
        shapeArray.append(shape.toJson());
    document.insert(QStringLiteral("version"), annotationFormatVersion());
    if (!document.contains(QStringLiteral("flags")))
        document.insert(QStringLiteral("flags"), QJsonObject());
    document.insert(QStringLiteral("imageData"), QJsonValue::Null);
    document.insert(QStringLiteral("imagePath"),
                    QFileInfo(imagePath).fileName());
    document.insert(QStringLiteral("imageHeight"), imageHeight);
    document.insert(QStringLiteral("imageWidth"), imageWidth);
    document.insert(QStringLiteral("shapes"), shapeArray);
    QSaveFile output(sidecar);
    if (!output.open(QIODevice::WriteOnly) ||
        output.write(QJsonDocument(document).toJson(QJsonDocument::Indented)) <
                0 ||
        !output.commit()) {
        qany_log::log(
                QStringLiteral("[Error] Unable to save remote frame %1: %2")
                        .arg(sidecar, output.errorString()));
    }
}

void AnnotationWindow::openRemoteServerSettings() {
    if (!m_remoteDialog) {
        m_remoteDialog = new RemoteServerDialog(this);
        connect(m_remoteDialog, &QDialog::accepted, this, [this]() {
            const RemoteServerClient::Settings remote =
                    m_remoteDialog->settings();
            QSettings settings;
            settings.setValue(QStringLiteral("qAnyLabeling/remoteServerUrl"),
                              remote.serverUrl);
            settings.setValue(QStringLiteral("qAnyLabeling/remoteServerApiKey"),
                              remote.apiKey);
            settings.setValue(
                    QStringLiteral("qAnyLabeling/remoteServerTimeout"),
                    remote.timeoutSec);
            m_remoteModelId = m_remoteDialog->selectedModelId();
            m_remoteTaskId = m_remoteDialog->selectedTaskId();
            settings.setValue(QStringLiteral("qAnyLabeling/remoteServerModel"),
                              m_remoteModelId);
            settings.setValue(QStringLiteral("qAnyLabeling/remoteServerTask"),
                              m_remoteTaskId);
            if (m_remoteClient) m_remoteClient->setModelId({}, {});
            ++m_generation;
            ++m_promptRevision;
            fetchRemoteModels(false);
        });
    }
    QSettings settings;
    RemoteServerClient::Settings remote;
    remote.serverUrl =
            settings.value(QStringLiteral("qAnyLabeling/remoteServerUrl"),
                           QStringLiteral("http://127.0.0.1:8000"))
                    .toString();
    remote.apiKey =
            settings.value(QStringLiteral("qAnyLabeling/remoteServerApiKey"))
                    .toString();
    remote.timeoutSec =
            settings.value(QStringLiteral("qAnyLabeling/remoteServerTimeout"),
                           remote.timeoutSec)
                    .toInt();
    m_remoteDialog->setSettings(remote);
    m_remoteDialog->setSelectedModelId(m_remoteModelId);
    m_remoteDialog->setSelectedTaskId(m_remoteTaskId);
    m_remoteDialog->exec();
}

bool AnnotationWindow::validateLabel(const QString& label) const {
    // Upstream validate_label semantics: null (empty here) accepts every
    // label; "exact" requires an exact match against the unique label
    // list. Wired into the batch-edit dialog (editLabels) apply path and
    // available to future label-entry sites.
    if (m_validateLabel != QStringLiteral("exact")) return true;
    if (!m_labels) return true;
    for (int i = 0; i < m_labels->count(); ++i)
        if (m_labels->item(i)->data(Qt::UserRole).toString() == label)
            return true;
    return false;
}

void AnnotationWindow::runPromptPreview() {
    if (m_pendingPromptGeneration != m_generation) return;
    const auto prompt = m_canvas->prompt();
    const QString filename = m_quant->currentData().toString();
    const auto model = std::find_if(
            m_models.cbegin(), m_models.cend(), [&](const Model& entry) {
                return entry.family == m_model->currentText() &&
                       entry.filename == filename;
            });
    if (model != m_models.cend() &&
        model->task == QStringLiteral("remote-server")) {
        if (!isVisible() || m_image.isNull() || m_skipRemotePrediction ||
            m_canvas->promptMarks().isEmpty()) {
            m_pendingPromptGeneration = 0;
            return;
        }
        if (m_remoteInferenceRunning || m_remoteVideoRunning) return;
        m_pendingPromptGeneration = 0;
        startRemoteInference();
        return;
    }
    if (!isVisible() || m_image.isNull() || m_batchRunning ||
        m_automaticMasksRequested || model == m_models.cend() ||
        (model->task != QStringLiteral("sam3-pvs") &&
         model->task != QStringLiteral("sam3-count") &&
         !annotationIsYoloMobileSam(model->task) &&
         model->task != QStringLiteral("grounding-sam") &&
         model->task != QStringLiteral("grounding-sam2") &&
         model->task != QStringLiteral("openvision")) ||
        (prompt.positive.isEmpty() && prompt.negative.isEmpty() &&
         !prompt.useBox)) {
        m_pendingPromptGeneration = 0;
        return;
    }
    // A running request completes once. Subsequent mark edits replace this
    // intent instead of queueing images or inference jobs.
    if (m_inferenceRunning || m_downloader->isBusy()) return;
    m_pendingPromptGeneration = 0;
    runDetection();
}

void AnnotationWindow::updateDownloadProgress(qint64 received, qint64 total) {
    m_downloadRow->show();
    m_downloadProgress->setRange(0, total > 0 ? 100 : 0);
    if (total > 0)
        m_downloadProgress->setValue(
                qBound(0, int(100.0 * received / total), 100));
    m_downloadLabel->setText(
            ecvModelDownloader::formatDownloadProgress(received, total));
    m_status->setText(m_downloadLabel->text());
    updateActionState();
}

void AnnotationWindow::runDetection() {
    if (m_image.isNull() || m_inferenceRunning || m_downloader->isBusy())
        return;
    m_pendingPromptGeneration = 0;
    const QString filename = m_quant->currentData().toString();
    const auto found =
            std::find_if(m_models.cbegin(), m_models.cend(),
                         [&filename, this](const Model& model) {
                             return model.filename == filename &&
                                    model.family == m_model->currentText();
                         });
    if (found == m_models.cend()) return;
    if (found->task == QStringLiteral("remote-server") ||
        found->task == QStringLiteral("grounding_dino_api")) {
        // No local weights: the configured service is the backend, so skip
        // the catalog download path and dispatch straight to the HTTP client.
        startInference(found->filename);
        return;
    }
    const auto download = [this](const ecvModelDownloader::Request& request) {
        // Cache hits may finish synchronously; show before dispatch, then
        // freeze controls against the downloader's actual ownership state.
        updateDownloadProgress(0, 0);
        m_downloader->download(request);
        updateActionState();
    };
    if (found->task == QStringLiteral("sam3-count") &&
        m_canvas->prompt().exemplarBoxes.isEmpty()) {
        m_status->setText(tr("Add an exemplar rectangle"));
        return;
    }
    const bool sam = found->task == QStringLiteral("sam3-pvs");
    const bool yoloMobileSam = annotationIsYoloMobileSam(found->task);
    const bool depthModel = found->task.startsWith(QStringLiteral("depth"));
    const bool gkd = found->task == QStringLiteral("gkd");
    const bool face = found->task == QStringLiteral("facedetect");
    const bool deeplsd = found->task == QStringLiteral("deeplsd");
    const bool aliked = found->task == QStringLiteral("aliked");
    const bool textPrompt = sam && found->supportsText &&
                            !m_samText->text().trimmed().isEmpty();
    const bool samSelectedBoxes = sam && !m_automaticMasksRequested &&
                                  !m_batchRunning && !textPrompt &&
                                  m_canvas->prompt().positive.isEmpty() &&
                                  m_canvas->prompt().negative.isEmpty() &&
                                  !m_canvas->prompt().useBox &&
                                  !m_canvas->selectedIndices().isEmpty();
    if (sam && !m_automaticMasksRequested && !textPrompt && !samSelectedBoxes &&
        m_canvas->prompt().positive.isEmpty() &&
        m_canvas->prompt().negative.isEmpty() && !m_canvas->prompt().useBox) {
        m_status->setText(
                tr("Add a SAM point or box, or select detection boxes"));
        return;
    }
    if (gkd && m_samText->text().trimmed().isEmpty() &&
        m_gkdSupportPoints.isEmpty()) {
        m_status->setText(
                tr("Enter comma-separated keypoint names or select visual "
                   "support points"));
        return;
    }
    const bool openVocabulary = found->task == QStringLiteral("world") ||
                                found->task == QStringLiteral("yoloe");
    const bool visualPrompt = !m_batchRunning &&
                              found->task == QStringLiteral("yoloe") &&
                              !m_canvas->selectedIndices().isEmpty();
    if (found->task == QStringLiteral("yoloe") && found->supportsText &&
        !visualPrompt && m_samText->text().trimmed().isEmpty()) {
        m_status->setText(tr(
                "Enter comma-separated class names or select a visual prompt"));
        return;
    }
    const bool rfdetr = found->task.startsWith(QStringLiteral("rfdetr-"));
    const bool dfine = found->task.startsWith(QStringLiteral("dfine-"));
    const bool rmbg = found->task == QStringLiteral("rmbg");
    const bool ocr = found->task == QStringLiteral("ocr");
    const bool tagging = found->task == QStringLiteral("ram") ||
                         found->task == QStringLiteral("ram-caption");
    const bool relate = found->task == QStringLiteral("relate");
    const bool attribute = found->task == QStringLiteral("attribute");
    const bool wevisone = found->task == WeVisOneLabeling::prefix();
    const QString wevisoneTask =
            wevisone ? m_wevisoneTask->currentData().toString() : QString();
    if (wevisone) {
        // Keep the prompt checks ahead of the downloads so an unusable
        // prompt never fetches the weights first.
        if (WeVisOneLabeling::needsText(wevisoneTask) &&
            m_samText->text().trimmed().isEmpty()) {
            m_status->setText(tr("Enter a category or expression"));
            return;
        }
        if (WeVisOneLabeling::usesReferenceBoxes(wevisoneTask) &&
            m_canvas->selectedIndices().isEmpty()) {
            m_status->setText(
                    tr("Select a reference box for Visual Prompting"));
            return;
        }
    }
    const bool grounding = found->task == QStringLiteral("groundingdino") ||
                           found->task == QStringLiteral("openvision") ||
                           (found->task == QStringLiteral("grounding-sam2") ||
                            found->task == QStringLiteral("grounding-sam"));
    if (found->task == QStringLiteral("groundingdino") &&
        m_samText->text().trimmed().isEmpty()) {
        m_status->setText(tr("Enter objects separated by '.'"));
        return;
    }
    const bool florence = found->task == QStringLiteral("florence2");
    if (florence) {
        const auto* task =
                aicore_vision_language_task_at(m_florenceTask->currentIndex());
        if (!task) return;
        if (task->input_kind == AICORE_VISION_LANGUAGE_TEXT &&
            m_samText->text().trimmed().isEmpty()) {
            m_status->setText(tr("Enter a category or expression"));
            return;
        }
        if (task->input_kind == AICORE_VISION_LANGUAGE_REGION &&
            !m_canvas->prompt().useBox &&
            m_canvas->selectedIndices().isEmpty()) {
            m_status->setText(
                    tr("Draw or select a region box before running this task"));
            return;
        }
    }
    const QString directory = modelCacheDirectory(found->task);
    if (directory.isEmpty()) {
        m_status->setText(tr("Model cache is unavailable"));
        return;
    }
    const QString path = found->localPath.isEmpty()
                                 ? QDir(directory).filePath(found->filename)
                                 : found->localPath;
    if (found->task == QStringLiteral("depth-nested")) {
        const char* metricName = "depth-anything-nested-metric.gguf";
        const aicore_model_entry* metric =
                aicore_model_by_filename(AICORE_MODEL_FAMILY_DEPTH, metricName);
        if (!metric || !metric->download_url) {
            m_status->setText(tr("Nested metric model unavailable"));
            return;
        }
        const QString metricPath =
                QDir(directory).filePath(QString::fromLatin1(metricName));
        const ecvAssetIntegrity::Anchor metricAnchor{
                QCryptographicHash::Sha256,
                ecvAssetIntegrity::PinnedDigest(
                        QString::fromLatin1(metricName))};
        if (!ecvAssetIntegrity::isVerified(metricPath, metricAnchor,
                                           1024 * 1024, true)) {
            QDir().mkpath(QFileInfo(metricPath).absolutePath());
            ecvModelDownloader::Request request;
            request.url = QString::fromUtf8(metric->download_url);
            request.destPath = metricPath;
            request.minBytes = 1024 * 1024;
            request.contentAnchor = metricAnchor;
            m_runAfterDownload = true;
            m_downloadGeneration = m_generation;
            m_downloadImagePath = m_imagePath;
            m_downloadFilename = filename;
            m_status->setText(
                    tr("Downloading %1").arg(QString::fromLatin1(metricName)));
            download(request);
            return;
        }
    }
    if (face && !m_faceLandmark->currentData().toString().isEmpty()) {
        const QString landmarkFilename =
                m_faceLandmark->currentData().toString();
        const QByteArray nameBytes = landmarkFilename.toUtf8();
        const aicore_facedetect_model_entry* landmark =
                aicore_facedetect_model_by_filename(nameBytes.constData());
        if (!landmark || !landmark->download_url) {
            m_status->setText(tr("Face landmark model unavailable"));
            return;
        }
        const QString landmarkPath = QDir(directory).filePath(landmarkFilename);
        const ecvAssetIntegrity::Anchor landmarkAnchor{
                QCryptographicHash::Sha256,
                ecvAssetIntegrity::PinnedDigest(landmarkFilename)};
        if (!ecvAssetIntegrity::isVerified(landmarkPath, landmarkAnchor,
                                           1024 * 1024, true)) {
            QDir().mkpath(QFileInfo(landmarkPath).absolutePath());
            ecvModelDownloader::Request request;
            request.url = QString::fromUtf8(landmark->download_url);
            request.destPath = landmarkPath;
            request.minBytes = 1024 * 1024;
            request.contentAnchor = landmarkAnchor;
            m_runAfterDownload = true;
            m_downloadGeneration = m_generation;
            m_downloadImagePath = m_imagePath;
            m_downloadFilename = filename;
            m_status->setText(tr("Downloading %1").arg(landmarkFilename));
            download(request);
            return;
        }
    }
    if (ocr) {
        // Det partner: same quantization tier, verified/downloaded into the
        // same cache directory before the rec model runs.
        const QString detFilename = ocrDetPartner(filename);
        if (detFilename.isEmpty()) {
            m_status->setText(tr("OCR det model unavailable"));
            return;
        }
        QStringList dependencies{detFilename};
        if (m_ocrAngleClassifier->isChecked())
            dependencies.append(ocrClassifierPartner(filename));
        const QString layoutFilename = m_ocrLayout->currentData().toString();
        if (!layoutFilename.isEmpty()) dependencies.append(layoutFilename);
        for (const QString& dependency : dependencies) {
            const QString detPath = QDir(directory).filePath(dependency);
            const ecvAssetIntegrity::Anchor detAnchor{
                    QCryptographicHash::Sha256,
                    ecvAssetIntegrity::PinnedDigest(dependency)};
            if (!ecvAssetIntegrity::isVerified(detPath, detAnchor, 1024,
                                               true)) {
                const aicore_ocr_model_entry* det =
                        aicore_ocr_model_by_filename(
                                dependency.toUtf8().constData());
                if (!det ||
                    (!det->download_url && !QFileInfo(detPath).isFile())) {
                    m_status->setText(tr("Place the converted OCR model in %1")
                                              .arg(detPath));
                    return;
                }
                QDir().mkpath(QFileInfo(detPath).absolutePath());
                ecvModelDownloader::Request request;
                request.url = QString::fromUtf8(det->download_url);
                request.destPath = detPath;
                request.minBytes = 1024;
                request.contentAnchor = detAnchor;
                m_runAfterDownload = true;
                m_downloadGeneration = m_generation;
                m_downloadImagePath = m_imagePath;
                m_downloadFilename = filename;
                m_status->setText(tr("Downloading %1").arg(dependency));
                download(request);
                return;
            }
        }
    }
    if (openVocabulary && found->supportsText && !visualPrompt &&
        !m_samText->text().trimmed().isEmpty()) {
        const QString textFilename = m_textModel->currentData().toString();
        const auto encoder =
                std::find_if(m_textModels.cbegin(), m_textModels.cend(),
                             [&textFilename](const Model& item) {
                                 return item.filename == textFilename;
                             });
        if (encoder == m_textModels.cend()) {
            m_status->setText(tr("Text encoder unavailable"));
            return;
        }
        const QString textPath = QDir(directory).filePath(textFilename);
        const ecvAssetIntegrity::Anchor textAnchor{
                QCryptographicHash::Sha256,
                ecvAssetIntegrity::PinnedDigest(textFilename)};
        if (!ecvAssetIntegrity::isVerified(textPath, textAnchor, 1024 * 1024,
                                           true)) {
            if (encoder->url.isEmpty()) {
                m_status->setText(tr("Text encoder download URL unavailable"));
                return;
            }
            ecvModelDownloader::Request request;
            request.url = encoder->url;
            request.destPath = textPath;
            request.minBytes = 1024 * 1024;
            request.contentAnchor = textAnchor;
            m_runAfterDownload = true;
            m_downloadGeneration = m_generation;
            m_downloadImagePath = m_imagePath;
            m_downloadFilename = filename;
            m_status->setText(tr("Downloading %1").arg(textFilename));
            download(request);
            return;
        }
    }
    if ((found->task == QStringLiteral("world") ||
         found->task == QStringLiteral("detect")) &&
        !m_objectTagger->currentData().toString().isEmpty()) {
        const QString tagFile = m_objectTagger->currentData().toString();
        const auto tag = std::find_if(
                m_models.cbegin(), m_models.cend(), [&](const Model& item) {
                    return item.task == QStringLiteral("ram") &&
                           item.filename == tagFile;
                });
        std::unique_ptr<char, decltype(&aicore_tagging_free_buffer)> directory(
                aicore_tagging_model_cache_dir(), aicore_tagging_free_buffer);
        if (tag == m_models.cend() || !directory) {
            m_status->setText(tr("Object tagging model is unavailable"));
            return;
        }
        const QString tagPath =
                QDir(QString::fromUtf8(directory.get())).filePath(tagFile);
        const ecvAssetIntegrity::Anchor tagAnchor{
                QCryptographicHash::Sha256,
                ecvAssetIntegrity::PinnedDigest(tagFile)};
        if (!ecvAssetIntegrity::isVerified(tagPath, tagAnchor, 1024 * 1024,
                                           true)) {
            if (tag->url.isEmpty()) {
                m_status->setText(tr("Model download URL is unavailable"));
                return;
            }
            QDir().mkpath(QFileInfo(tagPath).absolutePath());
            ecvModelDownloader::Request request;
            request.url = tag->url;
            request.destPath = tagPath;
            request.minBytes = 1024 * 1024;
            request.contentAnchor = tagAnchor;
            m_runAfterDownload = true;
            m_downloadGeneration = m_generation;
            m_downloadImagePath = m_imagePath;
            m_downloadFilename = filename;
            m_status->setText(tr("Downloading %1").arg(tagFile));
            download(request);
            return;
        }
    }
    const ecvAssetIntegrity::Anchor anchor{
            QCryptographicHash::Sha256,
            !found->localPath.isEmpty() ? QByteArray()
            : found->digestHex.isEmpty()
                    ? ecvAssetIntegrity::PinnedDigest(filename)
                    : found->digestHex};
    if (ecvAssetIntegrity::isVerified(path, anchor, 64 * 1024, true)) {
        if (!found->classifierFilename.isEmpty()) {
            const QString classifierPath =
                    QDir(directory).filePath(found->classifierFilename);
            const ecvAssetIntegrity::Anchor classifierAnchor{
                    QCryptographicHash::Sha256,
                    ecvAssetIntegrity::PinnedDigest(found->classifierFilename)};
            if (!ecvAssetIntegrity::isVerified(classifierPath, classifierAnchor,
                                               1024 * 1024, true)) {
                const auto* partner = aicore_yolo_model_by_filename(
                        found->classifierFilename.toUtf8().constData());
                if (!partner ||
                    ((!partner->download_url || !*partner->download_url) &&
                     !QFileInfo(classifierPath).isFile())) {
                    m_status->setText(
                            tr("Place the converted classification model in %1")
                                    .arg(classifierPath));
                    return;
                }
                QDir().mkpath(QFileInfo(classifierPath).absolutePath());
                ecvModelDownloader::Request request;
                request.url = QString::fromUtf8(partner->download_url);
                request.destPath = classifierPath;
                request.minBytes = 1024 * 1024;
                request.contentAnchor = classifierAnchor;
                m_runAfterDownload = true;
                m_downloadGeneration = m_generation;
                m_downloadImagePath = m_imagePath;
                m_downloadFilename = filename;
                m_status->setText((request.url.isEmpty() ? tr("Verifying %1")
                                                         : tr("Downloading %1"))
                                          .arg(found->classifierFilename));
                download(request);
                return;
            }
        }
        if (!found->segmenterFilename.isEmpty()) {
            const auto* partner = aicore_sam3_model_by_filename(
                    found->segmenterFilename.toUtf8().constData());
            std::unique_ptr<char, decltype(&aicore_sam3_free_buffer)> directory(
                    aicore_sam3_model_cache_dir(), aicore_sam3_free_buffer);
            if (!partner || !directory) {
                m_status->setText(tr("SAM model catalog is unavailable"));
                return;
            }
            const QString partnerName = QString::fromUtf8(partner->filename);
            const QString partnerPath = QDir(QString::fromUtf8(directory.get()))
                                                .filePath(partnerName);
            const ecvAssetIntegrity::Anchor partnerAnchor{
                    QCryptographicHash::Sha256,
                    ecvAssetIntegrity::PinnedDigest(partnerName)};
            if (!ecvAssetIntegrity::isVerified(partnerPath, partnerAnchor,
                                               1024 * 1024, true)) {
                if (!partner->download_url &&
                    !QFileInfo(partnerPath).isFile()) {
                    m_status->setText(tr("Convert the local SAM model to %1")
                                              .arg(partnerPath));
                    return;
                }
                QDir().mkpath(QFileInfo(partnerPath).absolutePath());
                ecvModelDownloader::Request request;
                request.url = QString::fromUtf8(partner->download_url);
                request.destPath = partnerPath;
                request.minBytes = 1024 * 1024;
                request.contentAnchor = partnerAnchor;
                m_runAfterDownload = true;
                m_downloadGeneration = m_generation;
                m_downloadImagePath = m_imagePath;
                m_downloadFilename = filename;
                m_status->setText(tr("Downloading %1").arg(partnerName));
                download(request);
                return;
            }
        }
        // The detector stage needs its own files when fewer than two
        // rectangles are selected; fetch what is missing, one file per round
        // (the finished handler re-enters runDetection()).
        if (relate && selectedRelateRectangles() < 2) {
            for (const auto& asset :
                 RelateDetectors::assets(relateDetectorFilename())) {
                const ecvAssetIntegrity::Anchor assetAnchor{
                        QCryptographicHash::Sha256,
                        ecvAssetIntegrity::PinnedDigest(asset.filename)};
                if (ecvAssetIntegrity::isVerified(asset.path, assetAnchor,
                                                  1024 * 1024, true))
                    continue;
                QDir().mkpath(QFileInfo(asset.path).absolutePath());
                ecvModelDownloader::Request request;
                request.url = asset.url;
                request.destPath = asset.path;
                request.minBytes = 1024 * 1024;
                request.contentAnchor = assetAnchor;
                m_runAfterDownload = true;
                m_downloadGeneration = m_generation;
                m_downloadImagePath = m_imagePath;
                m_downloadFilename = filename;
                m_status->setText(tr("Downloading %1").arg(asset.filename));
                download(request);
                return;
            }
        }
        if (wevisone) {
            // mmproj and mask decoder of the selected VLM's family, one file
            // per round (the finished handler re-enters runDetection()).
            const QByteArray nameBytes = filename.toUtf8();
            for (const aicore_wevisone_model_role role :
                 {AICORE_WEVISONE_ROLE_MMPROJ, AICORE_WEVISONE_ROLE_DECODER}) {
                const auto* partner =
                        WeVisOneLabeling::partner(nameBytes.constData(), role);
                if (!partner || !partner->download_url) {
                    m_status->setText(
                            tr("WeVisOne-VL partner model unavailable"));
                    return;
                }
                const QString partnerName =
                        QString::fromUtf8(partner->filename);
                const QString partnerPath =
                        QDir(directory).filePath(partnerName);
                const ecvAssetIntegrity::Anchor partnerAnchor{
                        QCryptographicHash::Sha256,
                        ecvAssetIntegrity::PinnedDigest(partnerName)};
                if (ecvAssetIntegrity::isVerified(partnerPath, partnerAnchor,
                                                  1024 * 1024, true))
                    continue;
                QDir().mkpath(QFileInfo(partnerPath).absolutePath());
                ecvModelDownloader::Request request;
                request.url = QString::fromUtf8(partner->download_url);
                request.destPath = partnerPath;
                request.minBytes = 1024 * 1024;
                request.contentAnchor = partnerAnchor;
                m_runAfterDownload = true;
                m_downloadGeneration = m_generation;
                m_downloadImagePath = m_imagePath;
                m_downloadFilename = filename;
                m_status->setText(tr("Downloading %1").arg(partnerName));
                download(request);
                return;
            }
        }
        startInference(path);
        return;
    }
    if (!found->localPath.isEmpty()) {
        m_status->setText(
                tr("Custom GGUF is missing or invalid: %1").arg(path));
        return;
    }
    if (found->url.isEmpty() &&
        (!QFileInfo(path).isFile() || anchor.digestHex.isEmpty())) {
        m_status->setText(
                attribute ? tr("Place the converted attribute model in %1")
                                    .arg(path)
                : florence ? tr("Place the converted Florence-2 model in %1")
                                     .arg(path)
                : ocr ? tr("Place the converted OCR model in %1").arg(path)
                      : tr("Model download URL is unavailable"));
        return;
    }
    QDir().mkpath(QFileInfo(path).absolutePath());
    ecvModelDownloader::Request request;
    request.url = found->url;
    request.destPath = path;
    request.minBytes = 64 * 1024;
    request.contentAnchor = anchor;
    m_runAfterDownload = true;
    m_downloadGeneration = m_generation;
    m_downloadImagePath = m_imagePath;
    m_downloadFilename = filename;
    m_status->setText(found->url.isEmpty()
                              ? tr("Preparing...")
                              : tr("Downloading %1").arg(filename));
    download(request);
}

void AnnotationWindow::startInference(const QString& modelPath) {
    const QString filename = m_quant->currentData().toString();
    const auto model =
            std::find_if(m_models.cbegin(), m_models.cend(),
                         [&filename, this](const Model& item) {
                             return item.filename == filename &&
                                    item.family == m_model->currentText();
                         });
    if (model == m_models.cend()) return;
    const bool yoloMobileSam = annotationIsYoloMobileSam(model->task);
    if (model->task == QStringLiteral("remote-server")) {
        startRemoteInference();
        return;
    }
    if (model->task == QStringLiteral("grounding_dino_api")) {
        startGroundingDinoInference();
        return;
    }
    if (model->task == QStringLiteral("sam3-count") &&
        m_canvas->prompt().exemplarBoxes.isEmpty()) {
        m_status->setText(tr("Add an exemplar rectangle"));
        return;
    }
    const bool textPrompt = model->task == QStringLiteral("sam3-pvs") &&
                            model->supportsText &&
                            !m_samText->text().trimmed().isEmpty();
    const bool samSelectedBoxes = model->task == QStringLiteral("sam3-pvs") &&
                                  !m_automaticMasksRequested &&
                                  !m_batchRunning && !textPrompt &&
                                  m_canvas->prompt().positive.isEmpty() &&
                                  m_canvas->prompt().negative.isEmpty() &&
                                  !m_canvas->prompt().useBox &&
                                  !m_canvas->selectedIndices().isEmpty();
    if (model->task == QStringLiteral("sam3-pvs") &&
        !m_automaticMasksRequested && !textPrompt && !samSelectedBoxes &&
        m_canvas->prompt().positive.isEmpty() &&
        m_canvas->prompt().negative.isEmpty() && !m_canvas->prompt().useBox) {
        m_status->setText(
                tr("Add a SAM point or box, or select detection boxes"));
        return;
    }
    if (model->task == QStringLiteral("gkd") &&
        m_samText->text().trimmed().isEmpty() && m_gkdSupportPoints.isEmpty()) {
        m_status->setText(
                tr("Enter comma-separated keypoint names or select visual "
                   "support points"));
        return;
    }
    if (model->task == QStringLiteral("relate") && m_batchRunning) {
        // Edges refer to rectangles the user selected on this image, so there
        // is nothing to carry across an Auto Run range.
        finishBatch(
                tr("RelateAnything needs selected rectangles and is not "
                   "available in Auto Run"));
        return;
    }
    const bool openVocabulary = model->task == QStringLiteral("world") ||
                                model->task == QStringLiteral("yoloe");
    const bool visualPrompt = !m_batchRunning &&
                              model->task == QStringLiteral("yoloe") &&
                              !m_canvas->selectedIndices().isEmpty();
    if (model->task == QStringLiteral("yoloe") && model->supportsText &&
        !visualPrompt && m_samText->text().trimmed().isEmpty()) {
        m_status->setText(tr(
                "Enter comma-separated class names or select a visual prompt"));
        return;
    }
    const QString directory = modelCacheDirectory(model->task);
    AnnotationPrompt prompt = m_canvas->prompt();
    prompt.automaticMasks = m_automaticMasksRequested;
    m_automaticMasksRequested = false;
    if (prompt.automaticMasks) {
        prompt.positive.clear();
        prompt.negative.clear();
        prompt.useBox = false;
        prompt.rois.clear();
        prompt.roiSourceIndices.clear();
        prompt.roiLabels.clear();
        prompt.text.clear();
    }
    if (model->task == QStringLiteral("sam3-pvs")) {
        prompt.groundingOutput = m_groundingOutput->currentData().toString();
        prompt.groundingCrop = filename.startsWith(QStringLiteral("sam2")) &&
                               m_groundingCrop->isChecked();
        if (!m_batchRunning && !prompt.automaticMasks && !textPrompt &&
            !samSelectedBoxes)
            prompt.label = QStringLiteral("AUTOLABEL_OBJECT");
    }
    if (yoloMobileSam) {
        prompt.groundingOutput = m_groundingOutput->currentData().toString();
        if (!m_batchRunning && (!prompt.positive.isEmpty() ||
                                !prompt.negative.isEmpty() || prompt.useBox))
            prompt.label = QStringLiteral("AUTOLABEL_OBJECT");
    }
    prompt.catalogModelFilename = filename;
    prompt.clipImageModelPath = model->clipImageModelPath;
    prompt.clipTextModelPath = model->clipTextModelPath;
    if (!model->clipImageModelPath.isEmpty())
        prompt.clipClasses = model->recipeClasses;
    if (!m_classesFilterButton->isHidden())
        prompt.filterClasses = m_filterClasses;
    prompt.maskEpsilon = maskEpsilon();
    prompt.preserveShapes = m_replaceToggle->isChecked();
    prompt.ramTagMode = m_ramTagMode;
    prompt.ramDeleteTags = m_ramDeleteTags;
    prompt.ramFilterTags = m_ramFilterTags;
    bool supportsOcrSkipDetection = false;
    if (model->task == QStringLiteral("ocr")) {
        const QByteArray recFilename = model->filename.toUtf8();
        const auto* preset =
                aicore_ocr_preset_by_rec_filename(recFilename.constData());
        const QString presetId = preset && preset->id
                                         ? QString::fromUtf8(preset->id)
                                         : QString();
        supportsOcrSkipDetection =
                presetId.startsWith(QStringLiteral("ppocr-v4-")) ||
                presetId.startsWith(QStringLiteral("ppocr-v5-")) ||
                presetId.startsWith(QStringLiteral("ppocr-v6-"));
    }
    if (supportsOcrSkipDetection && m_ocrSkipButton->isChecked() &&
        !m_canvas->shapes().isEmpty()) {
        for (int index = 0; index < m_canvas->shapes().size(); ++index) {
            const AnnotationShape& shape = m_canvas->shapes().at(index);
            if (shape.type != QStringLiteral("rectangle") &&
                shape.type != QStringLiteral("rotation") &&
                shape.type != QStringLiteral("polygon")) {
                m_status->setText(
                        tr("Existing unsupported shape type. Only rectangle, "
                           "rotation and polygon shapes are supported for "
                           "detection boxes."));
                return;
            }
            if (!m_canvas->selectedIndices().contains(index) ||
                !shape.visible || shape.locked)
                continue;
            const QRectF bounds = QPolygonF(shape.points).boundingRect();
            if (bounds.width() < 1.0 || bounds.height() < 1.0) continue;
            prompt.rois.append(bounds);
            prompt.roiSourceIndices.append(index);
            prompt.ocrQuads.append(
                    shape.points.size() >= 3
                            ? shape.points
                            : QVector<QPointF>{bounds.topLeft(),
                                               bounds.topRight(),
                                               bounds.bottomRight(),
                                               bounds.bottomLeft()});
        }
        if (prompt.rois.isEmpty()) {
            m_status->setText(tr("Select at least one visible text region"));
            return;
        }
    }
    if (samSelectedBoxes) {
        QVector<int> selected = m_canvas->selectedIndices().values().toVector();
        std::sort(selected.begin(), selected.end());
        for (int index : selected) {
            if (index < 0 || index >= m_canvas->shapes().size()) continue;
            const AnnotationShape& shape = m_canvas->shapes().at(index);
            if (!shape.visible || shape.points.size() < 2 ||
                (shape.type != QStringLiteral("rectangle") &&
                 shape.type != QStringLiteral("rotation")))
                continue;
            const QRectF bounds = QPolygonF(shape.points).boundingRect();
            if (bounds.width() < 1.0 || bounds.height() < 1.0) continue;
            prompt.rois.append(bounds);
            prompt.roiSourceIndices.append(index);
            prompt.roiLabels.append(shape.label);
        }
        if (prompt.rois.isEmpty()) {
            m_status->setText(tr("Select at least one visible detection box"));
            return;
        }
    }
    if (model->task == QStringLiteral("relate")) {
        QVector<int> selected = m_canvas->selectedIndices().values().toVector();
        std::sort(selected.begin(), selected.end());
        for (int index : selected) {
            if (index < 0 || index >= m_canvas->shapes().size()) continue;
            const AnnotationShape& shape = m_canvas->shapes().at(index);
            if (!shape.visible || shape.points.size() < 2 ||
                (shape.type != QStringLiteral("rectangle") &&
                 shape.type != QStringLiteral("rotation")))
                continue;
            const QRectF bounds = QPolygonF(shape.points).boundingRect();
            if (bounds.width() < 1.0 || bounds.height() < 1.0) continue;
            prompt.rois.append(bounds);
            prompt.roiSourceIndices.append(index);
            prompt.roiLabels.append(shape.label);
        }
        prompt.relate = m_relateOptions;
        // Fewer than two selected rectangles: the official detector stage
        // proposes the objects instead (they are added as real rectangles).
        if (prompt.rois.size() < 2) {
            prompt.rois.clear();
            prompt.roiSourceIndices.clear();
            prompt.roiLabels.clear();
            prompt.relateDetectorPath = relateDetectorPath();
            if (prompt.relateDetectorPath.isEmpty()) {
                m_status->setText(
                        tr("Select at least two visible rectangles, or "
                           "download the RelateAnything detector (%1)")
                                .arg(relateDetectorFilename()));
                return;
            }
            const auto detector =
                    RelateDetectors::info(relateDetectorFilename());
            if (detector.vocabulary) {
                // YOLO-World / YOLOE with a class list: bake the official
                // 497 RelateAnything object names through the text encoder.
                const auto assets =
                        RelateDetectors::assets(relateDetectorFilename());
                prompt.relateDetectorClasses =
                        RelateDetectors::vocabularyClasses();
                prompt.relateDetectorTextModel =
                        assets.size() > 1 ? assets.at(1).path : QString();
            }
        }
        if (!prompt.relate.predicateList().isEmpty()) {
            std::unique_ptr<char, decltype(&aicore_relation_free_buffer)> dir(
                    aicore_relation_model_cache_dir(),
                    aicore_relation_free_buffer);
            const QString root = dir ? QString::fromUtf8(dir.get()) : QString();
            const QByteArray architecture = [&]() {
                for (int i = 0; i < aicore_relation_model_count(); ++i) {
                    const auto* e = aicore_relation_model_at(i);
                    if (e && QString::fromUtf8(e->filename) == filename)
                        return QByteArray(e->architecture);
                }
                return QByteArray();
            }();
            for (int i = 0; i < aicore_relation_model_count(); ++i) {
                const auto* e = aicore_relation_model_at(i);
                if (!e) continue;
                const QString path =
                        QDir(root).filePath(QString::fromUtf8(e->filename));
                if (e->role == AICORE_RELATION_MODEL_TEXT &&
                    QByteArray(e->architecture) == architecture)
                    prompt.relateStudentPath = path;
                if (e->role == AICORE_RELATION_MODEL_TOKENIZER)
                    prompt.relateTokenizerPath = path;
            }
            if (!QFileInfo::exists(prompt.relateStudentPath) ||
                !QFileInfo::exists(prompt.relateTokenizerPath)) {
                m_status->setText(
                        tr("Custom predicates need the relation text student "
                           "and tokenizer in the model cache; clear the "
                           "predicates or download them first"));
                return;
            }
        }
    }
    if (visualPrompt) {
        prompt.text.clear();
        prompt.textModelPath.clear();
    }
    if (textPrompt || model->task == QStringLiteral("gkd") ||
        (openVocabulary && model->supportsText && !visualPrompt))
        prompt.text = m_samText->text().trimmed();
    if (textPrompt) {
        // The original PCS wrapper consumes only the first mark, including
        // remove marks, and represents a point as a 1%-wide exemplar box.
        prompt.exemplarBoxes.clear();
        for (const auto& mark : m_canvas->promptMarks()) {
            if (mark.type == QLatin1String("rectangle") &&
                mark.points.size() >= 3) {
                prompt.exemplarBoxes.append(
                        QRectF(mark.points[0], mark.points[2]).normalized());
                break;
            }
            if (mark.type == QLatin1String("point") && !mark.points.isEmpty()) {
                const QPointF radius(.005 * m_image.width(),
                                     .005 * m_image.height());
                prompt.exemplarBoxes.append(QRectF(mark.points[0] - radius,
                                                   mark.points[0] + radius));
                break;
            }
        }
    }
    const bool wevisone = model->task == WeVisOneLabeling::prefix();
    const QString wevisoneTask =
            wevisone ? m_wevisoneTask->currentData().toString() : QString();
    if (wevisone && WeVisOneLabeling::needsText(wevisoneTask))
        prompt.text = m_samText->text().trimmed();
    const bool florence = model->task == QStringLiteral("florence2");
    const auto* florenceTask = florence
                                       ? aicore_vision_language_task_at(
                                                 m_florenceTask->currentIndex())
                                       : nullptr;
    if (florenceTask && florenceTask->input_kind == AICORE_VISION_LANGUAGE_TEXT)
        prompt.text = m_samText->text().trimmed();
    if (florenceTask &&
        florenceTask->input_kind == AICORE_VISION_LANGUAGE_REGION) {
        // Match the upstream last-box rule. A current drawn prompt wins;
        // otherwise the final selected visible rectangle is the region.
        if (!prompt.useBox && !m_batchRunning) {
            QVector<int> selected =
                    m_canvas->selectedIndices().values().toVector();
            std::sort(selected.begin(), selected.end());
            for (int index : selected) {
                if (index < 0 || index >= m_canvas->shapes().size()) continue;
                const auto& shape = m_canvas->shapes().at(index);
                if (!shape.visible ||
                    shape.type != QStringLiteral("rectangle") ||
                    shape.points.size() < 2)
                    continue;
                prompt.box = QPolygonF(shape.points).boundingRect();
                prompt.useBox =
                        prompt.box.width() >= 1 && prompt.box.height() >= 1;
                prompt.label = shape.label;
            }
        }
        if (!prompt.useBox) {
            m_status->setText(
                    tr("Draw or select a region box before running this task"));
            return;
        }
    }
    if (model->task == QStringLiteral("gkd")) {
        prompt.visualSupportImage = m_gkdSupportImage;
        prompt.visualSupportPoints = m_gkdSupportPoints;
    }
    if (model->task == QStringLiteral("detect") &&
        m_slicedDetection->isChecked()) {
        prompt.slicedDetection = true;
        prompt.sliceWidth = m_sliceWidth->value();
        prompt.sliceHeight = m_sliceHeight->value();
        prompt.sliceOverlap = m_sliceOverlap->value();
        prompt.sliceMergeThreshold = m_sliceMergeThreshold->value();
    }
    const bool openvision = model->task == QStringLiteral("openvision");
    if (model->task == QStringLiteral("upn"))
        prompt.fineGrainedProposals = m_upnMode->currentData() ==
                                      QStringLiteral("fine_grained_prompt");
    if (model->task == QStringLiteral("dfine-segment") ||
        model->task.startsWith(QStringLiteral("yolov8-sam2-")) ||
        annotationIsYoloMobileSam(model->task))
        prompt.groundingOutput = m_groundingOutput->currentData().toString();
    const bool groundingSam =
            (model->task == QStringLiteral("grounding-sam2") ||
             model->task == QStringLiteral("grounding-sam"));
    const bool grounding = openvision || groundingSam ||
                           model->task == QStringLiteral("groundingdino");
    if (grounding) {
        prompt.text = m_samText->text().trimmed();
        prompt.groundingTextThreshold = m_iou->value();
        prompt.groundingOutput = m_groundingOutput->currentData().toString();
        prompt.groundingCrop = groundingSam && m_groundingCrop->isChecked();
        if (openvision) prompt.groundingKeywords = m_groundingKeywords->text();
    }
    if (openvision && prompt.useBox)
        prompt.visualPrompts.append(prompt.box.normalized());
    if (visualPrompt || (openvision && !m_batchRunning)) {
        QVector<int> selected = m_canvas->selectedIndices().values().toVector();
        std::sort(selected.begin(), selected.end());
        for (int index : selected) {
            if (index < 0 || index >= m_canvas->shapes().size()) continue;
            const AnnotationShape& shape = m_canvas->shapes().at(index);
            if (!shape.visible || shape.points.size() < 2 ||
                (shape.type != QStringLiteral("rectangle") &&
                 shape.type != QStringLiteral("rotation")))
                continue;
            const QRectF bounds = QPolygonF(shape.points).boundingRect();
            if (bounds.width() < 1.0 || bounds.height() < 1.0) continue;
            prompt.visualPrompts.append(bounds);
        }
        if (visualPrompt && prompt.visualPrompts.isEmpty()) {
            m_status->setText(
                    tr("Select at least one visible rectangle for a YOLOE "
                       "visual prompt"));
            return;
        }
    }
    if (model->task == QStringLiteral("gkd") && !m_batchRunning &&
        !prompt.useBox) {
        // Selected rectangles are GKD's top-down proposals. Keep their order
        // deterministic because QSet iteration order is unspecified, and
        // carry an existing group ID when the user already grouped the ROI.
        QVector<int> selected = m_canvas->selectedIndices().values().toVector();
        std::sort(selected.begin(), selected.end());
        int nextGroup = 0;
        for (const AnnotationShape& shape : m_canvas->shapes()) {
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            if (group.isDouble())
                nextGroup = std::max(nextGroup, group.toInt() + 1);
        }
        for (int index : selected) {
            if (index < 0 || index >= m_canvas->shapes().size()) continue;
            const AnnotationShape& shape = m_canvas->shapes().at(index);
            if (!shape.visible || shape.points.size() < 2 ||
                (shape.type != QStringLiteral("rectangle") &&
                 shape.type != QStringLiteral("rotation")))
                continue;
            const QRectF bounds = QPolygonF(shape.points).boundingRect();
            if (bounds.width() < 1.0 || bounds.height() < 1.0) continue;
            prompt.rois.append(bounds);
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            prompt.roiGroupIds.append(group.isDouble() ? group.toInt()
                                                       : nextGroup++);
            prompt.roiSourceIndices.append(index);
        }
    }
    if (wevisone && WeVisOneLabeling::usesReferenceBoxes(wevisoneTask)) {
        // Reference rectangles for Visual Prompting (Box Matting upstream).
        if (!m_batchRunning) {
            QVector<int> selected =
                    m_canvas->selectedIndices().values().toVector();
            std::sort(selected.begin(), selected.end());
            for (int index : selected) {
                if (index < 0 || index >= m_canvas->shapes().size()) continue;
                const AnnotationShape& shape = m_canvas->shapes().at(index);
                if (!shape.visible || shape.points.size() < 2 ||
                    shape.type != QStringLiteral("rectangle"))
                    continue;
                const QRectF bounds = QPolygonF(shape.points).boundingRect();
                if (bounds.width() < 1.0 || bounds.height() < 1.0) continue;
                prompt.visualPrompts.append(bounds);
            }
        }
        if (prompt.visualPrompts.isEmpty()) {
            m_status->setText(
                    tr("Select at least one visible rectangle for a visual "
                       "prompt"));
            return;
        }
    }
    if (openVocabulary && model->supportsText && !visualPrompt &&
        !m_samText->text().trimmed().isEmpty()) {
        const QString filename = m_textModel->currentData().toString();
        if (filename.isEmpty()) return;
        prompt.textModelPath = QDir(directory).filePath(filename);
    }
    if ((model->task == QStringLiteral("world") ||
         model->task == QStringLiteral("detect")) &&
        !m_objectTagger->currentData().toString().isEmpty()) {
        std::unique_ptr<char, decltype(&aicore_tagging_free_buffer)> directory(
                aicore_tagging_model_cache_dir(), aicore_tagging_free_buffer);
        if (!directory) {
            m_status->setText(tr("Object tagging model is unavailable"));
            return;
        }
        prompt.objectTaggingModelPath =
                QDir(QString::fromUtf8(directory.get()))
                        .filePath(m_objectTagger->currentData().toString());
    }
    const QString task =
            textPrompt && !prompt.automaticMasks ? QStringLiteral("sam3-pcs")
            : model->task == QStringLiteral("facedetect") &&
                            !m_faceLandmark->currentData().toString().isEmpty()
                    ? QStringLiteral("facedetect-dense")
            : florenceTask ? QStringLiteral("florence2-") +
                                     QString::fromUtf8(florenceTask->id)
            : !wevisoneTask.isEmpty()
                    ? WeVisOneLabeling::modelTask(wevisoneTask)
                    : model->task;
    QString metricModelPath;
    if (!model->classifierFilename.isEmpty())
        metricModelPath = QDir(directory).filePath(model->classifierFilename);
    if (!model->segmenterFilename.isEmpty()) {
        std::unique_ptr<char, decltype(&aicore_sam3_free_buffer)> directory(
                aicore_sam3_model_cache_dir(), aicore_sam3_free_buffer);
        if (!directory) {
            m_status->setText(tr("SAM2.1 model cache is unavailable"));
            return;
        }
        metricModelPath = QDir(QString::fromUtf8(directory.get()))
                                  .filePath(model->segmenterFilename);
    }
    if (task == QStringLiteral("depth-nested")) {
        metricModelPath = QDir(directory).filePath(
                QStringLiteral("depth-anything-nested-metric.gguf"));
    }
    if (task == QStringLiteral("facedetect-dense")) {
        metricModelPath = QDir(directory).filePath(
                m_faceLandmark->currentData().toString());
    }
    if (task == QStringLiteral("ocr")) {
        const QString detFilename = ocrDetPartner(filename);
        if (detFilename.isEmpty()) {
            m_status->setText(tr("OCR det model unavailable"));
            return;
        }
        metricModelPath = QDir(directory).filePath(detFilename);
        if (m_ocrAngleClassifier->isChecked())
            prompt.ocrClassifierModelPath =
                    QDir(directory).filePath(ocrClassifierPartner(filename));
        const QString layoutFilename = m_ocrLayout->currentData().toString();
        if (!layoutFilename.isEmpty())
            prompt.ocrLayoutModelPath =
                    QDir(directory).filePath(layoutFilename);
    }
    prompt.iouThreshold = m_iou->value();
    const QString device = m_backend->currentData().toString();
    m_inferenceRunning = true;
    updateActionState();
    m_worker->resetCancellation();
    m_automaticMasks->setText(prompt.automaticMasks ? tr("Cancel AMG")
                                                    : tr("AMG"));
    m_automaticMasks->setEnabled(prompt.automaticMasks);
    m_status->setText(tr("Running %1...").arg(task));
    emit inferenceRequested(modelPath, metricModelPath, device, task,
                            m_imagePath, m_image, m_generation,
                            m_confidence->value(), m_promptRevision, prompt);
}

void AnnotationWindow::onInference(const AnnotationInference& result) {
    m_inferenceRunning = false;
    updateActionState();
    m_automaticMasks->setText(tr("AMG"));
    m_automaticMasks->setEnabled(true);
    if (m_batchCancelRequested) {
        finishBatch(tr("Auto Run cancelled (%1 images completed)")
                            .arg(m_batchIndex));
        return;
    }
    if (m_pendingPromptGeneration != 0 &&
        m_pendingPromptGeneration == m_generation) {
        runPromptPreview();
        return;
    }
    const QString filename = m_quant->currentData().toString();
    const auto selected = std::find_if(
            m_models.cbegin(), m_models.cend(), [&](const Model& model) {
                return model.family == m_model->currentText() &&
                       model.filename == filename;
            });
    const QString expectedPath =
            selected == m_models.cend()      ? QString()
            : !selected->localPath.isEmpty() ? selected->localPath
            : selected->task == QStringLiteral("remote-server") ||
                            selected->task ==
                                    QStringLiteral("grounding_dino_api")
                    ? filename
                    : QDir(modelCacheDirectory(selected->task))
                              .filePath(filename);
    if (result.generation != m_generation || result.imagePath != m_imagePath ||
        QFileInfo(result.modelPath).absoluteFilePath() !=
                QFileInfo(expectedPath).absoluteFilePath()) {
        const QString message = tr("Inference inputs changed; run again");
        if (m_batchRunning)
            finishBatch(message);
        else
            m_status->setText(message);
        return;
    }
    if ((result.task.startsWith(QStringLiteral("sam3-")) ||
         result.task == QStringLiteral("gkd") ||
         result.task == QStringLiteral("groundingdino") ||
         result.task == QStringLiteral("upn") ||
         (result.task == QStringLiteral("grounding-sam2") ||
          result.task == QStringLiteral("grounding-sam")) ||
         result.task == QStringLiteral("openvision") ||
         result.task == QStringLiteral("world") ||
         result.task == QStringLiteral("ocr") ||
         result.task == QStringLiteral("yoloe") ||
         result.task.startsWith(WeVisOneLabeling::prefix()) ||
         result.task.startsWith(QStringLiteral("florence2-"))) &&
        result.promptRevision != m_promptRevision) {
        const QString message = tr("Inference prompt changed; run again");
        if (m_batchRunning)
            finishBatch(message);
        else
            m_status->setText(message);
        return;
    }
    if (!result.sourceIndices.isEmpty() &&
        result.sourceIndices.size() != result.sourceRois.size()) {
        m_status->setText(tr("Box proposal changed; run again"));
        return;
    }
    if (!result.sourceIndices.isEmpty()) {
        for (int roi = 0; roi < result.sourceIndices.size(); ++roi) {
            const int index = result.sourceIndices.at(roi);
            if (index < 0 || index >= m_canvas->shapes().size()) {
                m_status->setText(tr("Box proposal changed; run again"));
                return;
            }
            const QRectF current =
                    QPolygonF(m_canvas->shapes().at(index).points)
                            .boundingRect();
            const QRectF source = result.sourceRois.at(roi);
            if (qAbs(current.x() - source.x()) > 0.01 ||
                qAbs(current.y() - source.y()) > 0.01 ||
                qAbs(current.width() - source.width()) > 0.01 ||
                qAbs(current.height() - source.height()) > 0.01) {
                m_status->setText(tr("Box proposal changed; run again"));
                return;
            }
        }
    }
    if (!result.error.isEmpty()) {
        if (m_batchRunning)
            finishBatch(result.error);
        else
            m_status->setText(result.error);
        return;
    }
    setProperty("samEncodeMilliseconds", result.samEncodeMs);
    // Skip-detection OCR: update the selected text shapes in place instead
    // of appending new ones (upstream replace=true semantics on the same
    // roi source indices).
    if (result.task == QStringLiteral("ocr") &&
        !result.sourceIndices.isEmpty() &&
        result.sourceIndices.size() == result.shapes.size()) {
        QVector<AnnotationShape> shapes = m_canvas->shapes();
        bool changed = false;
        for (int i = 0; i < result.sourceIndices.size(); ++i) {
            const int index = result.sourceIndices.at(i);
            if (index < 0 || index >= shapes.size() || shapes[index].locked)
                continue;
            const AnnotationShape& updated = result.shapes.at(i);
            const auto text =
                    updated.extra.value(QStringLiteral("description"));
            changed |= shapes[index].extra.value(
                               QStringLiteral("description")) != text;
            // Source predict_shapes(existing_shapes=...): recognition changes
            // the description only. Keep geometry, score and all metadata.
            shapes[index].extra.insert(QStringLiteral("description"), text);
        }
        if (changed) {
            const QVector<int> selected =
                    m_canvas->selectedIndices().values().toVector();
            snapshot();
            m_canvas->setShapes(shapes);
            m_canvas->setSelectedShapes(selected);
            m_document.insert(QStringLiteral("checked"), false);
            syncAnnotationChecked();
            updateObjects();
            setDirty(true);
        }
        m_status->setText(result.summary);
        return;
    }
    if (!result.imagePreview.isNull()) {
        const QFileInfo input(result.imagePath);
        const QString directory =
                QDir(input.absolutePath())
                        .absoluteFilePath(
                                result.task == QStringLiteral("rmbg")
                                        ? QStringLiteral(
                                                  "../x-anylabeling-matting")
                                        : QStringLiteral(
                                                  "../x-anylabeling-depth"));
        if (!QDir().mkpath(directory)) {
            const QString message = tr("Unable to create image output folder");
            if (m_batchRunning)
                finishBatch(message);
            else
                m_status->setText(message);
            return;
        }
        const QString output = QDir(directory).filePath(
                input.completeBaseName() + QStringLiteral(".png"));
        QSaveFile file(output);
        if (!file.open(QIODevice::WriteOnly) ||
            !result.imagePreview.save(&file, "PNG") || !file.commit()) {
            const QString message =
                    tr("Unable to save output image: %1").arg(output);
            if (m_batchRunning)
                finishBatch(message);
            else
                m_status->setText(message);
            return;
        }
    }
    updateThumbnailDisplay();
    // Upstream new_shapes_from_auto_labeling: a result that changes the
    // annotations, flags or tags sends the image back to "unchecked". This
    // must precede the first setDirty(true), because auto-save writes the
    // checkbox state at that moment.
    {
        bool changes = !result.hasTags && !result.hasFlags && m_batchRunning &&
                       result.imagePreview.isNull();
        changes |= !m_batchRunning && !result.shapes.isEmpty();
        changes |= (result.replaceShapes ||
                    result.task == QStringLiteral("ocr")) &&
                   !m_canvas->shapes().isEmpty();
        if (result.hasFlags) {
            const QJsonObject current =
                    m_document.value(QStringLiteral("flags")).toObject();
            if (result.task == QStringLiteral("dfine-classify"))
                changes |= current != result.flags;
            for (auto it = result.flags.constBegin();
                 it != result.flags.constEnd(); ++it)
                changes |= current.value(it.key()) != it.value();
        }
        if (result.hasTags) {
            const QJsonArray tags = annotationNormalizedImageTags(result.tags);
            changes |= m_document.value(QStringLiteral("tags")) !=
                       QJsonValue(tags);
        }
        if (result.hasDescription)
            changes |= m_document.value(QStringLiteral("description"))
                               .toString() != result.description;
        if (changes) {
            m_document.insert(QStringLiteral("checked"), false);
            syncAnnotationChecked();
        }
    }
    if (m_canvas->brushEditing()) m_canvas->setBrushEditing(false);
    // Upstream new_shapes_from_auto_labeling resets every result rotation
    // box before it reaches the canvas (replace and append alike).
    QVector<AnnotationShape> resultShapes = result.shapes;
    if (result.task == QStringLiteral("sam3-pvs") &&
        !m_quant->currentData().toString().startsWith(QLatin1String("sam3-")))
        for (auto& shape : resultShapes)
            if (shape.label == QLatin1String("AUTOLABEL_OBJECT"))
                shape.extra.remove(QStringLiteral("score"));
    if (m_resetOutOfBoundsRotation) {
        const QImage& image = m_canvas->image();
        for (AnnotationShape& shape : resultShapes)
            AnnotationCanvas::resetRotationWithinBounds(shape, image.width(),
                                                        image.height());
    }
    // Where the worker's shapes start on the canvas (the detector stage adds
    // rectangles, and its edges count positions inside result.shapes).
    int relateShapeOffset = m_canvas->shapes().size();
    if (m_batchRunning &&
        (result.hasTags || result.hasFlags || !result.imagePreview.isNull())) {
        // Image-level results preserve object annotations.
    } else if (m_batchRunning || result.replaceShapes ||
               result.task == QStringLiteral("ocr")) {
        // Auto Run replaces each sidecar's generated annotations. This keeps
        // reruns deterministic and matches the source batch workflow.
        snapshot();
        QVector<AnnotationShape> shapes;
        for (const auto& shape : m_canvas->shapes())
            if (shape.locked) shapes.append(shape);
        shapes += resultShapes;
        relateShapeOffset = shapes.size() - resultShapes.size();
        m_canvas->setShapes(shapes);
        updateObjects();
        setDirty(true);
    } else if (!result.shapes.isEmpty() ||
               std::any_of(m_canvas->shapes().cbegin(),
                           m_canvas->shapes().cend(),
                           [](const AnnotationShape& shape) {
                               return shape.label ==
                                      QLatin1String("AUTOLABEL_OBJECT");
                           })) {
        snapshot();
        QVector<AnnotationShape> shapes = m_canvas->shapes();
        relateShapeOffset = shapes.size();
        int nextGroup = 0;
        for (const AnnotationShape& shape : shapes) {
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            if (group.isDouble())
                nextGroup = std::max(nextGroup, group.toInt() + 1);
        }
        QVector<int> roiGroups;
        for (int index : result.sourceIndices) {
            const QJsonValue current =
                    shapes[index].extra.value(QStringLiteral("group_id"));
            const int groupId =
                    current.isDouble() ? current.toInt() : nextGroup++;
            shapes[index].extra.insert(QStringLiteral("group_id"), groupId);
            roiGroups.append(groupId);
        }
        shapes.erase(
                std::remove_if(shapes.begin(), shapes.end(),
                               [](const AnnotationShape& shape) {
                                   return shape.label ==
                                          QLatin1String("AUTOLABEL_OBJECT");
                               }),
                shapes.end());
        relateShapeOffset = shapes.size();
        QHash<int, int> groups;
        for (AnnotationShape shape : resultShapes) {
            const QJsonValue source =
                    shape.extra.take(QStringLiteral("source_roi"));
            if (source.isDouble() && source.toInt(-1) >= 0 &&
                source.toInt() < roiGroups.size()) {
                shape.extra.insert(QStringLiteral("group_id"),
                                   roiGroups.at(source.toInt()));
                shapes.append(shape);
                continue;
            }
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            if (group.isDouble()) {
                const int oldId = group.toInt();
                if (!groups.contains(oldId)) groups.insert(oldId, nextGroup++);
                shape.extra.insert(QStringLiteral("group_id"),
                                   groups.value(oldId));
            }
            shapes.append(shape);
        }
        m_canvas->setShapes(shapes);
        updateObjects();
        setDirty(true);
    }
    if (result.hasFlags) {
        QJsonObject flags =
                result.task == QStringLiteral("dfine-classify")
                        ? QJsonObject{}
                        : m_document.value(QStringLiteral("flags")).toObject();
        for (auto it = result.flags.constBegin(); it != result.flags.constEnd();
             ++it)
            flags.insert(it.key(), it.value());
        m_document.insert(QStringLiteral("flags"), flags);
        updateFlags();
        setDirty(true);
    }
    // RAM: image-level tags replace the sidecar "tags" array, matching
    // upstream new_shapes_from_auto_labeling (tags are never object shapes).
    if (result.hasTags) {
        const QJsonArray tags = annotationNormalizedImageTags(result.tags);
        if (m_document.value(QStringLiteral("tags")) != QJsonValue(tags)) {
            m_document.insert(QStringLiteral("tags"), tags);
            updateTags();
            setDirty(true);
        }
    }
    if (result.hasDescription &&
        m_document.value(QStringLiteral("description")).toString() !=
                result.description) {
        m_document.insert(QStringLiteral("description"), result.description);
        updateDescriptionEditor();
        setDirty(true);
    }

    // RelateAnything: feed the triplet table; the edges are also on canvas.
    if (m_relationFilter && result.task == QStringLiteral("relate")) {
        QJsonArray relations;
        for (const QJsonValue& value : result.relations) {
            QJsonObject edge = value.toObject();
            if (result.relateAddedObjects) {
                edge.insert(
                        QStringLiteral("subject_index"),
                        edge.value(QStringLiteral("subject_index")).toInt() +
                                relateShapeOffset);
                edge.insert(QStringLiteral("object_index"),
                            edge.value(QStringLiteral("object_index")).toInt() +
                                    relateShapeOffset);
            }
            relations.append(edge);
        }
        m_relationFilter->loadRelations(relations);
        m_relationFilterDock->setVisible(!relations.isEmpty());
        m_relationFilterDock->parentWidget()->setVisible(!relations.isEmpty());
        // setShapes above cleared the overlay; draw the table's visible rows.
        m_canvas->setRelations(m_relationFilter->visibleRelations());
    }

    m_status->setText(
            result.summary.isEmpty()
                    ? tr("%1 annotations on %2")
                              .arg(result.shapes.size())
                              .arg(result.device)
                    : tr("%1 on %2").arg(result.summary, result.device));
    if (m_batchRunning) {
        if (!saveDocument()) {
            finishBatch(tr("Auto Run stopped: unable to save annotations"));
            return;
        }
        ++m_batchIndex;
        m_batchProgress->setValue(m_batchIndex);
        if (!m_batchRunning) return;
        m_batchProgress->setLabelText(tr("Progress: %1/%2")
                                              .arg(m_batchIndex)
                                              .arg(m_batchFiles.size()));
        QTimer::singleShot(0, this, &AnnotationWindow::startBatchNext);
    }
}

void AnnotationWindow::closeEvent(QCloseEvent* event) {
    // Upstream closeEvent runs an ordered, vetoable approval chain: the image
    // save first, then the point cloud leave decision, then the training and
    // video tool vetoes. Only after every gate passes is the point cloud
    // window closed for good (closeAfterApproval); any veto keeps it alive.
    if (!confirmSave()) {
        event->ignore();
        return;
    }
    if (m_pointCloudWindow && !m_pointCloudWindow->confirmSaved()) {
        event->ignore();
        return;
    }
    if (auto* trainDialog = findChild<UltralyticsTrainDialog*>()) {
        if (!trainDialog->prepareForApplicationClose()) {
            event->ignore();
            return;
        }
        trainDialog->close();
    }
    if (auto* video = findChild<VideoAnnotationDialog*>()) {
        video->close();
        if (video->isVisible()) {
            event->ignore();
            return;
        }
    }
    if (m_pointCloudWindow) m_pointCloudWindow->closeAfterApproval();
    event->accept();
}

void AnnotationWindow::hideEvent(QHideEvent* event) {
    // Shared preparation may continue, but a hidden consumer must not refill.
    ++m_generation;
    m_pendingPromptGeneration = 0;
    m_runAfterDownload = false;
    m_automaticMasksRequested = false;
    if (m_remoteClient) m_remoteClient->cancelModelFetch();
    if (m_remoteModelRequest == RemoteModelRequest::Inference) {
        m_remoteInferenceRunning = false;
        updateActionState();
        m_status->setText(tr("Remote request discarded after input changed"));
    }
    m_remoteModelRequest = RemoteModelRequest::None;
    if (m_worker) m_worker->cancel();
    m_testDataPreparation = false;
    m_testDataAction->setEnabled(true);
    m_testDataButton->setEnabled(true);
    QMainWindow::hideEvent(event);
}
