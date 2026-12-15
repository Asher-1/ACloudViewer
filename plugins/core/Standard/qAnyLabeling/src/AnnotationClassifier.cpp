// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <Shortcuts/ecvKeySequences.h>
#include <ecvModelDownloader.h>

#include <QApplication>
#include <QBrush>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QFontMetrics>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QIcon>
#include <QInputDialog>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QLineF>
#include <QLinearGradient>
#include <QListView>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPainterPathStroker>
#include <QPolygonF>
#include <QProgressBar>
#include <QProgressDialog>
#include <QPushButton>
#include <QRadioButton>
#include <QSaveFile>
#include <QScrollArea>
#include <QSet>
#include <QSettings>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QSpinBox>
#include <QSplitter>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTimer>
#include <QToolButton>
#include <QTransform>
#include <QUrl>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>

#include "AnnotationChatConfig.h"
#include "AnnotationClassifierPrompt.h"
#include "AnnotationConfig.h"
#include "AnnotationDocument.h"
#include "AnnotationWindow.h"
#include "AnnotationWorker.h"
#include "ChatPromptDialog.h"
#include "QtCompat.h"

namespace {

// Upstream classifier/widgets.py ObjectPreviewMixin.object_path in image
// coordinates: rectangles are two corners, circles center + edge point.
QPainterPath classifierObjectPath(const AnnotationShape& shape) {
    QPainterPath path;
    if (shape.points.isEmpty()) return path;
    if (shape.points.size() == 1 || shape.type == QStringLiteral("point")) {
        path.addEllipse(shape.points.first(), 3, 3);
    } else if ((shape.type == QStringLiteral("rectangle") ||
                shape.type == QStringLiteral("rotation")) &&
               shape.points.size() == 2) {
        path.addRect(
                QRectF(shape.points.at(0), shape.points.at(1)).normalized());
    } else if (shape.type == QStringLiteral("circle")) {
        const double radius =
                QLineF(shape.points.at(0), shape.points.at(1)).length();
        path.addEllipse(shape.points.at(0), radius, radius);
    } else {
        path.addPolygon(QPolygonF(shape.points));
        if (shape.type == QStringLiteral("polygon") ||
            shape.type == QStringLiteral("rotation") ||
            shape.type == QStringLiteral("quadrilateral") ||
            shape.type == QStringLiteral("cuboid"))
            path.closeSubpath();
    }
    return path;
}

bool classifierIsPoint(const AnnotationShape& shape) {
    return shape.points.size() == 1 || shape.type == QStringLiteral("point");
}

// Upstream ClassificationImagePreview (ObjectPreviewMixin): the scaled image
// with object outlines. A click selects an object, a blank click returns to
// "All objects". In MultiTask mode the preview zooms with the wheel, pans by
// dragging, focuses the selected object and can mask its background.
class ClassifierPreview final : public QLabel {
public:
    explicit ClassifierPreview(QWidget* parent, bool dark)
        : QLabel(parent), m_dark(dark) {
        setAlignment(Qt::AlignCenter);
        setMinimumSize(1, 1);
        setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    }

    void setImage(const QImage& image) {
        m_image = image;
        m_zoom = 1.0;
        m_pan = QPointF();
        update();
    }

    void setObjects(const QVector<AnnotationShape>& shapes, int selected) {
        m_shapes = shapes;
        m_selected = selected;
        setCursor(shapes.isEmpty() ? Qt::ArrowCursor : Qt::PointingHandCursor);
        update();
    }

    // Upstream set_multitask_mode: zoom and pan only exist in MultiTask mode.
    void setMultitaskEnabled(bool enabled) {
        m_multitask = enabled;
        setFitWidth(m_fitWidth);
    }
    // Upstream set_fit_mode: "window" keeps the whole image visible, "width"
    // fills the viewport width; both reset the zoom and the pan.
    void setFitWidth(bool width) {
        m_fitWidth = width;
        m_zoom = 1.0;
        m_pan = QPointF();
        update();
    }
    void setShowLabels(bool visible) {
        m_showLabels = visible;
        update();
    }
    void setMaskBackground(bool enabled) {
        m_maskBackground = enabled;
        update();
    }

    // Upstream focus_selected_object: zoom so the selected object fills 75%
    // of the viewport (never below the fit zoom) and center it.
    void focusSelectedObject() {
        if (!m_multitask || m_selected < 0 || m_selected >= m_shapes.size())
            return;
        const AnnotationShape& shape = m_shapes.at(m_selected);
        if (shape.points.isEmpty() || m_image.isNull()) return;
        const QTransform transform = objectTransform();
        const QRectF bounds =
                transform.map(classifierObjectPath(shape)).boundingRect();
        const QPointF center = classifierIsPoint(shape)
                                       ? transform.map(shape.points.first())
                                       : bounds.center();
        const QRectF viewport = viewportRect();
        const double scale = std::min(
                viewport.width() * 0.75 / std::max(bounds.width(), 20.0),
                viewport.height() * 0.75 / std::max(bounds.height(), 20.0));
        m_zoom = std::max(1.0, std::min(20.0, m_zoom * scale));
        m_pan = viewport.center() - center;
        update();
    }

    std::function<void(int)> objectClicked;

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        const QRectF frame = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
        QLinearGradient background(frame.topLeft(), frame.bottomRight());
        QColor top(chatStyle("cls_theme_background_secondary", m_dark));
        top.setAlpha(220);
        QColor bottom(chatStyle("cls_theme_surface", m_dark));
        bottom.setAlpha(180);
        background.setColorAt(0, top);
        background.setColorAt(1, bottom);
        painter.setBrush(background);
        painter.setPen(QPen(QColor(chatStyle("cls_theme_border", m_dark)), 1));
        painter.drawRoundedRect(frame, 24, 24);
        if (m_image.isNull()) return;
        const QRectF target = imageRect();
        QPainterPath clip;
        clip.addRoundedRect(m_multitask ? viewportRect() : target, 18, 18);
        painter.setClipPath(clip);
        const QTransform transform = objectTransform();
        const QPainterPath mask = maskPath(transform);
        if (mask.isEmpty()) {
            painter.drawImage(target, m_image);
        } else {
            // Upstream toggle_background_mask: black outside the object.
            painter.fillRect(target, Qt::black);
            painter.save();
            painter.setClipPath(mask, Qt::IntersectClip);
            painter.drawImage(target, m_image);
            painter.restore();
        }
        if (m_shapes.isEmpty() || target.isEmpty()) return;
        for (int index = 0; index < m_shapes.size(); ++index) {
            const AnnotationShape& shape = m_shapes.at(index);
            if (!shape.visible || (m_selected >= 0 && index != m_selected))
                continue;
            const QPainterPath path =
                    transform.map(classifierObjectPath(shape));
            const QColor color = annotationShapeColor(shape.label, shape.extra);
            QPen pen(color, 2);
            if (shape.extra.value(QStringLiteral("difficult")).toBool())
                pen.setStyle(Qt::DashLine);
            painter.setPen(pen);
            QColor fill = color;
            fill.setAlpha(80);
            painter.setBrush(classifierIsPoint(shape) ? QBrush()
                                                      : QBrush(fill));
            painter.drawPath(path);
            if (index != m_selected || path.isEmpty()) continue;
            // Selected vertices, like the source paint_objects.
            painter.setPen(QPen(Qt::black, 1));
            painter.setBrush(color);
            for (const QPointF& point : shape.points)
                painter.drawEllipse(transform.map(point), 3, 3);
        }
        if (!m_multitask || !m_showLabels || m_selected >= 0) return;
        painter.setClipping(false);
        // Upstream paint_object_labels: the category tag of every object
        // while "All objects" is selected.
        const QFontMetrics metrics = fontMetrics();
        for (const AnnotationShape& shape : m_shapes) {
            if (!shape.visible || shape.label.isEmpty() ||
                shape.points.isEmpty())
                continue;
            const QRectF bounds =
                    transform.map(classifierObjectPath(shape)).boundingRect();
            if (!bounds.intersects(rect()) &&
                !rect().contains(bounds.center().toPoint()))
                continue;
            const int tagWidth = metrics.boundingRect(shape.label).width() + 8;
            const int tagHeight = metrics.height() + 4;
            const QRectF tag(
                    qBound(0.0, bounds.left(), double(width() - tagWidth)),
                    qBound(0.0, bounds.top() - tagHeight,
                           double(height() - tagHeight)),
                    tagWidth, tagHeight);
            painter.setPen(Qt::NoPen);
            painter.setBrush(annotationShapeColor(shape.label, shape.extra));
            painter.drawRoundedRect(tag, 4, 4);
            painter.setPen(Qt::black);
            painter.drawText(tag, Qt::AlignCenter, shape.label);
        }
    }

    // Upstream wheelEvent: zoom around the cursor, clamped to 0.1..20.
    void wheelEvent(QWheelEvent* event) override {
        if (!m_multitask || m_image.isNull()) {
            QLabel::wheelEvent(event);
            return;
        }
        const double delta = qtCompatWheelEventDelta(event);
        if (delta == 0) return;
        const QRectF old = imageRect();
        const double ratio =
                std::max(0.1,
                         std::min(20.0,
                                  m_zoom * std::pow(1.15, delta / 120.0))) /
                m_zoom;
        m_zoom *= ratio;
        m_pan += (qtCompatWheelEventPos(event) - old.center()) * (1 - ratio);
        update();
        event->accept();
    }

    // Upstream mouse handlers: a press starts a pan; a release without a drag
    // selects the object under the cursor; a double-click also focuses it.
    void mousePressEvent(QMouseEvent* event) override {
        if (!m_multitask) {
            QLabel::mousePressEvent(event);
            return;
        }
        m_panStart = m_panOrigin = qtCompatMouseEventPos(event);
        m_panButton = event->button();
        event->accept();
    }

    void mouseMoveEvent(QMouseEvent* event) override {
        if (!m_panStart.has_value()) {
            QLabel::mouseMoveEvent(event);
            return;
        }
        const QPointF position = qtCompatMouseEventPos(event);
        if (!m_panDragging) {
            if ((position - m_panOrigin).manhattanLength() <
                QApplication::startDragDistance()) {
                event->accept();
                return;
            }
            m_panDragging = true;
            setCursor(Qt::ClosedHandCursor);
        }
        m_pan += position - *m_panStart;
        m_panStart = position;
        update();
        event->accept();
    }

    void mouseReleaseEvent(QMouseEvent* event) override {
        if (!m_panStart.has_value() || event->button() != m_panButton) {
            QLabel::mouseReleaseEvent(event);
            return;
        }
        if (m_panButton == Qt::LeftButton && !m_panDragging)
            selectAt(qtCompatMouseEventPos(event));
        m_panStart.reset();
        m_panDragging = false;
        unsetCursor();
        event->accept();
    }

    void mouseDoubleClickEvent(QMouseEvent* event) override {
        if (!m_multitask || event->button() != Qt::LeftButton) {
            QLabel::mouseDoubleClickEvent(event);
            return;
        }
        m_panStart.reset();
        m_panDragging = false;
        selectAt(qtCompatMouseEventPos(event));
        focusSelectedObject();
        event->accept();
    }

private:
    const bool m_dark;
    // The 10.5 px viewport margin of the upstream image area.
    QRectF viewportRect() const {
        return QRectF(rect()).adjusted(10.5, 10.5, -10.5, -10.5);
    }
    // Upstream image_rect: MultiTask fills the viewport width ("width" mode)
    // or fits the whole image ("window" mode), scaled by the zoom factor and
    // translated by the pan; the category mode keeps the aspect ratio.
    QRectF imageRect() const {
        const QRectF area = viewportRect();
        if (m_image.isNull()) return area;
        QSizeF drawn(m_image.width(), m_image.height());
        if (m_multitask) {
            double scale = area.width() / drawn.width();
            if (!m_fitWidth)
                scale = std::min(scale, area.height() / drawn.height());
            drawn *= scale * m_zoom;
        } else {
            drawn.scale(area.size(), Qt::KeepAspectRatio);
        }
        QRectF result(area.topLeft(), drawn);
        result.moveCenter(area.center());
        if (m_multitask) result.translate(m_pan);
        return result;
    }
    QTransform objectTransform() const {
        const QRectF rect = imageRect();
        QTransform transform;
        if (!rect.isEmpty()) {
            transform.translate(rect.left(), rect.top());
            transform.scale(rect.width() / m_image.width(),
                            rect.height() / m_image.height());
        }
        return transform;
    }
    // Non-empty only while the background mask applies to the selected object.
    QPainterPath maskPath(const QTransform& transform) const {
        QPainterPath path;
        if (!m_multitask || !m_maskBackground || m_selected < 0 ||
            m_selected >= m_shapes.size() || !m_shapes.at(m_selected).visible)
            return path;
        const AnnotationShape& shape = m_shapes.at(m_selected);
        path = transform.map(classifierObjectPath(shape));
        if (shape.type == QStringLiteral("line") ||
            shape.type == QStringLiteral("linestrip")) {
            QPainterPathStroker stroker;
            stroker.setWidth(10);
            path = stroker.createStroke(path);
        }
        return path;
    }
    void selectAt(const QPointF& position) {
        const QTransform transform = objectTransform();
        QPainterPathStroker stroker;
        stroker.setWidth(10);
        for (int index = m_shapes.size(); index-- > 0;) {
            const AnnotationShape& shape = m_shapes.at(index);
            if (!shape.visible || (m_selected >= 0 && index != m_selected))
                continue;
            const QPainterPath path =
                    transform.map(classifierObjectPath(shape));
            if (path.contains(position) ||
                stroker.createStroke(path).contains(position)) {
                if (objectClicked) objectClicked(index);
                return;
            }
        }
        if (objectClicked) objectClicked(-1);
    }

    QImage m_image;
    QVector<AnnotationShape> m_shapes;
    int m_selected = -1;
    bool m_multitask = false;
    bool m_showLabels = true;
    bool m_maskBackground = false;
    bool m_fitWidth = false;
    double m_zoom = 1.0;
    QPointF m_pan;
    std::optional<QPointF> m_panStart;
    QPointF m_panOrigin;
    Qt::MouseButton m_panButton = Qt::NoButton;
    bool m_panDragging = false;
};

// Upstream ai_multitask_current: the object bounds grown by 10% of the longest
// side (at least 20), aligned, clipped to the image.
QRect classifierCropRect(const AnnotationShape& shape, const QSize& size) {
    const QRectF bounds = classifierObjectPath(shape).boundingRect();
    const double margin =
            std::max({bounds.width(), bounds.height(), 20.0}) * 0.1;
    return bounds.adjusted(-margin, -margin, margin, margin).toAlignedRect() &
           QRect(QPoint(0, 0), size);
}

// Upstream MultiTaskBatch.schema: group_id attributes are excluded, lineedit
// attributes are "text", every other attribute lists its options.
QJsonObject classifierSchema(const QJsonObject& properties,
                             const QJsonObject& types) {
    QJsonObject schema;
    for (auto it = properties.constBegin(); it != properties.constEnd(); ++it) {
        const QString kind =
                types.value(it.key()).toString(QStringLiteral("combobox"));
        if (kind == QStringLiteral("group_id")) continue;
        schema.insert(it.key(), kind == QStringLiteral("lineedit")
                                        ? QJsonValue(QStringLiteral("text"))
                                        : it.value());
    }
    return schema;
}

// Upstream default object prompts (start_multitask_batch).
QString classifierObjectPrompt(const QString& template_,
                               const QString& label,
                               const QString& schema) {
    QString prompt = template_;
    if (!prompt.contains(QStringLiteral("@image")))
        prompt.prepend(QStringLiteral("@image\n"));
    if (!prompt.contains(QStringLiteral("@object")))
        prompt += QStringLiteral("\nObject category: @object");
    if (!prompt.contains(QStringLiteral("@attributes")))
        prompt += QStringLiteral("\nAttributes: @attributes");
    prompt.replace(QStringLiteral("@object"), label);
    prompt.replace(QStringLiteral("@attributes"), schema);
    return prompt;
}

const char* const kMultitaskPrompt =
        "Describe the selected object in this crop. "
        "Return only a JSON object with the specified attribute names. "
        "For choice attributes use exactly one listed option; for text "
        "attributes use a string. "
        "Use null when uncertain. Do not infer information that is not "
        "visible.\n"
        "Object category: @object\n"
        "Attributes: @attributes";
// Upstream settings keys of OverwriteConfirmationDialog's "Don't show again".
const char* const kOverwriteClassification =
        "classifier/classification_ai_hide_batch_overwrite_warning";
const char* const kOverwriteMultitaskBatch =
        "classifier/multitask_ai_hide_batch_overwrite_warning";
const char* const kOverwriteMultitaskSingle =
        "classifier/multitask_ai_hide_overwrite_warning";

}  // namespace

void AnnotationWindow::openImageClassifier() {
    QDialog dialog(this);
    dialog.setObjectName(QStringLiteral("AnnotationImageClassifier"));
    dialog.setWindowTitle(tr("Image Classifier"));
    dialog.setWindowFlags(Qt::Window | Qt::WindowMinMaxButtonsHint |
                          Qt::WindowCloseButtonHint);
    dialog.resize(1200, 700);
    // Upstream classifier.style + utils.theme, generated light/dark pairs.
    const bool dark = palette().color(QPalette::Window).lightness() < 128;
    const auto style = [dark](const char* name) {
        return chatStyle(name, dark);
    };
    // Upstream panel buttons: a 16 px glyph on a transparent 24 px cell.
    const auto iconButton = [this](QWidget* parent, const QString& icon,
                                   const QString& tip, const char* name) {
        auto* widget = new QPushButton(parent);
        widget->setObjectName(QString::fromLatin1(name));
        widget->setIcon(newIcon(icon));
        widget->setIconSize(QSize(16, 16));
        widget->setFixedSize(24, 24);
        widget->setToolTip(tip);
        return widget;
    };
    auto* root = new QHBoxLayout(&dialog);
    root->setContentsMargins(10, 10, 10, 10);
    root->setSpacing(20);
    auto* splitter = new QSplitter(Qt::Horizontal, &dialog);
    splitter->setChildrenCollapsible(false);
    splitter->setHandleWidth(3);
    splitter->setStyleSheet(style("cls_main_splitter"));
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 1);
    root->addWidget(splitter);
    auto* left = new QWidget(splitter);
    left->setMinimumWidth(350);
    auto* leftLayout = new QVBoxLayout(left);
    leftLayout->setContentsMargins(0, 0, 10, 0);
    leftLayout->setSpacing(10);
    // Upstream fit shortcuts read the shared annotation configuration.
    const auto configSequence = [](const QString& key) {
        return annotationConfig::shortcuts(key).value(0);
    };
    const QString fitWindowText = tr("Fit Window");
    const QString fitWidthText = tr("Fit Width");
    auto* titleRow = new QWidget(left);
    auto* titleLayout = new QHBoxLayout(titleRow);
    titleLayout->setContentsMargins(0, 0, 0, 0);
    // Upstream preview_title_spacer balances the preview controls so the file
    // name stays centered; both are visible in MultiTask mode only.
    auto* previewTitleSpacer = new QWidget(titleRow);
    previewTitleSpacer->setFixedWidth(96);
    previewTitleSpacer->hide();
    titleLayout->addWidget(previewTitleSpacer);
    auto* filename = new QLabel(tr("No image loaded"), titleRow);
    filename->setObjectName(QStringLiteral("ClassifierFilename"));
    filename->setAlignment(Qt::AlignCenter);
    filename->setFixedHeight(32);
    filename->setStyleSheet(style("cls_filename_label"));
    titleLayout->addWidget(filename, 1);
    auto* previewControls = new QWidget(titleRow);
    auto* previewControlsLayout = new QHBoxLayout(previewControls);
    previewControlsLayout->setContentsMargins(0, 0, 0, 0);
    previewControlsLayout->setSpacing(0);
    titleLayout->addWidget(previewControls);
    auto* showLabels = iconButton(previewControls, "tag", tr("Show Labels"),
                                  "ClassifierShowLabels");
    auto* maskBackground =
            iconButton(previewControls, "contrast", tr("Mask Background"),
                       "ClassifierMaskBackground");
    auto* fitWindow = iconButton(
            previewControls, "fit-window",
            QStringLiteral("%1 (%2)").arg(
                    fitWindowText, configSequence(QStringLiteral("fit_window"))
                                           .toString(QKeySequence::NativeText)),
            "ClassifierFitWindow");
    auto* fitWidth = iconButton(
            previewControls, "fit-width",
            QStringLiteral("%1 (%2)").arg(
                    fitWidthText, configSequence(QStringLiteral("fit_width"))
                                          .toString(QKeySequence::NativeText)),
            "ClassifierFitWidth");
    const QString checkedStyle =
            QStringLiteral("QPushButton:checked { background-color: %1; }")
                    .arg(style("cls_theme_surface_pressed"));
    for (QPushButton* widget :
         {showLabels, maskBackground, fitWindow, fitWidth}) {
        widget->setCheckable(true);
        widget->setStyleSheet(style("cls_panel_button"));
        previewControlsLayout->addWidget(widget);
    }
    showLabels->setStyleSheet(style("cls_panel_button") + checkedStyle);
    maskBackground->setStyleSheet(style("cls_panel_button") + checkedStyle);
    showLabels->setChecked(true);
    fitWindow->setChecked(true);
    leftLayout->addWidget(titleRow);
    auto* imageContainer = new QWidget(left);
    imageContainer->setObjectName(QStringLiteral("ClassifierImageContainer"));
    imageContainer->setStyleSheet(style("cls_image_container"));
    auto* imageContainerLayout = new QVBoxLayout(imageContainer);
    imageContainerLayout->setContentsMargins(8, 8, 8, 8);
    auto* preview = new ClassifierPreview(imageContainer, dark);
    preview->setObjectName(QStringLiteral("ClassifierPreview"));
    imageContainerLayout->addWidget(preview, 1);
    // Selected categories below the preview; hidden while none is selected.
    auto* overlay = new QLabel(imageContainer);
    overlay->setObjectName(QStringLiteral("ClassifierOverlay"));
    overlay->setAlignment(Qt::AlignCenter);
    overlay->hide();
    imageContainerLayout->addWidget(overlay);
    leftLayout->addWidget(imageContainer, 1);
    // Upstream review state: Pending / Passed / Failed write the document
    // "checked" field and mirror the canvas-panel check controls.
    auto* statusRow = new QHBoxLayout;
    statusRow->setContentsMargins(0, 0, 0, 0);
    statusRow->setSpacing(20);
    statusRow->addStretch();
    const auto statusButton = [&](const QString& text, const char* name,
                                  const char* color) {
        auto* widget = new QRadioButton(text, left);
        widget->setObjectName(QString::fromLatin1(name));
        widget->setStyleSheet(
                QStringLiteral(
                        "QRadioButton { spacing: 4px; }"
                        "QRadioButton::indicator { width: 12px; height: 12px;"
                        " border: 1px solid %1; border-radius: 7px;"
                        " background: %2; }"
                        "QRadioButton::indicator:checked { width: 6px; height: "
                        "6px;"
                        " border: 4px solid %3; border-radius: 7px; }")
                        .arg(style("cls_theme_text_secondary"),
                             style("cls_theme_background"), style(color)));
        statusRow->addWidget(widget);
        return widget;
    };
    auto* statusPending = statusButton(tr("Pending"), "ClassifierStatusPending",
                                       "cls_theme_primary");
    auto* statusPassed = statusButton(tr("Passed"), "ClassifierStatusPassed",
                                      "cls_theme_success");
    auto* statusFailed = statusButton(tr("Failed"), "ClassifierStatusFailed",
                                      "cls_theme_error");
    statusRow->addStretch();
    leftLayout->addLayout(statusRow);
    connect(statusPending, &QRadioButton::clicked, &dialog,
            [&]() { setAnnotationChecked(QJsonValue(false)); });
    connect(statusPassed, &QRadioButton::clicked, &dialog,
            [&]() { setAnnotationChecked(QJsonValue(true)); });
    connect(statusFailed, &QRadioButton::clicked, &dialog, [&]() {
        setAnnotationChecked(QJsonValue(QStringLiteral("failed")));
    });
    // Upstream canvas_adjustment.status_buttons[status].toggled mirrors the
    // canvas-panel check controls onto these buttons.
    if (m_checkStatePass)
        connect(m_checkStatePass, &QRadioButton::toggled, &dialog,
                [statusPassed](bool on) { statusPassed->setChecked(on); });
    if (m_checkStateFail)
        connect(m_checkStateFail, &QRadioButton::toggled, &dialog,
                [statusFailed](bool on) { statusFailed->setChecked(on); });
    if (m_checkStatePending)
        connect(m_checkStatePending, &QRadioButton::toggled, &dialog,
                [statusPending](bool on) { statusPending->setChecked(on); });
    auto* right = new QWidget(splitter);
    auto* layout = new QVBoxLayout(right);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(10);
    // Upstream action_widget: five equal columns; the second row holds the
    // category tools, separated from the mode buttons by a spacer row.
    auto* actionWidget = new QWidget(right);
    auto* controls = new QGridLayout(actionWidget);
    controls->setContentsMargins(10, 4, 0, 0);
    controls->setHorizontalSpacing(8);
    controls->setVerticalSpacing(0);
    controls->setRowMinimumHeight(1, 14);
    for (int column = 0; column < 5; ++column) {
        controls->setColumnStretch(column, 1);
        controls->setColumnMinimumWidth(column, 84);
    }
    layout->addWidget(actionWidget);
    auto button = [actionWidget, controls](const QString& text,
                                           const char* name, int row,
                                           int column) {
        auto* widget = new QPushButton(text, actionWidget);
        widget->setObjectName(QString::fromLatin1(name));
        controls->addWidget(widget, row, column);
        return widget;
    };
    auto* exportButton = button(tr("Export"), "ClassifierExport", 0, 0);
    auto* multiclass = button(tr("MultiClass"), "ClassifierMultiClass", 0, 1);
    auto* multilabel = button(tr("MultiLabel"), "ClassifierMultiLabel", 0, 2);
    auto* multitaskButton =
            button(tr("MultiTask"), "ClassifierMultiTask", 0, 3);
    multitaskButton->setCheckable(true);
    auto* autoRun = button(tr("AutoRun"), "ClassifierAutoRun", 0, 4);
    exportButton->setStyleSheet(style("cls_dialog_button_primary"));
    exportButton->setToolTip(
            tr("Export classified images to folders by category"));
    multiclass->setToolTip(tr("Single-label classification mode"));
    multilabel->setToolTip(tr("Multi-label classification mode"));
    autoRun->setStyleSheet(style("cls_dialog_button_secondary"));
    auto* categoryRow = new QWidget(actionWidget);
    auto* categoryRowLayout = new QHBoxLayout(categoryRow);
    categoryRowLayout->setContentsMargins(0, 0, 0, 0);
    categoryRowLayout->setSpacing(8);
    auto* categoryTitle = new QLabel(tr("Category"), categoryRow);
    categoryTitle->setStyleSheet(style("cls_filename_label"));
    categoryTitle->setToolTip(
            tr("Use number keys (0-9) to quickly select categories"));
    auto* search = new QLineEdit(categoryRow);
    search->setObjectName(QStringLiteral("ClassifierSearch"));
    search->setPlaceholderText(tr("Search categories..."));
    search->setClearButtonEnabled(true);
    search->setStyleSheet(style("workspace_dock"));
    categoryRowLayout->addWidget(categoryTitle);
    categoryRowLayout->addWidget(search, 1);
    controls->addWidget(categoryRow, 2, 0, 1, 3);
    auto* categoryTools = new QWidget(actionWidget);
    auto* toolsLayout = new QHBoxLayout(categoryTools);
    toolsLayout->setContentsMargins(0, 0, 0, 0);
    toolsLayout->setSpacing(0);
    toolsLayout->addStretch();
    auto* ai = iconButton(categoryTools, "wand", tr("AI Assistant"),
                          "ClassifierAI");
    auto* add = iconButton(categoryTools, "plus", tr("Add Label"),
                           "ClassifierAddLabel");
    auto* remove = iconButton(categoryTools, "minus", tr("Delete Label"),
                              "ClassifierDeleteLabel");
    auto* rename = iconButton(categoryTools, "edit", tr("Edit Label"),
                              "ClassifierEditLabel");
    auto* stats = iconButton(categoryTools, "eye", tr("View Statistics"),
                             "ClassifierStatistics");
    auto* localMenu = new QMenu(categoryTools);
    auto* localImage = localMenu->addAction(tr("Run"));
    localImage->setObjectName(QStringLiteral("ClassifierLocalAI"));
    auto* localBatch = localMenu->addAction(tr("AutoRun"));
    localBatch->setObjectName(QStringLiteral("ClassifierLocalAutoRun"));
    // ACloudViewer-only entry: upstream has no local classification model,
    // and this is the only UI into the AICore classification models.
    auto* local = iconButton(categoryTools, "cpu-ai", tr("Local model"),
                             "ClassifierLocalModel");
    local->setToolTip(
            tr("Uses the classification model's trained category labels."));
    connect(local, &QPushButton::clicked, &dialog, [=] {
        localMenu->popup(local->mapToGlobal(QPoint(0, local->height() + 1)));
    });
    for (QPushButton* widget : {ai, add, remove, rename, stats, local}) {
        widget->setStyleSheet(style("cls_panel_button"));
        toolsLayout->addWidget(widget);
    }
    controls->addWidget(categoryTools, 2, 3, 1, 2);
    auto* aiStatus = new QLabel(right);
    aiStatus->setObjectName(QStringLiteral("ClassifierAIStatus"));
    aiStatus->setWordWrap(true);
    aiStatus->hide();
    // ACloudViewer-only remote status line, shown only while it has text.
    auto setAiStatus = [&](const QString& text) {
        aiStatus->setText(text);
        aiStatus->setVisible(!text.isEmpty());
    };
    layout->addWidget(aiStatus);
    auto* scroll = new QScrollArea(right);
    scroll->setObjectName(QStringLiteral("ClassifierScrollArea"));
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto* categories = new QWidget(scroll);
    auto* categoryLayout = new QVBoxLayout(categories);
    categoryLayout->setContentsMargins(10, 10, 10, 10);
    categoryLayout->setSpacing(15);
    categoryLayout->setAlignment(Qt::AlignTop);
    scroll->setWidget(categories);
    layout->addWidget(scroll, 1);
    // Upstream object_row: shown by set_multitask_mode in place of the
    // category row; the attribute form below it edits the selected object.
    // Upstream _object_navigation_icon: a circle with a chevron, drawn in the
    // theme text color.
    const auto objectNavigationIcon = [style](bool up) {
        QPixmap pixmap(32, 32);
        pixmap.setDevicePixelRatio(2.0);
        pixmap.fill(Qt::transparent);
        QPainter painter(&pixmap);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(QPen(QColor(style("cls_theme_text")), 2));
        painter.drawEllipse(4, 4, 24, 24);
        if (up) {
            painter.drawLine(10, 19, 16, 13);
            painter.drawLine(16, 13, 22, 19);
        } else {
            painter.drawLine(10, 13, 16, 19);
            painter.drawLine(16, 19, 22, 13);
        }
        return QIcon(pixmap);
    };
    auto* objectBar = new QWidget(actionWidget);
    auto* objectLayout = new QHBoxLayout(objectBar);
    objectLayout->setContentsMargins(0, 0, 0, 0);
    objectLayout->setSpacing(8);
    auto* objectLabel = new QLabel(tr("Object"), objectBar);
    objectLabel->setObjectName(QStringLiteral("ClassifierObjectLabel"));
    objectLabel->setStyleSheet(style("cls_filename_label"));
    auto* objectCombo = new QComboBox(objectBar);
    objectCombo->setObjectName(QStringLiteral("ClassifierObject"));
    objectCombo->setMaximumWidth(280);
    objectCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    auto* objectTools = new QWidget(objectBar);
    auto* objectToolsLayout = new QHBoxLayout(objectTools);
    objectToolsLayout->setContentsMargins(0, 0, 0, 0);
    objectToolsLayout->setSpacing(0);
    auto* previousObject = new QPushButton(objectTools);
    previousObject->setObjectName(QStringLiteral("ClassifierPreviousObject"));
    previousObject->setIcon(objectNavigationIcon(true));
    previousObject->setIconSize(QSize(16, 16));
    previousObject->setFixedSize(24, 24);
    previousObject->setToolTip(tr("Previous object (Shift+A)"));
    auto* nextObject = new QPushButton(objectTools);
    nextObject->setObjectName(QStringLiteral("ClassifierNextObject"));
    nextObject->setIcon(objectNavigationIcon(false));
    nextObject->setIconSize(QSize(16, 16));
    nextObject->setFixedSize(24, 24);
    nextObject->setToolTip(tr("Next object (Shift+D)"));
    auto* objectAi = iconButton(objectTools, "wand", tr("AI Assistant"),
                                "ClassifierMultiTaskAI");
    auto* loadAttributes =
            iconButton(objectTools, "upload", tr("Load Attributes"),
                       "ClassifierLoadAttributes");
    auto* objectHelp = iconButton(objectTools, "book-open", tr("User Manual"),
                                  "ClassifierMultiTaskHelp");
    for (QPushButton* widget :
         {previousObject, nextObject, objectAi, loadAttributes, objectHelp}) {
        widget->setStyleSheet(style("cls_panel_button"));
        objectToolsLayout->addWidget(widget);
    }
    connect(objectHelp, &QPushButton::clicked, &dialog, [&]() {
        // Upstream open_multitask_help: the zh_CN UI opens the Simplified
        // Chinese manual page.
        const bool chinese =
                annotationConfig::value("language").toString() == "zh_CN";
        QDesktopServices::openUrl(QUrl(
                QStringLiteral(
                        "https://xanylabeling.com%1/examples/classification/"
                        "shape-level")
                        .arg(chinese ? QStringLiteral("/zh-Hans")
                                     : QString())));
    });
    objectLayout->addWidget(objectLabel);
    objectLayout->addWidget(objectCombo, 1);
    objectLayout->addStretch();
    objectLayout->addWidget(objectTools);
    controls->addWidget(objectBar, 2, 0, 1, 5);
    objectBar->hide();
    auto* attributeScroll = new QScrollArea(right);
    attributeScroll->setObjectName(QStringLiteral("ClassifierAttributeScroll"));
    attributeScroll->setWidgetResizable(true);
    auto* attributeForm = new QWidget(attributeScroll);
    attributeForm->setObjectName(QStringLiteral("ClassifierAttributeForm"));
    auto* formLayout = new QVBoxLayout(attributeForm);
    formLayout->setContentsMargins(0, 0, 0, 0);
    attributeScroll->setWidget(attributeForm);
    layout->addWidget(attributeScroll, 1);
    // Upstream nav_widget: centered previous / page / next row.
    auto* navWidget = new QWidget(right);
    navWidget->setFixedHeight(32);
    auto* nav = new QHBoxLayout(navWidget);
    nav->setContentsMargins(10, 0, 10, 0);
    nav->setSpacing(8);
    nav->addStretch();
    auto* previous = iconButton(
            navWidget, "arrow-left",
            tr("Previous image (A) | Previous unlabeled image (Ctrl+A)"),
            "ClassifierPrevious");
    previous->setFixedSize(32, 32);
    previous->setStyleSheet(style("cls_button"));
    auto* page = new QLineEdit(navWidget);
    page->setObjectName(QStringLiteral("ClassifierPage"));
    page->setFixedSize(68, 32);
    page->setAlignment(Qt::AlignCenter);
    page->setStyleSheet(style("vqa_page_input"));
    auto* next =
            iconButton(navWidget, "arrow-right",
                       tr("Next image (D) | Next unlabeled image (Ctrl+D)"),
                       "ClassifierNext");
    next->setFixedSize(32, 32);
    next->setStyleSheet(style("cls_button"));
    nav->addWidget(previous);
    nav->addWidget(page);
    nav->addWidget(next);
    nav->addStretch();
    layout->addWidget(navWidget);
    splitter->setSizes({600, 600});
    bool singleLabel = true;
    bool multitask = false;
    int selectedObject = -1;  // -1 = "All objects"
    QString objectSource;
    bool classificationStarted = false;
    bool batchStarted = false;
    bool updating = false;
    bool remoteBusy = false, remoteBatch = false, remoteMultitask = false;
    bool remoteCancel = false;
    int remoteConcurrency = 1;
    int remoteNext = 0, remoteDone = 0, remoteSucceeded = 0;
    int remoteFailed = 0, remoteSkipped = 0;
    quint64 remoteGeneration = 0, remoteOperation = 0;
    QString remoteSource;
    QStringList remoteErrors;
    QStringList remoteSkippedAttributes;
    // Upstream ClassificationBatch.files / MultiTaskBatch.files: the sidecar
    // bytes read when a batch was prepared, refreshed after each commit.
    QHash<QString, QByteArray> remoteSidecarBytes;
    // One queued AI request: a classification image, or a multitask object of
    // the current image (no sidecar) or of another image's sidecar.
    struct RemoteJob {
        QString image;
        QString sidecar;
        QString crop;  // multitask temporary crop, written on dispatch
        int shape = -1;
        AnnotationShape geometry;
        QString label;
        QJsonArray points;
        QJsonObject schema;
        AnnotationChatRequest request;
    };
    QVector<RemoteJob> remoteJobs;
    // Upstream MultiTaskBatch / ClassificationBatch: a pool of workers with at
    // most "Concurrent requests" requests in flight.
    QVector<ChatServiceClient*> remoteClients;
    QHash<ChatServiceClient*, int> remoteActive;  // client -> job index
    std::unique_ptr<QTemporaryDir> cropDir;
    int cropCounter = 0;
    QVector<QAction*> classificationCommands;
    QVector<QAction*> objectCommands;
    auto* remoteProgress = new QProgressDialog(tr("Processing images..."),
                                               tr("Cancel"), 0, 0, &dialog);
    remoteProgress->setObjectName(QStringLiteral("ClassifierVLMProgress"));
    remoteProgress->setWindowModality(Qt::WindowModal);
    remoteProgress->setMinimumDuration(0);
    remoteProgress->setAutoClose(false);
    // reset() stops the constructor-armed forceShow timer, which would
    // otherwise pop this hidden modal dialog up by itself.
    remoteProgress->reset();
    remoteProgress->hide();
    auto busy = [&]() {
        return remoteBusy || m_inferenceRunning || m_batchRunning ||
               m_downloader->isBusy();
    };
    QStringList labels;
    for (int i = 0; i < m_flags->count(); ++i)
        labels.append(m_flags->item(i)->text());
    QVector<QCheckBox*> boxes;
    auto applyFilter = [&]() {
        const QStringList terms = search->text().toCaseFolded().split(
                QLatin1Char(' '), QtCompat::SkipEmptyParts);
        for (QCheckBox* box : boxes) {
            bool visible = true;
            for (const QString& term : terms)
                visible &= box->property("category")
                                   .toString()
                                   .toCaseFolded()
                                   .contains(term);
            box->setVisible(visible);
        }
    };
    std::function<void()> refresh;
    auto updateFilename = [&]() {
        if (m_imagePath.isEmpty()) {
            filename->setText(tr("No image loaded"));
            return;
        }
        QString title = QFileInfo(m_imagePath).fileName();
        const int row = m_files->currentRow();
        if (row >= 0 &&
            m_files->item(row)->data(Qt::UserRole).toString() == m_imagePath)
            title += QStringLiteral(" (%1/%2)")
                             .arg(row + 1)
                             .arg(m_files->count());
        if (!multitask) {
            const auto flags =
                    m_document.value(QStringLiteral("flags")).toObject();
            const bool labeled = std::any_of(
                    labels.cbegin(), labels.cend(), [&](const QString& label) {
                        return flags.value(label).toBool();
                    });
            title += labeled ? QStringLiteral(" \u2705")
                             : QStringLiteral(" \u274c");
        }
        filename->setText(title);
    };
    auto writeFlags = [&]() {
        if (updating || m_imagePath.isEmpty() || m_sidecarBlocked) return;
        QJsonObject flags;
        for (QCheckBox* box : boxes)
            flags.insert(box->property("category").toString(),
                         box->isChecked());
        m_document.insert(QStringLiteral("flags"), flags);
        m_imageFlagNames = labels;
        updateFlags();
        setDirty(true);
        QStringList selected;
        for (QCheckBox* box : boxes)
            if (box->isChecked())
                selected.append(box->property("category").toString());
        overlay->setText(selected.join(QStringLiteral(", ")));
        overlay->setVisible(!selected.isEmpty());
        updateFilename();
    };
    auto rebuild = [&]() {
        for (QCheckBox* box : boxes) delete box;
        boxes.clear();
        for (const QString& label : labels) {
            auto* box = new QCheckBox(
                    QStringLiteral("%1(%2)").arg(label).arg(boxes.size()),
                    categories);
            box->setProperty("category", label);
            box->setObjectName(QStringLiteral("ClassifierCategory"));
            categoryLayout->addWidget(box);
            boxes.append(box);
            connect(box, &QCheckBox::toggled, &dialog, [&, box](bool checked) {
                if (updating) return;
                if (singleLabel && checked) {
                    for (QCheckBox* other : boxes) {
                        if (other == box) continue;
                        const QSignalBlocker block(other);
                        other->setChecked(false);
                    }
                }
                writeFlags();
            });
        }
        applyFilter();
    };
    // Upstream MultiTaskForm.set_value: the shape is edited in place and the
    // document becomes dirty. group_id stays the plugin's top-level extra
    // field, an empty value clears it.
    auto writeAttribute = [&](int index, const QString& name,
                              const QString& type, const QString& value,
                              bool undo) {
        if (index < 0 || index >= m_canvas->shapes().size() ||
            m_imagePath.isEmpty() || m_sidecarBlocked)
            return;
        const AnnotationShape& shape = m_canvas->shapes().at(index);
        if (type == QStringLiteral("group_id")) {
            const QJsonValue next = value.isEmpty()
                                            ? QJsonValue(QJsonValue::Undefined)
                                            : QJsonValue(value.toInt());
            const QJsonValue current =
                    shape.extra.value(QStringLiteral("group_id"));
            if (next.isUndefined() ? current.isUndefined() : current == next)
                return;
            if (undo) snapshot();
            m_canvas->setShapeExtra(index, QStringLiteral("group_id"), next);
            const QSignalBlocker block(objectCombo);
            objectCombo->setItemText(
                    index + 1,
                    next.isDouble() ? tr("%1 (%2)", "object label (group id)")
                                              .arg(shape.label)
                                              .arg(next.toInt())
                                    : shape.label);
        } else {
            QJsonObject attributes =
                    shape.extra.value(QStringLiteral("attributes")).toObject();
            if (attributes.value(name) == QJsonValue(value)) return;
            if (undo) snapshot();
            attributes.insert(name, value);
            m_canvas->setShapeExtra(index, QStringLiteral("attributes"),
                                    attributes);
        }
        updateObjects();
        setDirty(true);
    };
    // Upstream MultiTaskForm.show_object: one bold title row and one control
    // per configured attribute of the selected object's label.
    auto showObject = [&](int index) {
        QLayoutItem* item;
        while ((item = formLayout->takeAt(0)) != nullptr) {
            if (item->widget()) item->widget()->deleteLater();
            delete item;
        }
        const QVector<AnnotationShape>& shapes = m_canvas->shapes();
        const AnnotationShape* shape = index >= 0 && index < shapes.size()
                                               ? &shapes.at(index)
                                               : nullptr;
        const QJsonObject properties =
                shape ? m_attributes.value(shape->label) : QJsonObject();
        if (m_attributes.isEmpty() || (shape && properties.isEmpty())) {
            formLayout->addStretch();
            auto* message = new QLabel(
                    tr("Please load an object attributes configuration file "
                       "first."),
                    attributeForm);
            message->setAlignment(Qt::AlignCenter);
            message->setWordWrap(true);
            formLayout->addWidget(message);
            formLayout->addStretch();
            return;
        }
        if (!shape) {
            formLayout->addStretch();
            return;
        }
        const QJsonObject types = m_attributeWidgetTypes.value(shape->label);
        const QJsonObject existing =
                shape->extra.value(QStringLiteral("attributes")).toObject();
        for (auto it = properties.constBegin(); it != properties.constEnd();
             ++it) {
            const QString name = it.key();
            const QString type =
                    types.value(name).toString(QStringLiteral("combobox"));
            const QJsonValue value = existing.value(name);
            // Upstream MultiTaskForm.show_object: a bold title row that
            // carries an option search box for combobox attributes.
            auto* title = new QWidget(attributeForm);
            auto* titleLayout = new QHBoxLayout(title);
            titleLayout->setContentsMargins(0, 0, 0, 0);
            titleLayout->setSpacing(8);
            auto* titleLabel = new QLabel(name, title);
            QFont font = titleLabel->font();
            font.setBold(true);
            titleLabel->setFont(font);
            titleLayout->addWidget(titleLabel);
            titleLayout->addStretch();
            QLineEdit* optionSearch = nullptr;
            if (type == QStringLiteral("combobox")) {
                optionSearch = new QLineEdit(title);
                optionSearch->setObjectName(
                        QStringLiteral("ClassifierAttributeSearch"));
                optionSearch->setPlaceholderText(tr("Search options..."));
                optionSearch->setClearButtonEnabled(true);
                optionSearch->setMaximumWidth(240);
                titleLayout->addWidget(optionSearch);
            }
            formLayout->addWidget(title);
            if (type == QStringLiteral("lineedit")) {
                auto* edit = new QLineEdit(
                        value.isUndefined() ? QString() : value.toString(),
                        attributeForm);
                edit->setObjectName(QStringLiteral("ClassifierAttribute"));
                formLayout->addWidget(edit);
                // One undo step per editing session of the field.
                const auto snapshotted = std::make_shared<bool>(false);
                connect(edit, &QLineEdit::textEdited, &dialog,
                        [&, index, name, type,
                         snapshotted](const QString& text) {
                            writeAttribute(index, name, type, text,
                                           !*snapshotted);
                            *snapshotted = true;
                        });
                continue;
            }
            if (type == QStringLiteral("radiobutton")) {
                auto* row = new QWidget(attributeForm);
                auto* rowLayout = new QVBoxLayout(row);
                rowLayout->setContentsMargins(0, 0, 0, 0);
                auto* group = new QButtonGroup(row);
                QStringList choices;
                for (const QJsonValue& option : it.value().toArray())
                    choices.append(option.toString());
                if (!value.isUndefined() && !choices.contains(value.toString()))
                    choices.append(value.toString());
                for (const QString& choice : choices) {
                    auto* radio = new QRadioButton(choice, row);
                    group->addButton(radio);
                    radio->setChecked(!value.isUndefined() &&
                                      value.toString() == choice);
                    connect(radio, &QRadioButton::toggled, &dialog,
                            [&, index, name, type, choice](bool checked) {
                                if (checked)
                                    writeAttribute(index, name, type, choice,
                                                   true);
                            });
                    rowLayout->addWidget(radio);
                }
                formLayout->addWidget(row);
                continue;
            }
            auto* combo = new QComboBox(attributeForm);
            combo->setObjectName(QStringLiteral("ClassifierAttribute"));
            QStringList choices;
            if (type == QStringLiteral("group_id")) {
                // Existing group ids of the image, sorted as strings.
                QSet<QString> ids;
                for (const AnnotationShape& other : shapes) {
                    const QJsonValue group =
                            other.extra.value(QStringLiteral("group_id"));
                    if (group.isDouble())
                        ids.insert(QString::number(group.toInt()));
                }
                choices = ids.values();
                choices.sort();
            } else {
                for (const QJsonValue& option : it.value().toArray())
                    choices.append(option.toString());
            }
            combo->addItem(QString());
            combo->addItems(choices);
            const QString text = value.isUndefined() ? QString()
                                 : type == QStringLiteral("group_id")
                                         ? QString::number(value.toInt())
                                         : value.toString();
            if (!text.isEmpty() && combo->findText(text) < 0)
                combo->addItem(text);
            {
                const QSignalBlocker block(combo);
                combo->setCurrentText(text);
            }
            formLayout->addWidget(combo);
            connect(combo, &QComboBox::currentTextChanged, &dialog,
                    [&, index, name, type](const QString& text) {
                        writeAttribute(index, name, type, text, true);
                    });
            if (optionSearch) {
                // Upstream filter_options: hide the options that do not
                // contain the query (the leading empty item stays).
                connect(optionSearch, &QLineEdit::textChanged, &dialog,
                        [combo](const QString& text) {
                            auto* list =
                                    qobject_cast<QListView*>(combo->view());
                            if (!list) return;
                            for (int row = 1; row < combo->count(); ++row)
                                list->setRowHidden(
                                        row,
                                        !combo->itemText(row).contains(
                                                text, Qt::CaseInsensitive));
                        });
            }
        }
        formLayout->addStretch();
    };
    auto selectObject = [&](int index) {
        if (!multitask) return;
        const QVector<AnnotationShape>& shapes = m_canvas->shapes();
        if (index < 0 || index >= shapes.size()) index = -1;
        selectedObject = index;
        {
            const QSignalBlocker block(objectCombo);
            objectCombo->setCurrentIndex(index + 1);
        }
        objectLabel->setText(
                tr("Object (%1/%2)").arg(index + 1).arg(shapes.size()));
        const bool locked = busy();
        objectCombo->setEnabled(!locked && !shapes.isEmpty());
        previousObject->setEnabled(!locked && !shapes.isEmpty());
        nextObject->setEnabled(!locked && !shapes.isEmpty());
        bool configured = false;
        for (int i = 0; i < shapes.size() && !configured; ++i)
            configured = (index < 0 || i == index) &&
                         !m_attributes.value(shapes.at(i).label).isEmpty();
        objectAi->setEnabled(!locked && !m_imagePath.isEmpty() && configured);
        objectAi->setToolTip(configured ? tr("AI Assistant")
                                        : tr("Select an object with configured "
                                             "attributes first."));
        showObject(index);
        preview->setObjects(shapes, index);
    };
    // Upstream refresh_objects resets the selection when the image changes.
    auto refreshObjects = [&]() {
        const QVector<AnnotationShape>& shapes = m_canvas->shapes();
        if (objectSource != m_imagePath) {
            objectSource = m_imagePath;
            selectedObject = -1;
        }
        QSignalBlocker block(objectCombo);
        objectCombo->clear();
        objectCombo->addItem(tr("All objects"));
        for (const AnnotationShape& shape : shapes) {
            const QJsonValue group =
                    shape.extra.value(QStringLiteral("group_id"));
            objectCombo->addItem(
                    group.isDouble() ? tr("%1 (%2)", "object label (group id)")
                                               .arg(shape.label)
                                               .arg(group.toInt())
                                     : shape.label);
        }
        block.unblock();
        selectObject(selectedObject);
    };
    // Upstream set_preview_fit / reset_preview_fit: switching the fit mode
    // resets the zoom and returns to "All objects".
    auto setPreviewFit = [&](bool width) {
        preview->setFitWidth(width);
        fitWindow->setChecked(!width);
        fitWidth->setChecked(width);
    };
    auto resetPreviewFit = [&](bool width) {
        selectObject(-1);
        setPreviewFit(width);
    };
    // Upstream move_object: stepping to another object also focuses it.
    auto stepObject = [&](int delta) {
        const int count = m_canvas->shapes().size();
        if (count == 0) return;
        selectObject(selectedObject < 0
                             ? (delta > 0 ? 0 : count - 1)
                             : (selectedObject + delta + count) % count);
        preview->focusSelectedObject();
    };
    auto applyMode = [&]() {
        {
            const QSignalBlocker block(multitaskButton);
            multitaskButton->setChecked(multitask);
        }
        const bool locked = busy();
        // Upstream set_multitask_mode: the category tools and the object row
        // replace each other; the mode buttons stay clickable and only the
        // active variant is highlighted.
        const auto modeButton = [&](QPushButton* widget, bool active) {
            widget->setStyleSheet(
                    style(active ? "cls_dialog_button_light_green"
                                 : "cls_dialog_button_secondary"));
        };
        modeButton(multitaskButton, multitask);
        modeButton(multiclass, !multitask && singleLabel);
        modeButton(multilabel, !multitask && !singleLabel);
        categoryTitle->setText(multitask ? tr("Object") : tr("Category"));
        categoryRow->setVisible(!multitask);
        categoryTools->setVisible(!multitask);
        scroll->setVisible(!multitask);
        overlay->setVisible(!multitask && !overlay->text().isEmpty());
        previewControls->setVisible(multitask);
        previewTitleSpacer->setVisible(multitask);
        preview->setMultitaskEnabled(multitask);
        if (multitask) setPreviewFit(false);
        objectBar->setVisible(multitask);
        attributeScroll->setVisible(multitask);
        exportButton->setEnabled(!multitask && !locked);
        autoRun->setToolTip(
                multitask ? tr("Use AI to process objects in all images")
                          : tr("Use AI to automatically classify all images "
                               "in batch"));
        for (QAction* action : classificationCommands)
            action->setEnabled(!multitask);
        for (QAction* action : objectCommands)
            action->setEnabled(multitask && !locked);
    };
    refresh = [&]() {
        updating = true;
        const QJsonObject flags =
                m_document.value(QStringLiteral("flags")).toObject();
        for (QCheckBox* box : boxes)
            box->setChecked(
                    flags.value(box->property("category").toString()).toBool());
        updateFilename();
        preview->setImage(m_image);
        QStringList selected;
        for (const QString& label : labels)
            if (flags.value(label).toBool()) selected.append(label);
        overlay->setText(selected.join(QStringLiteral(", ")));
        overlay->setVisible(!selected.isEmpty());
        // Upstream update_image_display: the page is the image position, "1"
        // for a file outside the list and "0" without any file.
        const int row = m_files->currentRow();
        page->setText(m_imagePath.isEmpty() ? QStringLiteral("0")
                      : row < 0             ? QStringLiteral("1")
                                            : QString::number(row + 1));
        previous->setEnabled(row > 0);
        next->setEnabled(row >= 0 && row + 1 < m_files->count());
        multiclass->setCheckable(true);
        multilabel->setCheckable(true);
        multiclass->setChecked(singleLabel);
        multilabel->setChecked(!singleLabel);
        const bool locked = busy();
        previous->setEnabled(!locked && previous->isEnabled());
        next->setEnabled(!locked && next->isEnabled());
        page->setEnabled(!locked);
        // Upstream update_image_display: the review state follows the
        // canvas-panel check controls and needs a loaded image.
        auto* checkedStatus = statusPending;
        if (m_checkStateFail && m_checkStateFail->isChecked())
            checkedStatus = statusFailed;
        else if (m_checkStatePass && m_checkStatePass->isChecked())
            checkedStatus = statusPassed;
        checkedStatus->setChecked(true);
        for (QRadioButton* widget : {statusPending, statusPassed, statusFailed})
            widget->setEnabled(!m_imagePath.isEmpty());
        for (QPushButton* widget :
             {add, remove, rename, ai, autoRun, multitaskButton})
            widget->setEnabled(!locked);
        local->setEnabled(!locked);
        for (QCheckBox* box : boxes)
            box->setEnabled(!locked && !m_sidecarBlocked &&
                            !m_imagePath.isEmpty());
        applyMode();
        updating = false;
    };
    auto activate = [&](int index) {
        if (busy() || index < 0 || index >= m_files->count()) return;
        openFile(m_files->item(index)->data(Qt::UserRole).toString());
        refresh();
    };
    auto readFlags = [&](const QString& image) {
        if (image == m_imagePath)
            return m_document.value(QStringLiteral("flags")).toObject();
        QFile file(sidecarPathFor(image));
        if (!file.open(QIODevice::ReadOnly)) return QJsonObject{};
        return QJsonDocument::fromJson(file.readAll())
                .object()
                .value(QStringLiteral("flags"))
                .toObject();
    };
    auto unlabeled = [&](int direction) {
        const int count = m_files->count(), current = m_files->currentRow();
        for (int step = 1; step < count; ++step) {
            const int index = (current + direction * step + count) % count;
            const QJsonObject flags = readFlags(
                    m_files->item(index)->data(Qt::UserRole).toString());
            bool labeled = false;
            for (const QString& label : labels)
                labeled |= flags.value(label).toBool();
            if (!labeled) {
                activate(index);
                return;
            }
        }
        QMessageBox::information(&dialog, tr("Info"),
                                 tr("No unlabeled images found."));
    };
    // Preserve all annotation fields while changing the flag vocabulary. Bad
    // JSON is reported and left intact. Each sidecar commits atomically.
    auto updateVocabulary = [&](const QStringList& names,
                                const QMap<QString, QString>& oldNames) {
        QProgressDialog progress(tr("Updating label files..."), tr("Cancel"), 0,
                                 m_files->count(), &dialog);
        for (int i = 0; i < m_files->count(); ++i) {
            if (progress.wasCanceled()) break;
            const QString image =
                    m_files->item(i)->data(Qt::UserRole).toString();
            const QString path = sidecarPathFor(image);
            QJsonObject object;
            if (image == m_imagePath)
                object = m_document;
            else {
                QFile file(path);
                if (!file.exists()) continue;
                if (!file.open(QIODevice::ReadOnly)) {
                    QMessageBox::warning(&dialog, tr("Image Classifier"),
                                         file.errorString());
                    return false;
                }
                QJsonParseError error;
                const QJsonDocument doc =
                        QJsonDocument::fromJson(file.readAll(), &error);
                if (error.error != QJsonParseError::NoError ||
                    !doc.isObject()) {
                    QMessageBox::warning(
                            &dialog, tr("Image Classifier"),
                            tr("Invalid annotation: %1").arg(path));
                    return false;
                }
                object = doc.object();
            }
            const QJsonObject before =
                    object.value(QStringLiteral("flags")).toObject();
            QJsonObject after;
            for (const QString& name : names)
                after.insert(name,
                             before.value(oldNames.value(name, name)).toBool());
            object.insert(QStringLiteral("flags"), after);
            if (image == m_imagePath) {
                m_document = object;
                setDirty(true);
            } else {
                QSaveFile file(path);
                const QByteArray data = QJsonDocument(object).toJson();
                if (!file.open(QIODevice::WriteOnly) ||
                    file.write(data) != data.size() || !file.commit()) {
                    QMessageBox::warning(&dialog, tr("Image Classifier"),
                                         file.errorString());
                    return false;
                }
            }
            progress.setValue(i + 1);
        }
        labels = names;
        m_imageFlagNames = labels;
        updateFlags();
        rebuild();
        refresh();
        return true;
    };
    connect(search, &QLineEdit::textChanged, &dialog,
            [&](const QString&) { applyFilter(); });
    connect(previous, &QPushButton::clicked, &dialog,
            [&]() { activate(m_files->currentRow() - 1); });
    connect(next, &QPushButton::clicked, &dialog,
            [&]() { activate(m_files->currentRow() + 1); });
    const auto pageCount = [&]() { return std::max(1, m_files->count()); };
    // Upstream validate_page_input: digits only, never above the last page.
    connect(page, &QLineEdit::textChanged, &dialog, [&](const QString& text) {
        QString digits;
        for (const QChar& character : text)
            if (character.isDigit()) digits += character;
        if (digits.toInt() > pageCount()) digits = QString::number(pageCount());
        if (digits != text) {
            const QSignalBlocker block(page);
            page->setText(digits);
        }
    });
    // Upstream on_page_input_finished only restores or clamps the text; the
    // page change itself is the Return key's jump_to_page.
    const auto clampPage = [&]() -> int {
        const QString text = page->text();
        if (text.isEmpty()) {
            refresh();
            return 0;
        }
        const int value = qBound(1, text.toInt(), pageCount());
        const QSignalBlocker block(page);
        page->setText(QString::number(value));
        return value;
    };
    connect(page, &QLineEdit::editingFinished, &dialog, [&]() { clampPage(); });
    connect(page, &QLineEdit::returnPressed, &dialog, [&]() {
        const int value = clampPage();
        if (value) activate(value - 1);
    });
    // Upstream switch_to_multiclass / switch_to_multilabel leave MultiTask
    // mode before changing the classification mode.
    auto leaveMultitask = [&]() {
        if (!multitask) return;
        multitask = false;
        applyMode();
    };
    connect(multilabel, &QPushButton::clicked, &dialog, [&]() {
        leaveMultitask();
        singleLabel = false;
        refresh();
    });
    connect(multiclass, &QPushButton::clicked, &dialog, [&]() {
        leaveMultitask();
        if (!singleLabel &&
            QMessageBox::question(
                    &dialog, tr("Switch Mode"),
                    tr("Switching to MultiClass mode will only keep the first "
                       "label for each image. Other labels will be discarded. "
                       "Continue?"),
                    QMessageBox::Yes | QMessageBox::No,
                    QMessageBox::No) == QMessageBox::Yes) {
            singleLabel = true;
        }
        refresh();
    });
    connect(multitaskButton, &QPushButton::toggled, &dialog, [&](bool on) {
        multitask = on;
        applyMode();
        updateFilename();
        if (on) refreshObjects();
    });
    connect(loadAttributes, &QPushButton::clicked, &dialog, [&]() {
        uploadShapeAttributes();
        refreshObjects();
    });
    connect(objectCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
            &dialog, [&](int index) { selectObject(index - 1); });
    connect(previousObject, &QPushButton::clicked, &dialog,
            [&]() { stepObject(-1); });
    connect(nextObject, &QPushButton::clicked, &dialog,
            [&]() { stepObject(1); });
    preview->objectClicked = [&](int index) {
        if (multitask) selectObject(index);
    };
    connect(showLabels, &QPushButton::toggled, &dialog,
            [&](bool visible) { preview->setShowLabels(visible); });
    connect(maskBackground, &QPushButton::toggled, &dialog,
            [&](bool enabled) { preview->setMaskBackground(enabled); });
    connect(fitWindow, &QPushButton::clicked, &dialog,
            [&]() { resetPreviewFit(false); });
    connect(fitWidth, &QPushButton::clicked, &dialog,
            [&]() { resetPreviewFit(true); });
    connect(m_canvas, &AnnotationCanvas::shapesChanged, &dialog, [&]() {
        if (multitask) refreshObjects();
    });
    connect(add, &QPushButton::clicked, &dialog, [&]() {
        bool ok = false;
        const QString text = QInputDialog::getMultiLineText(
                &dialog, tr("Add Label"), tr("One label per line"), {}, &ok);
        if (!ok) return;
        QStringList names = labels;
        for (const QString& line : text.split(QLatin1Char('\n'))) {
            const QString label = line.trimmed();
            if (!label.isEmpty() && !names.contains(label)) names.append(label);
        }
        updateVocabulary(names, {});
    });
    connect(remove, &QPushButton::clicked, &dialog, [&]() {
        bool ok = false;
        const QString name =
                QInputDialog::getItem(&dialog, tr("Delete Label"), tr("Label"),
                                      labels, 0, false, &ok);
        if (ok) {
            QStringList names = labels;
            names.removeAll(name);
            updateVocabulary(names, {});
        }
    });
    connect(rename, &QPushButton::clicked, &dialog, [&]() {
        bool ok = false;
        const QString old = QInputDialog::getItem(
                &dialog, tr("Edit Label"), tr("Label"), labels, 0, false, &ok);
        if (!ok) return;
        const QString name = QInputDialog::getText(&dialog, tr("Edit Label"),
                                                   tr("New label"),
                                                   QLineEdit::Normal, old, &ok)
                                     .trimmed();
        if (!ok || name.isEmpty() || name == old) return;
        if (labels.contains(name)) {
            QMessageBox::warning(&dialog, tr("Edit Label"),
                                 tr("Label already exists"));
            return;
        }
        QStringList names = labels;
        names[names.indexOf(old)] = name;
        updateVocabulary(names, {{name, old}});
    });
    connect(stats, &QPushButton::clicked, &dialog, [&]() {
        QMap<QString, int> counts;
        for (const QString& label : labels) counts.insert(label, 0);
        int labeled = 0;
        for (int i = 0; i < m_files->count(); ++i) {
            const QJsonObject flags =
                    readFlags(m_files->item(i)->data(Qt::UserRole).toString());
            bool selected = false;
            for (auto flag = flags.begin(); flag != flags.end(); ++flag) {
                if (!flag.value().toBool()) continue;
                ++counts[flag.key()];
                selected = true;
            }
            if (selected) ++labeled;
        }
        const int total = m_files->count();
        QDialog statistics(&dialog);
        statistics.setObjectName(QStringLiteral("ClassifierStatisticsDialog"));
        statistics.setWindowTitle(tr("Dataset Statistics"));
        statistics.resize(680, 480);
        auto* layout = new QVBoxLayout(&statistics);
        auto* cards = new QHBoxLayout;
        layout->addLayout(cards);
        const auto card = [&](const QString& title, const QString& value,
                              const QString& name) {
            auto* panel = new QFrame(&statistics);
            panel->setFrameShape(QFrame::StyledPanel);
            panel->setAutoFillBackground(true);
            panel->setBackgroundRole(QPalette::AlternateBase);
            auto* box = new QVBoxLayout(panel);
            auto* metric = new QLabel(value, panel);
            metric->setObjectName(name);
            QFont font = metric->font();
            font.setBold(true);
            font.setPointSize(font.pointSize() + 3);
            metric->setFont(font);
            metric->setAlignment(Qt::AlignCenter);
            box->addWidget(metric);
            auto* caption = new QLabel(title, panel);
            caption->setAlignment(Qt::AlignCenter);
            box->addWidget(caption);
            cards->addWidget(panel);
        };
        card(tr("Total Images"), QString::number(total),
             QStringLiteral("ClassifierStatisticsTotal"));
        card(tr("Labeled Images"), QString::number(labeled),
             QStringLiteral("ClassifierStatisticsLabeled"));
        card(tr("Unlabeled Images"), QString::number(total - labeled),
             QStringLiteral("ClassifierStatisticsUnlabeled"));
        card(tr("Completion Rate"),
             QStringLiteral("%1%").arg(total ? 100.0 * labeled / total : 0, 0,
                                       'f', 1),
             QStringLiteral("ClassifierStatisticsCompletion"));
        auto* table = new QTableWidget(counts.size(), 4, &statistics);
        table->setObjectName(
                QStringLiteral("ClassifierStatisticsDistribution"));
        table->setHorizontalHeaderLabels({tr("Label"), tr("Distribution"),
                                          tr("Count"), tr("Percentage")});
        table->setEditTriggers(QAbstractItemView::NoEditTriggers);
        table->verticalHeader()->hide();
        table->horizontalHeader()->setSectionResizeMode(
                QHeaderView::ResizeToContents);
        table->horizontalHeader()->setSectionResizeMode(1,
                                                        QHeaderView::Stretch);
        QStringList names = counts.keys();
        std::stable_sort(names.begin(), names.end(),
                         [&](const QString& a, const QString& b) {
                             return counts.value(a) > counts.value(b);
                         });
        const int maximum =
                names.isEmpty() ? 1 : std::max(1, counts.value(names.first()));
        for (int row = 0; row < names.size(); ++row) {
            const QString& name = names.at(row);
            const int count = counts.value(name);
            table->setItem(row, 0, new QTableWidgetItem(name));
            auto* bar = new QProgressBar(table);
            bar->setObjectName(QStringLiteral("ClassifierStatisticsBar"));
            bar->setRange(0, maximum);
            bar->setValue(count);
            bar->setTextVisible(false);
            table->setCellWidget(row, 1, bar);
            table->setItem(row, 2,
                           new QTableWidgetItem(QString::number(count)));
            table->setItem(
                    row, 3,
                    new QTableWidgetItem(QStringLiteral("%1%").arg(
                            labeled ? 100.0 * count / labeled : 0, 0, 'f', 1)));
        }
        layout->addWidget(table);
        statistics.exec();
    });
    connect(exportButton, &QPushButton::clicked, &dialog, [&]() {
        if (!singleLabel) {
            QMessageBox::warning(&dialog, tr("Warning"),
                                 tr("Export only supports multi-class tasks!"));
            return;
        }
        if (labels.isEmpty()) {
            QMessageBox::warning(&dialog, tr("Warning"),
                                 tr("No labels configured!"));
            return;
        }
        const QString first =
                m_files->count()
                        ? m_files->item(0)->data(Qt::UserRole).toString()
                        : m_imagePath;
        const QString output = QFileDialog::getExistingDirectory(
                &dialog, tr("Export"),
                QDir(QFileInfo(first).absolutePath())
                        .filePath(QStringLiteral("classified")));
        if (output.isEmpty()) return;
        int count = 0;
        for (int i = 0; i < m_files->count(); ++i) {
            const QString image =
                    m_files->item(i)->data(Qt::UserRole).toString();
            const QJsonObject flags = readFlags(image);
            QString category;
            for (const QString& label : labels)
                if (flags.value(label).toBool()) {
                    category = label;
                    break;
                }
            if (category.isEmpty()) continue;
            const QString directory = QDir(output).filePath(category);
            const QString relative =
                    QDir(output).relativeFilePath(QDir::cleanPath(directory));
            if (category == QStringLiteral(".") ||
                category == QStringLiteral("..") ||
                category.contains(QLatin1Char('/')) ||
                category.contains(QLatin1Char('\\')) ||
                QDir::isAbsolutePath(category) ||
                relative == QStringLiteral("..") ||
                relative.startsWith(QStringLiteral("../")) ||
                QFileInfo(directory).isSymLink()) {
                QMessageBox::warning(
                        &dialog, tr("Warning"),
                        tr("Invalid category name: %1").arg(category));
                return;
            }
            const QString destination =
                    QDir(directory).filePath(QFileInfo(image).fileName());
            // QFile::copy refuses overwrite, as the source exporter does.
            if (!QDir().mkpath(directory) ||
                (!QFileInfo::exists(destination) &&
                 !QFile::copy(image, destination))) {
                QMessageBox::warning(&dialog, tr("Export"),
                                     tr("Unable to copy %1").arg(image));
                return;
            }
            ++count;
        }
        QMessageBox::information(
                &dialog, tr("Success"),
                tr("Exported %1 images to %2").arg(count).arg(output));
    });
    auto runClassification = [&](bool batch) {
        QStringList families;
        for (const Model& model : m_models)
            if (model.task == QStringLiteral("classify") &&
                !families.contains(model.family))
                families.append(model.family);
        bool ok = false;
        const QString family =
                QInputDialog::getItem(&dialog, tr("Image classification model"),
                                      tr("Model"), families, 0, false, &ok);
        if (!ok || family.isEmpty()) return;
        m_model->setCurrentIndex(m_model->findText(family));
        if (batch) {
            runBatch();
            batchStarted = m_batchRunning;
            if (batchStarted && m_batchProgress)
                connect(m_batchProgress, &QObject::destroyed, &dialog,
                        [&]() { refresh(); });
        } else {
            runDetection();
            classificationStarted = m_inferenceRunning || m_runAfterDownload;
        }
        refresh();
    };
    connect(localImage, &QAction::triggered, &dialog,
            [&]() { runClassification(false); });
    connect(localBatch, &QAction::triggered, &dialog,
            [&]() { runClassification(true); });

    // Upstream select_batch_image_range (BatchRangeDialog): the first and last
    // image to process, defaulting to the current image and the last one.
    auto selectBatchImageRange = [&]() -> std::optional<QStringList> {
        const int count = m_files->count();
        if (count == 0) {
            QMessageBox::warning(&dialog, tr("Warning"),
                                 tr("No images loaded!"));
            return std::nullopt;
        }
        QDialog range(&dialog);
        range.setObjectName(QStringLiteral("ClassifierBatchRangeDialog"));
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
        from->setObjectName(QStringLiteral("ClassifierBatchFrom"));
        to->setObjectName(QStringLiteral("ClassifierBatchTo"));
        from->setRange(1, count);
        from->setValue(std::max(1, m_files->currentRow() + 1));
        to->setRange(from->value(), count);
        to->setValue(count);
        connect(from, QOverload<int>::of(&QSpinBox::valueChanged), to,
                &QSpinBox::setMinimum);
        fields->addWidget(new QLabel(tr("From"), &range), 0, 0);
        fields->addWidget(new QLabel(tr("To"), &range), 0, 1);
        fields->addWidget(from, 1, 0);
        fields->addWidget(to, 1, 1);
        auto* buttons = new QDialogButtonBox(&range);
        buttons->addButton(tr("Cancel"), QDialogButtonBox::RejectRole);
        buttons->addButton(tr("Run"), QDialogButtonBox::AcceptRole);
        connect(buttons, &QDialogButtonBox::accepted, &range, &QDialog::accept);
        connect(buttons, &QDialogButtonBox::rejected, &range, &QDialog::reject);
        fields->addWidget(buttons, 2, 0, 1, 2);
        layout->addLayout(fields);
        if (range.exec() != QDialog::Accepted) return std::nullopt;
        QStringList paths;
        for (int row = from->value() - 1; row < to->value(); ++row)
            paths.append(m_files->item(row)->data(Qt::UserRole).toString());
        return paths;
    };
    // Upstream OverwriteConfirmationDialog: warning text with a remembered
    // "Don't show again" choice.
    auto confirmOverwrite = [&](const char* key, const QString& text) {
        QSettings settings;
        if (settings.value(QString::fromLatin1(key), false).toBool())
            return true;
        QMessageBox box(QMessageBox::Warning, tr("AI Assistant"), text,
                        QMessageBox::Cancel | QMessageBox::Ok, &dialog);
        box.setObjectName(QStringLiteral("ClassifierOverwriteConfirmation"));
        box.button(QMessageBox::Ok)->setText(tr("Confirm"));
        auto* dontShow = new QCheckBox(tr("Don't show again"), &box);
        box.setCheckBox(dontShow);
        if (box.exec() != QMessageBox::Ok) return false;
        if (dontShow->isChecked())
            settings.setValue(QString::fromLatin1(key), true);
        return true;
    };
    auto readSidecar = [&](const QString& path, QJsonObject* object,
                           QString* error, QByteArray* bytes = nullptr) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) {
            *error = file.errorString();
            return false;
        }
        QJsonParseError parseError;
        const QByteArray content = file.readAll();
        if (bytes) *bytes = content;
        const auto parsed = QJsonDocument::fromJson(content, &parseError);
        if (parseError.error != QJsonParseError::NoError ||
            !parsed.isObject()) {
            *error = tr("Invalid annotation: %1").arg(path);
            return false;
        }
        *object = parsed.object();
        return true;
    };
    // The source classifier uses the same VLM endpoint as VQA, with a
    // configurable category prompt. Fixed-category AICore classifiers remain
    // available through the separate Local model menu.
    auto finishRemote = [&](const QString& status) {
        ++remoteOperation;
        for (ChatServiceClient* client : remoteClients) client->cancel();
        remoteActive.clear();
        remoteBusy = remoteBatch = remoteMultitask = false;
        remoteJobs.clear();
        cropDir.reset();
        remoteProgress->hide();
        setAiStatus(status);
        refresh();
    };
    // Upstream batch finish message, cancelled prefix and first five errors.
    auto remoteSummary = [&]() {
        QString message = tr("Completed: %1\nSkipped: %2\nFailed: %3")
                                  .arg(remoteSucceeded)
                                  .arg(remoteSkipped)
                                  .arg(remoteFailed);
        if (remoteCancel)
            message.prepend(tr("Processing cancelled.") +
                            QStringLiteral("\n\n"));
        if (!remoteErrors.isEmpty()) {
            const int shown = std::min<int>(remoteErrors.size(), 5);
            message += QStringLiteral("\n\n") +
                       QStringList(remoteErrors.mid(0, shown))
                               .join(QLatin1Char('\n'));
        }
        return message;
    };
    auto updateRemoteProgress = [&]() {
        if (!remoteBatch) {
            remoteProgress->setRange(0, 0);
            remoteProgress->setLabelText(remoteMultitask
                                                 ? tr("Processing objects...")
                                                 : tr("Processing images..."));
            return;
        }
        remoteProgress->setRange(0, remoteJobs.size());
        remoteProgress->setValue(remoteDone);
        remoteProgress->setLabelText(remoteMultitask
                                             ? tr("Processed %1 / %2 objects")
                                                       .arg(remoteDone)
                                                       .arg(remoteJobs.size())
                                             : tr("Processed %1 / %2 images")
                                                       .arg(remoteDone)
                                                       .arg(remoteJobs.size()));
    };
    auto countRemoteResult = [&](int index, const QString& error) {
        if (error.isEmpty())
            ++remoteSucceeded;
        else {
            ++remoteFailed;
            remoteErrors.append(QStringLiteral("%1: %2").arg(
                    QFileInfo(remoteJobs.at(index).image).fileName(), error));
        }
        ++remoteDone;
    };
    // Upstream ClassificationBatch.result: strict result validation, commit
    // of the latest sidecar, and a reviewed image returns to unchecked when a
    // flag changed. The single-image request keeps the lenient source path.
    auto applyClassification = [&](const RemoteJob& job,
                                   const QString& answer) -> QString {
        QJsonObject flags;
        if (remoteBatch) {
            if (!classifierBatchFlags(answer, labels, singleLabel, &flags))
                return tr("Failed to parse AI result");
        } else {
            QJsonObject object;
            if (!classifierParseObject(answer, &object))
                return tr("Failed to parse AI result");
            for (const QString& label : labels) {
                const QJsonValue flag = object.value(label);
                if (!flag.isUndefined() && !flag.isBool())
                    return tr("Failed to parse AI result");
                flags.insert(label, flag.toBool());
            }
        }
        if (job.image == m_imagePath) {
            if (m_sidecarBlocked)
                return tr("Invalid annotation: %1")
                        .arg(sidecarPathFor(job.image));
            m_document.insert(QStringLiteral("flags"), flags);
            m_imageFlagNames = labels;
            updateFlags();
            setDirty(true);
            return {};
        }
        // Upstream ClassificationBatch.result: a sidecar rewritten since the
        // batch was prepared belongs to a concurrent edit and is not touched.
        {
            QFile current(sidecarPathFor(job.image));
            const QByteArray bytes = current.open(QIODevice::ReadOnly)
                                             ? current.readAll()
                                             : QByteArray();
            if (bytes != remoteSidecarBytes.value(sidecarPathFor(job.image)))
                return tr("Annotation changed during processing");
        }
        QString error;
        const QByteArray bytes = commitAnnotationFlags(
                job.image, m_outputDir, flags, &error, m_exifScanEnabled);
        if (bytes.isEmpty()) return error;
        remoteSidecarBytes.insert(sidecarPathFor(job.image), bytes);
        return {};
    };
    // Upstream MultiTaskBatch.result: only schema-conforming string values are
    // accepted; other-image objects are re-read and verified before writing.
    auto applyMultitask = [&](const RemoteJob& job,
                              const QString& answer) -> QString {
        QJsonObject values;
        if (!classifierParseObject(answer, &values))
            return tr("Failed to parse AI result");
        QJsonObject accepted;
        remoteSkippedAttributes.clear();
        for (auto it = values.constBegin(); it != values.constEnd(); ++it) {
            const QJsonValue schema = job.schema.value(it.key());
            const bool valid = !schema.isUndefined() && it.value().isString() &&
                               !it.value().toString().trimmed().isEmpty() &&
                               (schema.toString() == QStringLiteral("text") ||
                                (schema.isArray() &&
                                 schema.toArray().contains(it.value())));
            if (!valid) {
                if (!it.value().isNull())
                    remoteSkippedAttributes.append(it.key());
                continue;
            }
            accepted.insert(it.key(), it.value());
        }
        if (accepted.isEmpty()) return tr("No valid attributes");
        if (job.sidecar.isEmpty()) {
            if (job.image != m_imagePath || job.shape < 0 ||
                job.shape >= m_canvas->shapes().size())
                return tr("The selected object is no longer available.");
            snapshot();
            for (auto it = accepted.constBegin(); it != accepted.constEnd();
                 ++it)
                writeAttribute(job.shape, it.key(), QString(),
                               it.value().toString(), false);
            selectedObject = job.shape;
            refreshObjects();
            return {};
        }
        QJsonObject data;
        QString error;
        QByteArray content;
        if (!readSidecar(job.sidecar, &data, &error, &content)) return error;
        if (content != remoteSidecarBytes.value(job.sidecar))
            return tr("Annotation changed during processing");
        QJsonArray shapes = data.value(QStringLiteral("shapes")).toArray();
        if (job.shape < 0 || job.shape >= shapes.size())
            return tr("Object changed during processing");
        QJsonObject item = shapes.at(job.shape).toObject();
        if (item.value(QStringLiteral("label")).toString() != job.label ||
            item.value(QStringLiteral("points")).toArray() != job.points)
            return tr("Object changed during processing");
        QJsonObject attributes =
                item.value(QStringLiteral("attributes")).toObject();
        for (auto it = accepted.constBegin(); it != accepted.constEnd(); ++it)
            attributes.insert(it.key(), it.value());
        item.insert(QStringLiteral("attributes"), attributes);
        shapes.replace(job.shape, item);
        data.insert(QStringLiteral("shapes"), shapes);
        QSaveFile file(job.sidecar);
        const QByteArray bytes = QJsonDocument(data).toJson();
        if (!QDir().mkpath(QFileInfo(job.sidecar).absolutePath()) ||
            !file.open(QIODevice::WriteOnly) ||
            file.write(bytes) != bytes.size() || !file.commit())
            return file.errorString();
        remoteSidecarBytes.insert(job.sidecar, bytes);
        return {};
    };
    std::function<void()> scheduleRemote;
    scheduleRemote = [&]() {
        if (!remoteBusy) return;
        if (remoteGeneration != m_sourceGeneration ||
            remoteSource != m_imagePath) {
            finishRemote(tr("Canceled"));
            return;
        }
        while (!remoteCancel && remoteActive.size() < remoteConcurrency &&
               remoteNext < remoteJobs.size()) {
            ChatServiceClient* client = nullptr;
            for (ChatServiceClient* candidate : remoteClients)
                if (!remoteActive.contains(candidate)) {
                    client = candidate;
                    break;
                }
            if (!client) {
                client = new ChatServiceClient(&dialog);
                remoteClients.append(client);
                connect(client, &ChatServiceClient::finished, &dialog,
                        [&, client](const QString& answer,
                                    const QString& failure) {
                            const auto it = remoteActive.find(client);
                            if (it == remoteActive.end()) return;
                            const int index = it.value();
                            remoteActive.erase(it);
                            if (!remoteBusy ||
                                remoteGeneration != m_sourceGeneration ||
                                remoteSource != m_imagePath)
                                return;
                            const auto operation = remoteOperation;
                            QString error =
                                    remoteCancel ? tr("Canceled") : failure;
                            if (error.isEmpty())
                                error = remoteMultitask
                                                ? applyMultitask(
                                                          remoteJobs.at(index),
                                                          answer)
                                                : applyClassification(
                                                          remoteJobs.at(index),
                                                          answer);
                            countRemoteResult(index, error);
                            refresh();
                            // refresh can dispatch events in modal mode.
                            if (!remoteBusy || operation != remoteOperation)
                                return;
                            scheduleRemote();
                        });
            }
            const int index = remoteNext++;
            remoteActive.insert(client, index);
            RemoteJob& job = remoteJobs[index];
            QString error;
            QString imagePath = job.image;
            if (remoteMultitask && job.crop.isEmpty()) {
                const QImage image =
                        job.sidecar.isEmpty() ? m_image : QImage(job.image);
                const QRect rect =
                        classifierCropRect(job.geometry, image.size());
                job.crop = cropDir->filePath(
                        QStringLiteral("crop-%1.jpg").arg(++cropCounter));
                if (image.isNull() || rect.isEmpty() ||
                    !image.copy(rect).save(job.crop, "JPEG"))
                    error = tr("Cannot crop the selected object.");
                imagePath = job.crop;
            }
            const QJsonArray messages =
                    error.isEmpty() ? job.request.messages(imagePath, &error)
                                    : QJsonArray();
            if (!error.isEmpty()) {
                remoteActive.remove(client);
                countRemoteResult(index, error);
                continue;
            }
            client->complete(job.request.settings, messages, false);
        }
        updateRemoteProgress();
        // QProgressDialog::setValue can dispatch events in modal mode.
        if (!remoteBusy) return;
        if (remoteActive.isEmpty() &&
            (remoteCancel || remoteNext >= remoteJobs.size())) {
            QString status;
            if (remoteBatch)
                status = remoteSummary();
            else if (remoteFailed > 0)
                status = remoteErrors.last();
            else if (remoteCancel)
                status = tr("Canceled");
            else if (remoteMultitask)
                status = remoteSkippedAttributes.isEmpty()
                                 ? QString()
                                 : tr("Skipped attributes:") +
                                           QLatin1Char(' ') +
                                           remoteSkippedAttributes.join(
                                                   QStringLiteral(", "));
            else
                status = tr("AI classification completed!");
            // Upstream finish(): select the first object after a successful
            // object batch.
            if (remoteMultitask && remoteSucceeded > 0 && !remoteCancel &&
                !m_canvas->shapes().isEmpty()) {
                selectedObject = 0;
                refreshObjects();
                preview->focusSelectedObject();
            }
            finishRemote(status);
        }
    };
    auto startRemote = [&](QVector<RemoteJob>&& jobs, int concurrency,
                           bool batch, bool objects) {
        remoteConcurrency = qBound(1, concurrency, 8);
        remoteJobs = std::move(jobs);
        remoteSource = m_imagePath;
        remoteGeneration = m_sourceGeneration;
        remoteNext = remoteDone = remoteSucceeded = 0;
        remoteCancel = false;
        ++remoteOperation;
        remoteBusy = true;
        remoteBatch = batch;
        remoteMultitask = objects;
        remoteProgress->reset();
        updateRemoteProgress();
        remoteProgress->show();
        refresh();
        scheduleRemote();
    };
    connect(remoteProgress, &QProgressDialog::canceled, &dialog, [&]() {
        remoteCancel = true;
        finishRemote(remoteBatch ? remoteSummary() : tr("Canceled"));
    });
    connect(this, &AnnotationWindow::annotationSourceChanged, &dialog, [&]() {
        if (remoteBusy)
            finishRemote(tr("Canceled"));
        else
            refresh();
        if (multitask) refreshObjects();
    });
    // Upstream auto_run_batch: image range, model/prompt/concurrency dialog,
    // then the overwrite confirmation before the concurrent batch starts.
    auto runRemote = [&](bool batch) {
        if (busy()) return;
        if (labels.isEmpty() || m_imagePath.isEmpty() || m_sidecarBlocked) {
            setAiStatus(labels.isEmpty() ? tr("Please configure labels first!")
                                         : tr("No image loaded!"));
            return;
        }
        QStringList files;
        if (batch) {
            const auto range = selectBatchImageRange();
            if (!range) return;
            files = *range;
        } else
            files.append(m_imagePath);
        AnnotationChatRequest request;
        int concurrency = 1;
        if (!configureAnnotationChatRequest(
                    &dialog, tr("AI Assistant"),
                    annotationClassifierPrompt(labels, singleLabel), &request,
                    batch ? &concurrency : nullptr))
            return;
        if (batch &&
            !confirmOverwrite(
                    kOverwriteClassification,
                    tr("AI results will overwrite existing classification "
                       "values for images in the selected range.")))
            return;
        QVector<RemoteJob> jobs;
        remoteSkipped = remoteFailed = 0;
        remoteErrors.clear();
        remoteSidecarBytes.clear();
        for (const QString& image : files) {
            RemoteJob job;
            job.image = image;
            job.request = request;
            const QString sidecar = sidecarPathFor(image);
            QFile file(sidecar);
            if (file.open(QIODevice::ReadOnly))
                remoteSidecarBytes.insert(sidecar, file.readAll());
            jobs.append(job);
        }
        startRemote(std::move(jobs), concurrency, batch, false);
    };
    // Upstream MultiTaskBatch.prepare: every object with a schema in the range
    // is queued; images without a sidecar and objects without attributes are
    // skipped. The current image is read from the canvas.
    auto startMultitaskBatch = [&](bool allImages) {
        if (busy()) return;
        QStringList paths;
        if (allImages) {
            const auto range = selectBatchImageRange();
            if (!range) return;
            paths = *range;
        } else if (!m_imagePath.isEmpty())
            paths.append(m_imagePath);
        paths.removeAll(QString());
        if (paths.isEmpty()) {
            QMessageBox::warning(&dialog, tr("Warning"),
                                 tr("No images loaded!"));
            return;
        }
        AnnotationChatRequest request;
        int concurrency = 2;
        if (!configureAnnotationChatRequest(&dialog, tr("AI Assistant"),
                                            QString::fromUtf8(kMultitaskPrompt),
                                            &request, &concurrency))
            return;
        if (!confirmOverwrite(
                    kOverwriteMultitaskBatch,
                    tr("AI results will overwrite existing attribute values "
                       "for all objects in the selected range.")))
            return;
        cropDir = std::make_unique<QTemporaryDir>();
        cropCounter = 0;
        remoteSkipped = remoteFailed = 0;
        remoteErrors.clear();
        remoteSidecarBytes.clear();
        QVector<RemoteJob> jobs;
        auto enqueue = [&](const QString& image, const QString& sidecar,
                           const AnnotationShape& geometry, int index,
                           const QJsonArray& points,
                           const QJsonObject& schema) {
            RemoteJob job;
            job.image = image;
            job.sidecar = sidecar;
            job.geometry = geometry;
            job.shape = index;
            job.label = geometry.label;
            job.points = points;
            job.schema = schema;
            job.request = request;
            job.request.prompt = classifierObjectPrompt(
                    request.prompt, geometry.label,
                    QString::fromUtf8(QJsonDocument(schema).toJson(
                            QJsonDocument::Compact)));
            jobs.append(job);
        };
        for (const QString& image : paths) {
            if (image == m_imagePath) {
                const QVector<AnnotationShape>& shapes = m_canvas->shapes();
                for (int i = 0; i < shapes.size(); ++i) {
                    const QJsonObject schema = classifierSchema(
                            m_attributes.value(shapes.at(i).label),
                            m_attributeWidgetTypes.value(shapes.at(i).label));
                    if (schema.isEmpty())
                        ++remoteSkipped;
                    else
                        enqueue(image, QString(), shapes.at(i), i, QJsonArray(),
                                schema);
                }
                continue;
            }
            const QString sidecar = sidecarPathFor(image);
            if (!QFileInfo::exists(sidecar)) {
                ++remoteSkipped;
                continue;
            }
            QJsonObject data;
            QString error;
            QByteArray bytes;
            if (!readSidecar(sidecar, &data, &error, &bytes)) {
                ++remoteFailed;
                remoteErrors.append(QStringLiteral("%1: %2").arg(
                        QFileInfo(image).fileName(), error));
                continue;
            }
            remoteSidecarBytes.insert(sidecar, bytes);
            const QJsonArray shapes =
                    data.value(QStringLiteral("shapes")).toArray();
            for (int i = 0; i < shapes.size(); ++i) {
                const QJsonObject item = shapes.at(i).toObject();
                const AnnotationShape geometry =
                        AnnotationShape::fromJson(item);
                const QJsonObject schema = classifierSchema(
                        m_attributes.value(geometry.label),
                        m_attributeWidgetTypes.value(geometry.label));
                if (schema.isEmpty())
                    ++remoteSkipped;
                else
                    enqueue(image, sidecar, geometry, i,
                            item.value(QStringLiteral("points")).toArray(),
                            schema);
            }
        }
        startRemote(std::move(jobs), concurrency, true, true);
    };
    // Upstream ai_multitask_current: "All objects" batches the current image;
    // a selected object gets its own crop request.
    auto aiMultitaskCurrent = [&]() {
        if (busy()) return;
        if (selectedObject < 0) {
            startMultitaskBatch(false);
            return;
        }
        if (m_imagePath.isEmpty()) return;
        const AnnotationShape& shape = m_canvas->shapes().at(selectedObject);
        const QJsonObject schema =
                classifierSchema(m_attributes.value(shape.label),
                                 m_attributeWidgetTypes.value(shape.label));
        if (schema.isEmpty()) {
            QMessageBox::information(&dialog, tr("AI Assistant"),
                                     tr("No supported attributes available."));
            return;
        }
        const QRect rect = classifierCropRect(shape, m_image.size());
        AnnotationChatRequest request;
        if (!configureAnnotationChatRequest(
                    &dialog, tr("AI Assistant"),
                    classifierObjectPrompt(
                            QString::fromUtf8(kMultitaskPrompt), shape.label,
                            QString::fromUtf8(QJsonDocument(schema).toJson(
                                    QJsonDocument::Compact))),
                    &request))
            return;
        if (!confirmOverwrite(
                    kOverwriteMultitaskSingle,
                    tr("AI results will overwrite existing values for the "
                       "selected object's attributes.")))
            return;
        cropDir = std::make_unique<QTemporaryDir>();
        cropCounter = 0;
        RemoteJob job;
        job.image = m_imagePath;
        job.shape = selectedObject;
        job.geometry = shape;
        job.label = shape.label;
        job.schema = schema;
        job.request = request;
        job.crop = cropDir->filePath(QStringLiteral("crop-1.jpg"));
        if (m_image.isNull() || rect.isEmpty() ||
            !m_image.copy(rect).save(job.crop, "JPEG")) {
            cropDir.reset();
            QMessageBox::warning(&dialog, tr("Error"),
                                 tr("Cannot crop the selected object."));
            return;
        }
        cropCounter = 1;
        remoteSkipped = remoteFailed = 0;
        remoteErrors.clear();
        remoteSidecarBytes.clear();
        QVector<RemoteJob> jobs;
        jobs.append(job);
        startRemote(std::move(jobs), 1, false, true);
    };
    connect(ai, &QPushButton::clicked, &dialog, [&]() { runRemote(false); });
    connect(autoRun, &QPushButton::clicked, &dialog, [&]() {
        if (multitask)
            startMultitaskBatch(true);
        else
            runRemote(true);
    });
    connect(objectAi, &QPushButton::clicked, &dialog, aiMultitaskCurrent);
    connect(m_downloader, &ecvModelDownloader::finished, &dialog,
            [&](bool, const QString&) { refresh(); });
    connect(m_worker, &AnnotationWorker::finished, &dialog,
            [&](const AnnotationInference& result) {
                if ((classificationStarted || batchStarted) &&
                    result.hasFlags && result.imagePath == m_imagePath &&
                    result.generation == m_generation &&
                    result.error.isEmpty()) {
                    m_document.insert(QStringLiteral("flags"), result.flags);
                    labels = result.flags.keys();
                    setDirty(true);
                    m_imageFlagNames = labels;
                    updateFlags();
                    rebuild();
                }
                refresh();
            });
    const auto registerCommand =
            [&](const QString& id, const QString& label,
                const QString& category, const QKeySequence& key,
                Qt::ShortcutContext context,
                const std::function<void()>& handler) -> QAction* {
        auto* action = new QAction(label, &dialog);
        action->setObjectName(QStringLiteral("AnnotationClassifier_") + id);
        action->setShortcut(key);
        action->setShortcutContext(context);
        dialog.addAction(action);
        connect(action, &QAction::triggered, &dialog, handler);
        ecvKeySequences::instance().registerPluginCommand(
                QStringLiteral("cvcorp.cloudviewer.plugin.qAnyLabeling"),
                "annotation/classifier/" + id, action,
                tr("Annotation / Classifier / ") + category,
                tr("X-AnyLabeling Annotation"));
        return action;
    };
    // Upstream set_multitask_mode: classification shortcuts are disabled in
    // MultiTask mode, where Shift+A / Shift+D step through the objects.
    classificationCommands.append(registerCommand(
            "previous-file", tr("Previous classifier image"), tr("Navigation"),
            QKeySequence("A"), Qt::WidgetWithChildrenShortcut,
            [&]() { activate(m_files->currentRow() - 1); }));
    classificationCommands.append(registerCommand(
            "next-file", tr("Next classifier image"), tr("Navigation"),
            QKeySequence("D"), Qt::WidgetWithChildrenShortcut,
            [&]() { activate(m_files->currentRow() + 1); }));
    classificationCommands.append(registerCommand(
            "previous-unlabeled", tr("Previous unlabeled image"),
            tr("Navigation / Unlabeled"), QKeySequence("Ctrl+A"),
            Qt::WidgetWithChildrenShortcut, [&]() { unlabeled(-1); }));
    classificationCommands.append(registerCommand(
            "next-unlabeled", tr("Next unlabeled image"),
            tr("Navigation / Unlabeled"), QKeySequence("Ctrl+D"),
            Qt::WidgetWithChildrenShortcut, [&]() { unlabeled(1); }));
    for (int digit = 0; digit < 10; ++digit) {
        classificationCommands.append(registerCommand(
                QStringLiteral("category-slot-%1").arg(digit),
                tr("Toggle classifier category slot %1").arg(digit),
                tr("Categories / Slots"), QKeySequence(Qt::Key_0 + digit),
                Qt::WidgetWithChildrenShortcut, [&, digit]() {
                    if (digit < boxes.size() && boxes[digit]->isEnabled())
                        boxes[digit]->toggle();
                }));
    }
    objectCommands.append(registerCommand(
            "previous-object", tr("Previous object"), tr("Objects"),
            QKeySequence(Qt::SHIFT | Qt::Key_A), Qt::WidgetWithChildrenShortcut,
            [&]() { stepObject(-1); }));
    objectCommands.append(registerCommand(
            "next-object", tr("Next object"), tr("Objects"),
            QKeySequence(Qt::SHIFT | Qt::Key_D), Qt::WidgetWithChildrenShortcut,
            [&]() { stepObject(1); }));
    objectCommands.append(registerCommand(
            "fit-window", fitWindowText, tr("Objects"),
            configSequence(QStringLiteral("fit_window")),
            Qt::WidgetWithChildrenShortcut, [&]() { resetPreviewFit(false); }));
    objectCommands.append(registerCommand(
            "fit-width", fitWidthText, tr("Objects"),
            configSequence(QStringLiteral("fit_width")),
            Qt::WidgetWithChildrenShortcut, [&]() { resetPreviewFit(true); }));

    rebuild();
    refresh();
    dialog.exec();
    for (ChatServiceClient* client : remoteClients) client->cancel();
    if (batchStarted && m_batchRunning)
        cancelBatch();
    else if (classificationStarted) {
        m_runAfterDownload = false;
        if (m_downloader->isBusy()) m_downloader->cancel();
        if (m_inferenceRunning) ++m_generation;
    }
}
