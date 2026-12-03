// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PointCloudCameraPanel.h"

#include <QApplication>
#include <QButtonGroup>
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QGraphicsItem>
#include <QGraphicsScene>
#include <QGraphicsView>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHideEvent>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QPixmap>
#include <QPolygonF>
#include <QPushButton>
#include <QRadioButton>
#include <QResizeEvent>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QSlider>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <QWidgetAction>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "PointCloudIcons.h"
#include "QtCompat.h"

namespace {
// Separate from the application's other plugins, using the same source keys
// within qAnyLabeling's settings namespace.
const QString cameraSettings =
        QStringLiteral("qAnyLabeling/pointcloud/camera_overlay/");

// upstream utils/theme.py: the roles the camera widgets use, resolved from
// the active palette the same way the video classifier widgets do.
struct CameraTheme {
    QString text;
    QString textSecondary;
    QString background;
    QString backgroundSecondary;
    QString surface;
    QString surfaceHover;
    QString surfacePressed;
    QString border;
    QString borderLight;
    QString highlight;
    QString selection;
    QString scrollbar;
    QString scrollbarHover;
};

CameraTheme cameraTheme() {
    const bool dark =
            QApplication::palette().color(QPalette::Window).lightness() < 128;
    return dark ? CameraTheme{"#f5f5f7", "#aeaeb2", "#1c1c1e", "#2c2c2e",
                              "#2c2c2e", "#3a3a3c", "#48484a", "#3a3a3c",
                              "#48484a", "#409CFF", "#0A84FF", "#48484a",
                              "#636366"}
                : CameraTheme{"#1d1d1f", "#86868b", "#ffffff", "#F9F9F9",
                              "#f5f5f7", "#e5e5e5", "#d5d5d5", "#E5E5E5",
                              "#d2d2d7", "#60A5FA", "#0071e3", "#c1c1c1",
                              "#a8a8a8"};
}

class ProjectionSettingsMenu final : public QMenu {
public:
    explicit ProjectionSettingsMenu(QWidget* parent) : QMenu(parent) {
        setWindowFlag(Qt::FramelessWindowHint);
        setAttribute(Qt::WA_TranslucentBackground);
        const CameraTheme theme = cameraTheme();
        setStyleSheet(
                QStringLiteral(
                        "QMenu { background: transparent; border: none; "
                        "padding: 4px; } "
                        "QLabel, QRadioButton { color: %1; background: "
                        "transparent; } "
                        "QRadioButton { spacing: 6px; } "
                        "QRadioButton::indicator { width: 14px; height: 14px; "
                        "border: 1px solid %2; border-radius: 8px; background: "
                        "%3; } "
                        "QRadioButton::indicator:checked { border-color: %4; "
                        "background: qradialgradient(cx:0.5, cy:0.5, "
                        "radius:0.5, "
                        "fx:0.5, fy:0.5, stop:0 %4, stop:0.5 %4, "
                        "stop:0.6 %3, stop:1 %3); } "
                        "QRadioButton::indicator:hover { border-color: %4; }"
                        "QToolButton { background: transparent; border: none; "
                        "padding: 0; border-radius: 5px; }"
                        "QToolButton:hover { background: %5; }"
                        "QToolButton:pressed { background: %6; }")
                        .arg(theme.text, theme.textSecondary, theme.surface,
                             theme.selection, theme.surfaceHover,
                             theme.selection));
    }

protected:
    void paintEvent(QPaintEvent*) override {
        const CameraTheme theme = cameraTheme();
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(QPen(QColor(theme.border), 1));
        painter.setBrush(QColor(theme.surface));
        painter.drawRoundedRect(QRectF(rect()).adjusted(.5, .5, -.5, -.5), 12,
                                12);
    }
};

class CameraImageItem final : public QGraphicsItem {
public:
    std::function<void(QPainter*)> draw;
    QPixmap pixmap;
    QRectF boundingRect() const override { return bounds; }
    void setSize(const QSize& size) {
        prepareGeometryChange();
        bounds = QRectF(QPointF(), size);
        update();
    }
    void setPixmap(const QPixmap& value) {
        prepareGeometryChange();
        pixmap = value;
        bounds = QRectF(pixmap.rect());
        update();
    }
    void paint(QPainter* painter,
               const QStyleOptionGraphicsItem*,
               QWidget*) override {
        if (draw)
            draw(painter);
        else
            painter->drawPixmap(0, 0, pixmap);
    }

private:
    QRectF bounds;
};

// Same QGraphicsView contract as upstream CameraView: hand drag,
// cursor-anchored 1.2x zoom, absolute scale bounds, double-click fit and, with
// zoom disabled, a wheel-driven camera stepper.
class CameraImageView final : public QGraphicsView {
public:
    explicit CameraImageView(QWidget* parent) : QGraphicsView(parent) {
        setScene(new QGraphicsScene(this));
        setObjectName(QStringLiteral("PointCloudCameraView"));
        setFrameShape(QFrame::NoFrame);
        setBackgroundBrush(Qt::NoBrush);
        viewport()->setAutoFillBackground(false);
        setDragMode(QGraphicsView::ScrollHandDrag);
        setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
        setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        imageItem = new CameraImageItem;
        scene()->addItem(imageItem);
        message = new QLabel(viewport());
        message->setObjectName(QStringLiteral("PointCloudCameraMessage"));
        message->setAlignment(Qt::AlignCenter);
        message->setWordWrap(true);
        message->setTextFormat(Qt::PlainText);
        message->setAttribute(Qt::WA_TransparentForMouseEvents);
        message->setStyleSheet(QStringLiteral(
                "background: transparent; color: #cbd2df; border: none;"));
        message->hide();
        for (int index = 0; index < 2; ++index) {
            auto* button = new QToolButton(viewport());
            button->setObjectName(index ? "PointCloudCameraNavigateNext"
                                        : "PointCloudCameraNavigatePrevious");
            const QString title = QCoreApplication::translate(
                    "PointCloudCameraPanel",
                    index ? "Next camera" : "Previous camera");
            button->setToolTip(title);
            button->setAccessibleName(title);
            button->setFocusPolicy(Qt::NoFocus);
            button->setCursor(Qt::PointingHandCursor);
            button->setFixedSize(32, 32);
            button->setIconSize(QSize(20, 20));
            button->setIcon(
                    pointCloudIcon(index ? QStringLiteral("camera-right")
                                         : QStringLiteral("camera-left"),
                                   QColor(QStringLiteral("#e1e5ec")),
                                   QColor(QStringLiteral("#e1e5ec"))));
            button->setStyleSheet(QStringLiteral(
                    "QToolButton { background: rgba(32, 35, 42, 90); "
                    "border: none; border-radius: 16px; padding: 0; } "
                    "QToolButton:hover { background: rgba(90, 97, 110, 160); "
                    "}"));
            connect(button, &QToolButton::clicked, this, [this, index] {
                if (navigate) navigate(index ? 1 : -1);
            });
            button->hide();
            navigation.push_back(button);
        }
    }
    // camera_step
    std::function<void(int)> navigate;
    CameraImageItem* imageItem = nullptr;
    QLabel* message = nullptr;
    bool allowZoom = true;
    void setCameraCount(int count) {
        cameraCount = count;
        wheelDistance = 0;
        setToolTip(count > 1 && allowZoom
                           ? QCoreApplication::translate(
                                     "PointCloudCameraPanel",
                                     "Wheel: zoom · Arrows: switch camera")
                           : QString());
        updateNavigation();
    }
    void fitImage() {
        fitted = true;
        if (!sceneRect().isEmpty()) fitInView(sceneRect(), Qt::KeepAspectRatio);
    }

protected:
    bool event(QEvent* event) override {
        if (event->type() == QEvent::Enter || event->type() == QEvent::Leave) {
            hovered = event->type() == QEvent::Enter;
            updateNavigation();
        }
        return QGraphicsView::event(event);
    }
    void wheelEvent(QWheelEvent* event) override {
        if (cameraCount > 1 && !allowZoom) {
            const int delta = event->angleDelta().y();
            wheelDistance += delta ? delta : event->pixelDelta().y() * 3;
            if (qAbs(wheelDistance) >= 120) {
                if (navigate) navigate(wheelDistance > 0 ? -1 : 1);
                wheelDistance = 0;
            }
            event->accept();
            return;
        }
        if (!allowZoom || !event->angleDelta().y()) {
            event->accept();
            return;
        }
        const double factor = event->angleDelta().y() > 0 ? 1.2 : 1.0 / 1.2;
        const double next = transform().m11() * factor;
        if (next >= 0.02 && next <= 32.0) {
            fitted = false;
            scale(factor, factor);
        }
        event->accept();
    }
    void mouseDoubleClickEvent(QMouseEvent* event) override {
        fitImage();
        event->accept();
    }
    void resizeEvent(QResizeEvent* event) override {
        QGraphicsView::resizeEvent(event);
        if (fitted) fitImage();
        updateNavigation();
    }

private:
    void updateNavigation() {
        message->setGeometry(viewport()->rect().adjusted(42, 4, -42, -4));
        for (int index = 0; index < navigation.size(); ++index) {
            auto* button = navigation[index];
            button->move(
                    index ? viewport()->width() - button->width() - 8 : 8,
                    std::max(0, (viewport()->height() - button->height()) / 2));
            button->setVisible(hovered && cameraCount > 1);
            button->raise();
        }
    }
    QVector<QToolButton*> navigation;
    int cameraCount = 0;
    int wheelDistance = 0;
    bool hovered = false;
    bool fitted = true;
};

class CameraResizeHandle final : public QWidget {
public:
    explicit CameraResizeHandle(PointCloudCameraPanel* panel)
        : QWidget(panel), panel(panel) {
        setObjectName(QStringLiteral("PointCloudCameraResizeHandle"));
        setFixedSize(16, 16);
        setCursor(Qt::SizeBDiagCursor);
        setToolTip(QCoreApplication::translate("PointCloudCameraPanel",
                                               "Drag to resize camera image"));
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(QPen(QColor(203, 210, 223, 150), 1.2));
        for (int offset : {0, 4})
            painter.drawLine(3, 6 + offset, 10 - offset, 13);
    }
    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() != Qt::LeftButton) return;
        dragging = true;
        origin = qtCompatMouseEventGlobalPosInt(event);
        originalSize = panel->size();
        event->accept();
    }
    void mouseMoveEvent(QMouseEvent* event) override {
        if (!dragging) return;
        if (!(event->buttons() & Qt::LeftButton)) {
            dragging = false;
            return;
        }
        const QPoint delta = qtCompatMouseEventGlobalPosInt(event) - origin;
        panel->resizeImageRegion(QSize(originalSize.width() - delta.x(),
                                       originalSize.height() + delta.y()));
        event->accept();
    }
    void mouseReleaseEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton) {
            dragging = false;
            event->accept();
        }
    }

private:
    PointCloudCameraPanel* panel;
    QPoint origin;
    QSize originalSize;
    bool dragging = false;
};

// upstream utils/style.py get_dialog_style, limited to the widget types this
// dialog contains.
QString cameraDialogStyle(const CameraTheme& t) {
    // QString, not the deduced QStringBuilder: it would reference temporaries
    // of this expression after the return.
    const auto rule = [](const QString& selector,
                         const QString& body) -> QString {
        return selector + QStringLiteral(" { ") + body + QStringLiteral(" }\n");
    };
    QString css;
    css += rule(QStringLiteral("QDialog"),
                QStringLiteral("background-color: %1; color: %2")
                        .arg(t.background, t.text));
    css += rule(QStringLiteral("QLabel"),
                QStringLiteral("background-color: transparent; color: %1")
                        .arg(t.text));
    css += rule(
            QStringLiteral("QLineEdit"),
            QStringLiteral("background-color: %1; color: %2; border: 1px "
                           "solid %3; border-radius: 6px; padding: 4px 8px; "
                           "height: 28px; selection-background-color: %4")
                    .arg(t.backgroundSecondary, t.text, t.border, t.selection));
    css += rule(QStringLiteral("QLineEdit:hover"),
                QStringLiteral("border-color: %1").arg(t.borderLight));
    css += rule(QStringLiteral("QLineEdit:focus"),
                QStringLiteral("border: 2px solid %1").arg(t.highlight));
    css += rule(
            QStringLiteral("QPushButton"),
            QStringLiteral("background-color: %1; color: %2; border: 1px "
                           "solid %3; border-radius: 8px; font-weight: 500; "
                           "min-width: 100px; height: 36px; padding: 0 12px")
                    .arg(t.surface, t.text, t.borderLight));
    css += rule(QStringLiteral("QPushButton:hover"),
                QStringLiteral("background-color: %1").arg(t.surfaceHover));
    css += rule(QStringLiteral("QPushButton:pressed"),
                QStringLiteral("background-color: %1").arg(t.surfacePressed));
    css += rule(QStringLiteral("QPushButton:disabled"),
                QStringLiteral("color: %1; border-color: %2")
                        .arg(t.textSecondary, t.border));
    css += rule(QStringLiteral("QScrollBar:vertical"),
                QStringLiteral("background-color: %1; width: 8px; margin: 0")
                        .arg(t.backgroundSecondary));
    css += rule(QStringLiteral("QScrollBar::handle:vertical"),
                QStringLiteral("background-color: %1; border-radius: 4px; "
                               "min-height: 20px")
                        .arg(t.scrollbar));
    css += rule(QStringLiteral("QScrollBar::handle:vertical:hover"),
                QStringLiteral("background-color: %1").arg(t.scrollbarHover));
    css += rule(QStringLiteral("QScrollBar::add-line:vertical, "
                               "QScrollBar::sub-line:vertical"),
                QStringLiteral("height: 0"));
    css += rule(QStringLiteral("QScrollBar:horizontal"),
                QStringLiteral("background-color: %1; height: 8px; margin: 0")
                        .arg(t.backgroundSecondary));
    css += rule(QStringLiteral("QScrollBar::handle:horizontal"),
                QStringLiteral("background-color: %1; border-radius: 4px; "
                               "min-width: 20px")
                        .arg(t.scrollbar));
    css += rule(QStringLiteral("QScrollBar::handle:horizontal:hover"),
                QStringLiteral("background-color: %1").arg(t.scrollbarHover));
    css += rule(QStringLiteral("QScrollBar::add-line:horizontal, "
                               "QScrollBar::sub-line:horizontal"),
                QStringLiteral("width: 0"));
    css += rule(QStringLiteral("QScrollBar::add-page, QScrollBar::sub-page"),
                QStringLiteral("background: transparent"));
    css += rule(QStringLiteral("QAbstractScrollArea::corner"),
                QStringLiteral("background-color: %1; border: none")
                        .arg(t.backgroundSecondary));
    return css;
}
}  // namespace

// pathlib.Path.name / .parent: trailing separators are insignificant.
QString pathName(const QString& path) {
    if (path.isEmpty() || path == QStringLiteral("/") ||
        path == QStringLiteral("."))
        return QString();
    const int slash = path.lastIndexOf(QLatin1Char('/'));
    return slash < 0 ? path : path.mid(slash + 1);
}

QString pathParent(const QString& path) {
    if (path.isEmpty() || path == QStringLiteral("/")) return path;
    const int slash = path.lastIndexOf(QLatin1Char('/'));
    if (slash < 0) return QStringLiteral(".");
    return slash == 0 ? QStringLiteral("/") : path.left(slash);
}

// camera_name: a "data" directory is named after its parent directory.
QString cameraName(const QString& directory) {
    QString path = QDir::fromNativeSeparators(directory);
    while (path.size() > 1 && path.endsWith(QLatin1Char('/'))) path.chop(1);
    const QString name = pathName(path);
    const QString titled =
            name == QStringLiteral("data") ? pathName(pathParent(path)) : name;
    return titled.isEmpty() ? path : titled;
}

// upstream _CameraSourceFields: one camera with its image directory and
// optional calibration, titled by the directory name.
class PointCloudCameraSourceFields final : public QWidget {
public:
    PointCloudCameraSourceFields(const QString& title,
                                 const PointCloudCameraSource* source,
                                 PointCloudCameraConfigurationDialog* dialog)
        : QWidget(dialog), emptyTitle(title) {
        auto* form = new QGridLayout(this);
        form->setContentsMargins(0, 0, 0, 0);
        form->setHorizontalSpacing(10);
        form->setVerticalSpacing(8);
        form->setColumnStretch(0, 1);
        heading = new QLabel(title, this);
        heading->setTextFormat(Qt::PlainText);
        heading->setObjectName(QStringLiteral("PointCloudCameraTitle"));
        heading->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
        form->addWidget(heading, 0, 0);
        const CameraTheme theme = cameraTheme();
        auto* removeButton = new QToolButton(this);
        removeButton->setObjectName(QStringLiteral("PointCloudCameraRemove"));
        removeButton->setIcon(
                pointCloudSvgIcon(QStringLiteral("trash"), QColor(theme.text)));
        removeButton->setIconSize(QSize(16, 16));
        removeButton->setFixedSize(24, 24);
        const QString removeTitle = QCoreApplication::translate(
                "PointCloudCameraConfigurationDialog", "Remove camera");
        removeButton->setToolTip(removeTitle);
        removeButton->setAccessibleName(removeTitle);
        removeButton->setStyleSheet(
                QStringLiteral(
                        "QToolButton { background-color: transparent; "
                        "border: 1px solid transparent; min-width: 16px; "
                        "min-height: 16px; padding: 3px; border-radius: "
                        "4px; } "
                        "QToolButton:hover:enabled { background-color: "
                        "%1; border-color: %2; } "
                        "QToolButton:pressed:enabled { "
                        "background-color: %3; border-color: %2; }")
                        .arg(theme.surfaceHover, theme.border,
                             theme.surfacePressed));
        // upstream on_remove: the dialog owns the row removal.
        connect(removeButton, &QToolButton::clicked, this, [this] {
            if (removeRequested) removeRequested();
        });
        form->addWidget(removeButton, 0, 1, Qt::AlignRight);
        directoryInput =
                new QLineEdit(source ? source->directory : QString(), this);
        directoryInput->setObjectName(
                QStringLiteral("PointCloudCameraDirectory"));
        calibrationInput = new QLineEdit(
                source ? source->calibrationPath : QString(), this);
        calibrationInput->setObjectName(
                QStringLiteral("PointCloudCameraCalibration"));
        struct Field {
            QLineEdit* input;
            const char* title;
            bool calibration;
        };
        int row = 1;
        for (const Field& field :
             {Field{directoryInput, "Image directory", false},
              Field{calibrationInput, "Calibration JSON (optional)", true}}) {
            const QString title = QCoreApplication::translate(
                    "PointCloudCameraConfigurationDialog", field.title);
            field.input->setPlaceholderText(title);
            field.input->setAccessibleName(title);
            field.input->setMinimumHeight(32);
            auto* button = new QPushButton(
                    QCoreApplication::translate(
                            "PointCloudCameraConfigurationDialog", "Browse…"),
                    this);
            button->setAutoDefault(false);
            button->setMinimumHeight(32);
            connect(button, &QPushButton::clicked, this,
                    [this, field] { browse(field.calibration); });
            form->addWidget(field.input, row, 0);
            form->addWidget(button, row++, 1);
        }
        connect(directoryInput, &QLineEdit::textChanged, this,
                &PointCloudCameraSourceFields::directoryEdited);
        directoryEdited();
    }

    QLabel* heading = nullptr;
    QLineEdit* directoryInput = nullptr;
    QLineEdit* calibrationInput = nullptr;
    QString emptyTitle;
    std::function<void()> directoryChanged;
    std::function<void()> removeRequested;

    void directoryEdited() {
        const QString directory = directoryInput->text().trimmed();
        heading->setText(!directory.isEmpty()
                                 ? cameraName(directory) + QStringLiteral(":")
                                 : emptyTitle);
        heading->setToolTip(directory);
        if (directoryChanged) directoryChanged();
    }

private:
    void browse(bool calibration) {
        QLineEdit* field = calibration ? calibrationInput : directoryInput;
        const QString selected =
                calibration
                        ? QFileDialog::getOpenFileName(
                                  this, field->placeholderText(), field->text(),
                                  QCoreApplication::translate(
                                          "PointCloudCameraConfigurationDialog",
                                          "JSON files (*.json)"),
                                  nullptr,
                                  QFileDialog::DontUseNativeDialog |
                                          QFileDialog::
                                                  DontUseCustomDirectoryIcons)
                        : QFileDialog::getExistingDirectory(
                                  this, field->placeholderText(), field->text(),
                                  QFileDialog::DontUseNativeDialog |
                                          QFileDialog::
                                                  DontUseCustomDirectoryIcons);
        if (!selected.isEmpty()) field->setText(selected);
    }
};

PointCloudCameraConfigurationDialog::PointCloudCameraConfigurationDialog(
        QWidget* parent,
        const QVector<PointCloudCameraSource>& sources,
        bool embedded)
    : QDialog(parent), m_embedded(embedded) {
    setObjectName(QStringLiteral("PointCloudCameraConfigurationDialog"));
    if (m_embedded) setWindowFlags(Qt::Widget);
    setWindowTitle(tr("Camera image"));
    setStyleSheet(cameraDialogStyle(cameraTheme()) +
                  QStringLiteral(
                          "QLabel#PointCloudCameraTitle { font-weight: 600; } "
                          "QScrollArea#PointCloudCameraSources { border: none; "
                          "background: transparent; }"));
    setMinimumWidth(540);
    m_previewTimer = new QTimer(this);
    m_previewTimer->setSingleShot(true);
    m_previewTimer->setInterval(180);
    connect(m_previewTimer, &QTimer::timeout, this,
            &PointCloudCameraConfigurationDialog::refreshPreviews);
    auto* layout = new QGridLayout(this);
    layout->setContentsMargins(20, 20, 20, 16);
    layout->setHorizontalSpacing(0);
    layout->setVerticalSpacing(12);
    layout->setColumnStretch(0, 1);
    layout->setRowStretch(3, 1);
    m_scroll = new QScrollArea(this);
    m_scroll->setObjectName(QStringLiteral("PointCloudCameraSources"));
    m_scroll->setWidgetResizable(true);
    m_scroll->setMinimumHeight(96);
    m_scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto* sourcesWidget = new QWidget;
    m_sourcesLayout = new QVBoxLayout(sourcesWidget);
    m_sourcesLayout->setContentsMargins(0, 0, 8, 0);
    m_sourcesLayout->setSpacing(16);
    m_sourcesLayout->setSizeConstraint(QLayout::SetMinimumSize);
    m_sourcesLayout->setAlignment(Qt::AlignTop);
    m_scroll->setWidget(sourcesWidget);
    sourcesWidget->setAutoFillBackground(false);
    layout->addWidget(m_scroll, 0, 0, 1, 2);
    m_scroll->ensurePolished();
    // Keep the fields clear of the vertical scrollbar whether or not it is
    // currently shown.
    m_scrollbarGutter = m_scroll->verticalScrollBar()->sizeHint().width() + 4;
    layout->setColumnMinimumWidth(1, m_scrollbarGutter);
    layout->setContentsMargins(20, 20, std::max(0, 20 - m_scrollbarGutter), 16);
    m_scroll->viewport()->installEventFilter(this);
    m_error = new QLabel(this);
    m_error->setObjectName(
            QStringLiteral("PointCloudCameraConfigurationError"));
    m_error->setWordWrap(true);
    m_error->setTextFormat(Qt::PlainText);
    m_error->hide();
    layout->addWidget(m_error, 1, 0);
    auto* addButton = new QPushButton(tr("Add camera"), this);
    addButton->setObjectName(QStringLiteral("PointCloudCameraAdd"));
    addButton->setAutoDefault(false);
    connect(addButton, &QPushButton::clicked, this,
            [this] { addCamera(nullptr); });
    m_addButton = addButton;
    auto* buttons = new QHBoxLayout;
    buttons->setSpacing(10);
    buttons->addWidget(addButton);
    buttons->addStretch();
    // Embedded in the Create task wizard: the wizard owns the buttons.
    if (!m_embedded) {
        auto* cancelButton = new QPushButton(tr("Cancel"), this);
        cancelButton->setObjectName(QStringLiteral("PointCloudCameraCancel"));
        connect(cancelButton, &QPushButton::clicked, this, &QDialog::reject);
        auto* okButton = new QPushButton(tr("OK"), this);
        okButton->setObjectName(QStringLiteral("PointCloudCameraOk"));
        okButton->setDefault(true);
        connect(okButton, &QPushButton::clicked, this, [this] { accept(); });
        buttons->addWidget(cancelButton);
        buttons->addWidget(okButton);
    }
    layout->addLayout(buttons, 2, 0);
    auto* preview = new CameraImageView(this);
    preview->setObjectName(QStringLiteral("PointCloudCameraPreview"));
    preview->allowZoom = false;
    preview->setMinimumHeight(180);
    preview->setStyleSheet(QStringLiteral(
            "QGraphicsView { border: none; background: #101114; }"));
    preview->navigate = [this](int delta) { stepPreview(delta); };
    m_preview = preview;
    m_caption = new QLabel(this);
    m_caption->setTextFormat(Qt::PlainText);
    m_caption->setAlignment(Qt::AlignCenter);
    layout->addWidget(preview, 3, 0);
    layout->addWidget(m_caption, 4, 0);
    if (sources.isEmpty())
        addCamera(nullptr);
    else
        for (const PointCloudCameraSource& source : sources) addCamera(&source);
    refreshPreviews();
}

QString PointCloudCameraConfigurationDialog::previewDirectory() const {
    return m_previewIndex < m_previews.size() ? m_previews[m_previewIndex].first
                                              : QString();
}

QString PointCloudCameraConfigurationDialog::previewCaption() const {
    return m_caption->text();
}

bool PointCloudCameraConfigurationDialog::eventFilter(QObject* watched,
                                                      QEvent* event) {
    if (watched == m_scroll->viewport() && event->type() == QEvent::Resize) {
        const int occupied = m_scroll->width() - m_scroll->viewport()->width();
        m_sourcesLayout->setContentsMargins(
                0, 0, std::max(0, m_scrollbarGutter - occupied), 0);
    }
    return QDialog::eventFilter(watched, event);
}

void PointCloudCameraConfigurationDialog::addCamera(
        const PointCloudCameraSource* source) {
    auto* entry = new PointCloudCameraSourceFields(
            tr("Camera %1").arg(m_entries.size() + 1), source, this);
    m_entries.append(entry);
    entry->removeRequested = [this, entry] { removeCamera(entry); };
    m_sourcesLayout->addWidget(entry);
    // Upstream add_camera fixes the row height and lets the scroll area own
    // the rest.
    entry->ensurePolished();
    if (auto* form = entry->layout()) form->activate();
    entry->setFixedHeight(entry->sizeHint().height());
    entry->show();
    entry->directoryChanged = [this] { m_previewTimer->start(); };
    connect(entry->directoryInput, &QLineEdit::textChanged, m_error,
            &QWidget::hide);
    connect(entry->calibrationInput, &QLineEdit::textChanged, m_error,
            &QWidget::hide);
    updateSourcesHeight();
    // Upstream adjusts the size for a standalone dialog only.
    if (!m_embedded) adjustSize();
    QTimer::singleShot(0, this, [this, entry] {
        if (m_entries.contains(entry)) m_scroll->ensureWidgetVisible(entry);
    });
}

void PointCloudCameraConfigurationDialog::updateSourcesHeight() {
    // Upstream: a standalone dialog shows up to three rows, while the embedded
    // wizard shows one and scrolls the rest — its fixed page height and the
    // footer gutter alignment then never depend on the camera count.
    // int() keeps std::min deduction unambiguous under Qt6 (qsizetype).
    const int visible = m_embedded ? 1 : std::min(3, int(m_entries.size()));
    if (!visible) return;
    int height = 0;
    for (int index = 0; index < visible; ++index)
        height += m_entries[index]->sizeHint().height();
    m_scroll->setFixedHeight(height +
                             (visible - 1) * m_sourcesLayout->spacing());
}

void PointCloudCameraConfigurationDialog::removeCamera(
        PointCloudCameraSourceFields* entry) {
    m_entries.removeAll(entry);
    m_sourcesLayout->removeWidget(entry);
    entry->hide();
    entry->deleteLater();
    for (int index = 0; index < m_entries.size(); ++index) {
        m_entries[index]->emptyTitle = tr("Camera %1").arg(index + 1);
        m_entries[index]->directoryEdited();
    }
    updateSourcesHeight();
    m_error->hide();
    refreshPreviews();
}

void PointCloudCameraConfigurationDialog::refreshPreviews() {
    const QString current = previewDirectory();
    QVector<QPair<QString, QImage>> previews;
    for (auto* entry : m_entries) {
        const QString directory = entry->directoryInput->text().trimmed();
        if (directory.isEmpty()) continue;
        // Taking and re-inserting keeps the cache in upstream's order: the
        // least recently used image is evicted beyond eight entries.
        QImage image;
        if (const auto* cached = m_previewCache.take(directory)) {
            image = *cached;
            delete cached;
        } else {
            QHash<QString, QString> files;
            // The error is reported by accept() on the final configuration.
            QString ignored;
            if (listPointCloudCameraImages(directory, &files, &ignored)) {
                auto paths = files.values();
                paths.sort(Qt::CaseSensitive);
                for (const QString& path : paths) {
                    QImageReader reader(path);
                    if (reader.size().isValid())
                        reader.setScaledSize(reader.size().scaled(
                                960, 540, Qt::KeepAspectRatio));
                    image = reader.read();
                    if (!image.isNull()) break;
                }
            }
            if (image.isNull()) continue;
        }
        m_previewCache.insert(directory, new QImage(image));
        previews.append(qMakePair(directory, image));
    }
    m_previews = previews;
    m_previewIndex = 0;
    for (int index = 0; index < m_previews.size(); ++index)
        if (m_previews[index].first == current) m_previewIndex = index;
    static_cast<CameraImageView*>(m_preview)->setCameraCount(m_previews.size());
    showPreview();
}

void PointCloudCameraConfigurationDialog::showPreview() {
    auto* view = static_cast<CameraImageView*>(m_preview);
    if (m_previews.isEmpty()) {
        view->imageItem->setPixmap(QPixmap());
        m_preview->setSceneRect(QRectF());
        m_caption->clear();
        return;
    }
    const QImage& image = m_previews[m_previewIndex].second;
    view->imageItem->setPixmap(QPixmap::fromImage(image));
    m_preview->setSceneRect(QRectF(image.rect()));
    view->fitImage();
    m_caption->setText(cameraName(m_previews[m_previewIndex].first));
}

void PointCloudCameraConfigurationDialog::stepPreview(int delta) {
    if (m_previews.size() < 2) return;
    m_previewIndex =
            (m_previewIndex + delta + m_previews.size()) % m_previews.size();
    showPreview();
}

bool PointCloudCameraConfigurationDialog::readConfiguration(QString* error) {
    m_configuration.clear();
    if (error) error->clear();
    for (auto* entry : m_entries) {
        const QString directory = entry->directoryInput->text().trimmed();
        if (directory.isEmpty()) continue;
        PointCloudCameraSource source;
        QString failure;
        if (!loadPointCloudCameraSource(
                    directory, entry->calibrationInput->text().trimmed(),
                    &source, &failure)) {
            if (error)
                *error = entry->heading->text() + QLatin1Char(' ') + failure;
            return false;
        }
        m_configuration.append(source);
    }
    return true;
}

void PointCloudCameraConfigurationDialog::accept() {
    m_error->hide();
    QString error;
    if (!readConfiguration(&error)) {
        m_error->setText(error);
        m_error->show();
        m_scroll->ensureWidgetVisible(m_entries.last());
        return;
    }
    QDialog::accept();
}

PointCloudCameraPanel::PointCloudCameraPanel(QWidget* parent)
    : QWidget(parent) {
    setObjectName(QStringLiteral("PointCloudCameraPanel"));
    setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);
    setAutoFillBackground(false);
    // Upstream styles these buttons as QToolButton#pointcloudCameraTool.
    const QString tool = QStringLiteral(
            "QToolButton#PointCloudCameraPoints, "
            "QToolButton#PointCloudCameraCuboids, "
            "QToolButton#PointCloudCameraSettings, "
            "QToolButton#PointCloudCameraFit");
    setStyleSheet(
            QStringLiteral(
                    "QWidget#PointCloudCameraPanel, QGraphicsView, "
                    "QGraphicsView > QWidget { background: transparent; "
                    "border: "
                    "none; padding: 0; } QLabel { background: transparent; "
                    "color: #cbd2df; border: none; padding: 0; font-size: "
                    "10px; "
                    "} ") +
            tool +
            QStringLiteral(
                    " { background: transparent; border: none; padding: "
                    "0; min-width: 0; min-height: 0; border-radius: 3px; "
                    "} ") +
            tool + QStringLiteral(":hover, ") + tool +
            QStringLiteral(
                    ":checked { background: rgba(203, 210, 223, 30); }"));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    m_cameraControls = new QWidget(this);
    m_cameraControls->setFixedHeight(24);
    auto* controls = new QHBoxLayout(m_cameraControls);
    controls->setContentsMargins(18, 2, 2, 2);
    controls->setSpacing(4);
    m_cameraName = new QLabel(m_cameraControls);
    m_cameraName->setObjectName(QStringLiteral("PointCloudCameraName"));
    m_cameraName->setTextFormat(Qt::PlainText);
    m_cameraName->setMinimumWidth(0);
    m_cameraName->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    controls->addWidget(m_cameraName, 1);
    // workspace._tool_button(action, row) followed by the header icon size.
    const QColor toolColor(QStringLiteral("#cbd2df"));
    const auto toolButton = [&](const QString& title, const char* name,
                                const QString& icon) {
        auto* button = new QToolButton(m_cameraControls);
        button->setObjectName(QLatin1String(name));
        button->setAccessibleName(title);
        button->setToolTip(title);
        button->setIcon(pointCloudIcon(icon, toolColor, toolColor));
        button->setIconSize(QSize(13, 13));
        button->setFixedSize(20, 20);
        controls->addWidget(button);
        return button;
    };
    const auto toggle = [&](const QString& title, const char* name,
                            const QString& icon) {
        auto* button = toolButton(title, name, icon);
        button->setCheckable(true);
        button->setChecked(true);
        button->setEnabled(false);
        connect(button, &QToolButton::toggled, this, [this] { update(); });
        return button;
    };
    m_pointsToggle = toggle(tr("Projected points"), "PointCloudCameraPoints",
                            QStringLiteral("point-size"));
    m_pointsToggle->setToolTip(tr("Load calibration to overlay points."));
    auto* view = new CameraImageView(this);
    view->navigate = [this](int delta) { stepCamera(delta); };
    m_cameraView = view;
    m_imageItem = view->imageItem;
    view->imageItem->draw = [this](QPainter* painter) {
        paintCameraImage(painter);
    };
    m_cuboidsToggle =
            toggle(tr("Projected 3D boxes"), "PointCloudCameraCuboids",
                   QStringLiteral("front"));
    auto* settings =
            toolButton(tr("Projection settings"), "PointCloudCameraSettings",
                       QStringLiteral("settings"));
    auto* menu = new ProjectionSettingsMenu(this);
    m_overlaySettings = menu;
    menu->setObjectName(QStringLiteral("PointCloudCameraSettingsMenu"));
    m_settings = new QSettings(this);
    auto* content = new QWidget(menu);
    auto* form = new QGridLayout(content);
    form->setContentsMargins(14, 12, 14, 12);
    form->setHorizontalSpacing(12);
    form->setVerticalSpacing(10);
    m_overlayColor = new QButtonGroup(content);
    m_overlayColor->setObjectName(QStringLiteral("PointCloudCameraColor"));
    auto* choices = new QHBoxLayout;
    choices->setSpacing(16);
    for (int index = 0; index < 2; ++index) {
        auto* button = new QRadioButton(
                index ? tr("Point cloud colors") : tr("Depth"), content);
        button->setProperty("color_mode", index ? "cloud" : "depth");
        m_overlayColor->addButton(button, index);
        choices->addWidget(button);
    }
    choices->addStretch();
    const QString mode =
            m_settings->value(cameraSettings + "color", "depth").toString();
    m_overlayColor->button(mode == "cloud" ? 1 : 0)->setChecked(true);
    auto* colorLabel = new QLabel(tr("Color"), content);
    colorLabel->setBuddy(m_overlayColor->button(0));
    form->addWidget(colorLabel, 0, 0);
    form->addLayout(choices, 0, 1, 1, 3);
    m_overlaySize = new QSlider(Qt::Horizontal, content);
    m_overlaySize->setObjectName(QStringLiteral("PointCloudCameraPointSize"));
    m_overlayOpacity = new QSlider(Qt::Horizontal, content);
    m_overlayOpacity->setObjectName(QStringLiteral("PointCloudCameraOpacity"));
    const auto sliderRow = [&](QSlider* slider, int row, const QString& title,
                               const QString& key, int minimum, int maximum,
                               int initial, const QString& suffix,
                               const QString& resetTitle) {
        slider->setRange(minimum, maximum);
        slider->setValue(
                m_settings->value(cameraSettings + key, initial).toInt());
        slider->setMinimumWidth(120);
        slider->setAccessibleName(title);
        auto* label = new QLabel(title, content);
        label->setBuddy(slider);
        auto* value =
                new QLabel(QString::number(slider->value()) + suffix, content);
        value->setObjectName(slider->objectName() + "Value");
        value->setMinimumWidth(
                QTCOMPAT_FONTMETRICS_WIDTH(value->fontMetrics(), "100 px"));
        value->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        connect(slider, &QSlider::valueChanged, value,
                [value, suffix](int number) {
                    value->setText(QString::number(number) + suffix);
                });
        form->addWidget(label, row, 0);
        form->addWidget(slider, row, 1);
        form->addWidget(value, row, 2);
        auto* reset = new QToolButton(content);
        reset->setObjectName(slider->objectName() + "Reset");
        reset->setIcon(pointCloudIcon(QStringLiteral("rotate-cw"),
                                      QColor(cameraTheme().textSecondary),
                                      QColor(cameraTheme().textSecondary)));
        reset->setIconSize(QSize(14, 14));
        reset->setFixedSize(24, 24);
        reset->setToolTip(resetTitle);
        reset->setAccessibleName(resetTitle);
        connect(reset, &QToolButton::clicked, slider,
                [slider, initial] { slider->setValue(initial); });
        form->addWidget(reset, row, 3);
    };
    sliderRow(m_overlaySize, 1, tr("Point size"), "size", 1, 7, 1, " px",
              tr("Reset point size (1 px)"));
    sliderRow(m_overlayOpacity, 2, tr("Opacity"), "opacity", 0, 100, 65, "%",
              tr("Reset opacity (65%)"));
    m_depthLegend = new QLabel(tr("Near → Far"), content);
    m_depthLegend->setObjectName(QStringLiteral("PointCloudCameraDepthLegend"));
    m_depthLegend->setAlignment(Qt::AlignCenter);
    m_depthLegend->setStyleSheet(QStringLiteral(
            "color: #101828; padding: 3px 8px; border-radius: 3px; "
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:0, "
            "stop:0 #ff6441, stop:0.25 #ffd740, stop:0.5 #67dc78, "
            "stop:0.75 #32bee6, stop:1 #5a64eb);"));
    m_depthLegend->setEnabled(m_overlayColor->checkedId() == 0);
    form->addWidget(m_depthLegend, 3, 0, 1, 4);
    auto* action = new QWidgetAction(menu);
    action->setDefaultWidget(content);
    menu->addAction(action);
    connect(settings, &QToolButton::clicked, menu, [settings, menu] {
        menu->popup(settings->mapToGlobal(
                QPoint(settings->width() - menu->sizeHint().width(),
                       settings->height())));
    });
    for (auto* button : m_overlayColor->buttons())
        connect(button, &QAbstractButton::toggled, this,
                [this, button](bool checked) {
                    if (!checked) return;
                    m_settings->setValue(cameraSettings + "color",
                                         button->property("color_mode"));
                    m_depthLegend->setEnabled(m_overlayColor->checkedId() == 0);
                    refreshPointOverlay();
                });
    connect(m_overlaySize, &QSlider::valueChanged, this, [this](int value) {
        m_settings->setValue(cameraSettings + "size", value);
        refreshPointOverlay();
    });
    connect(m_overlayOpacity, &QSlider::valueChanged, this, [this](int value) {
        m_settings->setValue(cameraSettings + "opacity", value);
        update();
    });
    layout->addWidget(view, 1);
    auto* fit = toolButton(tr("Fit image"), "PointCloudCameraFit",
                           QStringLiteral("fit"));
    connect(fit, &QToolButton::clicked, this,
            &PointCloudCameraPanel::fitCameraImage);
    layout->addWidget(m_cameraControls);
    m_resizeHandle = new CameraResizeHandle(this);
    m_resizeHandle->hide();
    m_cameraControls->hide();
}

void PointCloudCameraPanel::setSource(const PointCloudCameraSource& source) {
    setSources({source});
}

void PointCloudCameraPanel::setSources(
        const QVector<PointCloudCameraSource>& sources) {
    const QString previous = m_hasSource ? m_source.directory : QString();
    m_sources = sources;
    m_images.clear();
    static_cast<CameraImageView*>(m_cameraView)->setCameraCount(sources.size());
    int active = sources.isEmpty() ? -1 : 0;
    for (int index = 0; index < sources.size(); ++index) {
        if (sources[index].directory == previous) active = index;
    }
    m_cameraControls->setVisible(!sources.isEmpty());
    m_activeIndex = -1;
    if (active >= 0)
        setActiveCameraIndex(active);
    else {
        m_source = PointCloudCameraSource();
        m_hasSource = false;
        m_cameraName->clear();
        clearImage();
        m_pointsToggle->setToolTip(tr("Load calibration to overlay points."));
    }
}

void PointCloudCameraPanel::setActiveCameraIndex(int index) {
    if (index < 0 || index >= m_sources.size() || index == m_activeIndex)
        return;
    m_activeIndex = index;
    m_source = m_sources[index];
    m_hasSource = true;
    m_cameraName->setText(cameraName(m_source.directory));
    const bool hasCalibration = m_source.hasCalibration;
    m_pointsToggle->setEnabled(hasCalibration);
    m_pointsToggle->setToolTip(
            hasCalibration ? tr("Projected points")
                           : tr("Load calibration to overlay points."));
    m_cuboidsToggle->setEnabled(false);
    refreshFrame();
}

void PointCloudCameraPanel::stepCamera(int delta) {
    if (m_sources.size() < 2) return;
    const qint64 count = m_sources.size();
    setActiveCameraIndex(
            int(((qint64(m_activeIndex) + delta) % count + count) % count));
}

void PointCloudCameraPanel::clearSource() { setSources({}); }

void PointCloudCameraPanel::fitCameraImage() {
    static_cast<CameraImageView*>(m_cameraView)->fitImage();
}

void PointCloudCameraPanel::attachToViewport(QWidget* viewport) {
    if (m_overlayHost) m_overlayHost->removeEventFilter(this);
    m_overlayHost = viewport;
    if (viewport) {
        setParent(viewport);
        viewport->installEventFilter(this);
    }
    m_resizeHandle->setVisible(viewport != nullptr);
    positionPanel();
}

void PointCloudCameraPanel::resizeImageRegion(const QSize& size) {
    m_userSize = size;
    positionPanel();
}

void PointCloudCameraPanel::positionPanel() {
    if (!m_overlayHost) return;
    // Source CameraPanel.minimum_image_size/position_panel. The requested
    // size survives a temporarily smaller viewport; geometry always fits it.
    const int areaWidth = m_overlayHost->width();
    const int areaHeight = m_overlayHost->height();
    const int minimumWidth =
            std::max(1, std::min({420, std::max(180, int(areaWidth * .42)),
                                  areaWidth - 16}));
    const double ratio =
            m_image.isNull() ? .6 : double(m_image.height()) / m_image.width();
    const int minimumHeight =
            std::max(1, std::min(int(minimumWidth * ratio) + 24,
                                 std::max(100, areaHeight / 2)));
    const QSize requested = m_userSize.isValid()
                                    ? m_userSize
                                    : QSize(minimumWidth, minimumHeight);
    const int width = std::min(std::max(minimumWidth, requested.width()),
                               std::max(1, areaWidth - 16));
    const int height = std::min(std::max(minimumHeight, requested.height()),
                                std::max(1, areaHeight - 16));
    setGeometry(areaWidth - width - 8, 8, width, height);
    raise();
}

bool PointCloudCameraPanel::eventFilter(QObject* watched, QEvent* event) {
    if (watched == m_overlayHost && event->type() == QEvent::Resize)
        positionPanel();
    return QWidget::eventFilter(watched, event);
}

void PointCloudCameraPanel::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    if (m_resizeHandle) {
        m_resizeHandle->move(0,
                             std::max(0, height() - m_resizeHandle->height()));
        m_resizeHandle->raise();
    }
}

void PointCloudCameraPanel::hideEvent(QHideEvent* event) {
    if (m_overlaySettings) m_overlaySettings->hide();
    QWidget::hideEvent(event);
}

void PointCloudCameraPanel::clearImage() {
    m_image = QImage();
    static_cast<CameraImageItem*>(m_imageItem)->setSize(QSize());
    m_cameraView->setSceneRect(QRectF());
    m_imagePath.clear();
    m_cameraName->setToolTip(
            m_frame.path.isEmpty()
                    ? QString()
                    : QFileInfo(m_frame.path).completeBaseName());
    m_projectionEnabled = false;
    m_statusMessage.clear();
    m_projectedPoints.clear();
    m_pointIndices.clear();
    m_depthColors.clear();
    m_depthLegend->setText(tr("Near → Far"));
    m_depthLegend->setToolTip(QString());
    m_pointOverlay = QImage();
    m_projectedCuboids.clear();
    m_projectedPreview.clear();
    m_pointsToggle->setEnabled(false);
    m_cuboidsToggle->setEnabled(false);
    m_sizeMatch = false;
    update();
}

void PointCloudCameraPanel::setFrame(const PointCloudFrame* frame) {
    // Qt vectors share storage until edited; switching cameras does not copy
    // point/label arrays or borrow a frame that may be destroyed by its caller.
    if (frame && m_hasFrame && frame->path == m_frame.path &&
        frame->points.constData() == m_frame.points.constData() &&
        frame->labels.constData() == m_frame.labels.constData() &&
        frame->rgb.constData() == m_frame.rgb.constData() &&
        frame->cuboids == m_frame.cuboids)
        return;
    const bool sameGeometry =
            frame && m_hasFrame && frame->path == m_frame.path &&
            frame->points.constData() == m_frame.points.constData();
    if (!sameGeometry) m_hasEditPreview = false;
    m_hasFrame = frame != nullptr;
    m_frame = frame ? *frame : PointCloudFrame();
    // Annotation/color edits do not change the camera image or projected
    // point positions. Preserve the user's zoom/pan and the source's per-frame
    // projection cache while rebuilding only mutable overlays.
    if (sameGeometry && !m_image.isNull()) {
        if (m_projectionEnabled && !refreshCuboidProjection()) return;
        refreshPointOverlay();
        return;
    }
    refreshFrame();
}

bool PointCloudCameraPanel::refreshCuboidProjection() {
    m_projectedCuboids.clear();
    m_projectedPreview.clear();
    m_statusMessage.clear();
    for (const PointCloudCuboid& member : m_frame.cuboids) {
        const auto& cuboid = m_hasEditPreview && member.id == m_editPreview.id
                                     ? m_editPreview
                                     : member;
        QVector<QLineF> segments;
        QString error;
        if (!projectCuboid(cuboid, m_source.calibration, &segments, &error)) {
            m_statusMessage = error;
            m_projectedCuboids.clear();
            update();
            return false;
        }
        m_projectedCuboids.append(
                {cuboid.id, cuboid.classId, cuboid.occluded, segments});
    }
    if (m_hasCreationPreview) {
        QString error;
        if (!projectCuboid(m_creationPreview, m_source.calibration,
                           &m_projectedPreview, &error)) {
            m_statusMessage = error;
            update();
            return false;
        }
    }
    return true;
}

void PointCloudCameraPanel::refreshFrame() {
    clearImage();
    positionPanel();
    if (!m_hasSource || !m_hasFrame) return;
    const auto* frame = &m_frame;
    const QString stem = QFileInfo(frame->path).completeBaseName();
    const QString path = m_source.imagePaths.value(stem);
    if (path.isEmpty()) return;
    const QImage* cached = m_images.object(path);
    QImage image = cached ? *cached : QImage(path);
    if (image.isNull()) return;
    if (!cached) m_images.insert(path, new QImage(image));
    m_image = image.convertToFormat(QImage::Format_RGB32);
    static_cast<CameraImageItem*>(m_imageItem)->setSize(m_image.size());
    m_cameraView->setSceneRect(QRectF(m_image.rect()));
    m_imagePath = path;
    m_cameraName->setToolTip(path);
    positionPanel();
    fitCameraImage();
    m_pointsToggle->setEnabled(m_source.hasCalibration);
    if (m_source.hasCalibration) {
        if (m_image.size() != m_source.calibration.imageSize) {
            const QString warning =
                    tr("Image size %1 x %2 does not match calibration %3 x %4. "
                       "Projection disabled.")
                            .arg(m_image.width())
                            .arg(m_image.height())
                            .arg(m_source.calibration.imageSize.width())
                            .arg(m_source.calibration.imageSize.height());
            m_statusMessage = warning;
            m_pointsToggle->setEnabled(false);
            m_pointsToggle->setToolTip(warning);
            update();
            return;
        }
        m_pointsToggle->setToolTip(tr("Projected points"));
        QString error;
        if (!projectPointCloud(frame->points, m_source.calibration,
                               &m_pointIndices, &m_projectedPoints, &error)) {
            m_statusMessage = error;
            m_projectedPoints.clear();
            update();
            return;
        }
        m_sizeMatch = true;
        if (!refreshCuboidProjection()) return;
        double nearDepth = 0, farDepth = 0;
        if (!pointCloudCameraDepthColors(frame->points, m_source.calibration,
                                         m_pointIndices, &m_depthColors, &error,
                                         &nearDepth, &farDepth)) {
            m_statusMessage = error;
            return;
        }
        if (!m_pointIndices.isEmpty()) {
            m_depthLegend->setText(
                    tr("Near %1 → Far %2")
                            .arg(QString::number(nearDepth, 'g', 3),
                                 QString::number(farDepth, 'g', 3)));
            m_depthLegend->setToolTip(
                    tr("Camera depth in point-cloud units. Colors use the "
                       "2nd–98th percentile of this frame; values outside the "
                       "range are clipped."));
        }
        m_projectionEnabled = true;
    }
    // refresh_cuboids: boxes need a loaded image whose size matches the
    // calibration, and the detection tool active.
    m_cuboidsToggle->setEnabled(m_sizeMatch && m_detection);
    refreshPointOverlay();
    update();
}

void PointCloudCameraPanel::setVisibility(const QSet<quint16>& hiddenSemantics,
                                          const QSet<quint16>& hiddenInstances,
                                          const QSet<int>& hiddenCuboids) {
    if (m_hiddenSemantics == hiddenSemantics &&
        m_hiddenInstances == hiddenInstances &&
        m_hiddenCuboids == hiddenCuboids)
        return;
    m_hiddenSemantics = hiddenSemantics;
    m_hiddenInstances = hiddenInstances;
    m_hiddenCuboids = hiddenCuboids;
    refreshPointOverlay();
}

void PointCloudCameraPanel::setCuboidStyle(const QHash<int, QColor>& colors,
                                           int selectedId,
                                           bool detection) {
    m_classColors = colors;
    m_selectedCuboid = selectedId;
    m_detection = detection;
    m_cuboidsToggle->setEnabled(m_sizeMatch && m_detection);
    update();
}

void PointCloudCameraPanel::setPointColorStyle(
        PointCloudColorMode mode, const QHash<quint16, QColor>& colors) {
    if (m_pointColorMode == mode && m_pointColors == colors) return;
    m_pointColorMode = mode;
    m_pointColors = colors;
    refreshPointOverlay();
}

void PointCloudCameraPanel::setCreationPreview(
        const PointCloudCuboid* preview) {
    if (m_hasCreationPreview == bool(preview) &&
        (!preview || m_creationPreview == *preview))
        return;
    m_hasCreationPreview = preview != nullptr;
    if (preview) m_creationPreview = *preview;
    m_projectedPreview.clear();
    if (m_projectionEnabled) refreshCuboidProjection();
    update();
}
void PointCloudCameraPanel::setEditPreview(const PointCloudCuboid* preview) {
    if (m_hasEditPreview == bool(preview) &&
        (!preview || m_editPreview == *preview))
        return;
    m_hasEditPreview = preview != nullptr;
    if (preview) m_editPreview = *preview;
    if (m_projectionEnabled) refreshCuboidProjection();
    update();
}

void PointCloudCameraPanel::refreshPointOverlay() {
    m_pointOverlay = QImage();
    if (m_projectionEnabled && !m_image.isNull()) {
        // Const access preserves QVector's shared point storage across label
        // and color edits, so those edits cannot invalidate the projection.
        const PointCloudFrame& frame = m_frame;
        m_pointOverlay = QImage(m_image.size(), QImage::Format_ARGB32);
        m_pointOverlay.fill(Qt::transparent);
        const int size = m_overlaySize->value(), begin = -(size / 2);
        double low = std::numeric_limits<double>::infinity(), high = -low;
        if (m_pointColorMode == PointCloudColorMode::Intensity) {
            for (const auto& point : frame.points) {
                if (!std::isfinite(point.w())) continue;
                low = std::min(low, double(point.w()));
                high = std::max(high, double(point.w()));
            }
            if (!std::isfinite(low)) {
                low = 0;
                high = 1;
            }
        }
        for (int rank = 0; rank < m_pointIndices.size(); ++rank) {
            const int index = m_pointIndices[rank];
            const quint32 label =
                    index < frame.labels.size() ? frame.labels[index] : 0;
            if (m_hiddenSemantics.contains(quint16(label)) ||
                (quint16(label >> 16) &&
                 m_hiddenInstances.contains(quint16(label >> 16))))
                continue;
            const auto display = pointCloudDisplayColor(
                    label, frame.points[index].w(),
                    index < frame.rgb.size() ? &frame.rgb[index] : nullptr,
                    m_pointColorMode, m_pointColors, low, high);
            // Source converts the viewport's float32 RGB array to uint8 by
            // truncation, rather than QColor's floating-point rounding.
            const auto channel = [](float value) {
                return int(std::clamp(value * 255.f, 0.f, 255.f));
            };
            const QColor color =
                    m_overlayColor->checkedId() == 0
                            ? m_depthColors[rank]
                            : QColor(channel(display.x()), channel(display.y()),
                                     channel(display.z()));
            const QPoint pixel = m_projectedPoints[rank];
            // Farthest-to-nearest order gives the last visible point ownership
            // of each image pixel, including every offset of a larger splat.
            for (int dy = begin; dy < begin + size; ++dy) {
                const int y = pixel.y() + dy;
                if (y < 0 || y >= m_pointOverlay.height()) continue;
                auto* row = reinterpret_cast<QRgb*>(m_pointOverlay.scanLine(y));
                for (int dx = begin; dx < begin + size; ++dx) {
                    const int x = pixel.x() + dx;
                    if (x >= 0 && x < m_pointOverlay.width())
                        row[x] = color.rgb();
                }
            }
        }
    }
    update();
}

void PointCloudCameraPanel::paintEvent(QPaintEvent* event) {
    Q_UNUSED(event);
    m_imageItem->update();
    QString text = m_statusMessage;
    if (m_image.isNull() && text.isEmpty())
        text = m_hasFrame ? tr("No matching camera image for this frame.")
                          : tr("Open a point cloud to view its camera image.");
    auto* message = static_cast<CameraImageView*>(m_cameraView)->message;
    message->setText(text);
    message->setVisible(!text.isEmpty());
}

void PointCloudCameraPanel::paintCameraImage(QPainter* targetPainter) {
    if (m_image.isNull()) return;
    QPainter& painter = *targetPainter;
    const QRectF target(m_image.rect());
    // Source QGraphicsPixmapItems use their default FastTransformation for
    // both the camera photo and point splats, including manual zoom.
    painter.setRenderHint(QPainter::SmoothPixmapTransform, false);
    painter.drawImage(QPointF(), m_image);
    if (!m_source.hasCalibration || !m_sizeMatch) return;
    painter.setRenderHint(QPainter::Antialiasing, true);
    if (m_pointsToggle->isChecked()) {
        painter.save();
        painter.setRenderHint(QPainter::SmoothPixmapTransform, false);
        painter.setOpacity(m_overlayOpacity->value() / 100.0);
        painter.drawImage(target, m_pointOverlay);
        painter.restore();
    }
    if (!m_detection || !m_cuboidsToggle->isChecked()) return;
    painter.setClipRect(target);
    // Selected objects are drawn last, as upstream does, with cosmetic widths
    // so zooming the image does not thicken the annotations.
    for (int selected = 0; selected < 2; ++selected)
        for (const auto& box : m_projectedCuboids) {
            if ((box.id == m_selectedCuboid) != bool(selected) ||
                m_hiddenCuboids.contains(box.id))
                continue;
            QPen pen(m_classColors.value(box.classId,
                                         QColor(QStringLiteral("#64b5f6"))),
                     selected ? 2.5 : 1.3);
            pen.setCapStyle(Qt::RoundCap);
            pen.setCosmetic(true);
            if (box.occluded) pen.setStyle(Qt::DashLine);
            painter.setPen(pen);
            QPainterPath path;
            for (const auto& segment : box.lines) {
                path.moveTo(segment.p1());
                path.lineTo(segment.p2());
            }
            painter.drawPath(path);
        }
    QPen previewPen(QColor(QStringLiteral("#ffd54f")), 2.5);
    previewPen.setCosmetic(true);
    previewPen.setCapStyle(Qt::RoundCap);
    painter.setPen(previewPen);
    QPainterPath previewPath;
    for (const auto& segment : m_projectedPreview) {
        previewPath.moveTo(segment.p1());
        previewPath.lineTo(segment.p2());
    }
    painter.drawPath(previewPath);
}
