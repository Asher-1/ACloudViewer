// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PpocrDialog.h"

#include <QAbstractTextDocumentLayout>
#include <QApplication>
#include <QClipboard>
#include <QCloseEvent>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QEvent>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGraphicsItem>
#include <QGraphicsScene>
#include <QGraphicsView>
#include <QHBoxLayout>
#include <QImageReader>
#include <QInputDialog>
#include <QIntValidator>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPalette>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QResizeEvent>
#include <QSaveFile>
#include <QScrollBar>
#include <QSettings>
#include <QShowEvent>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QSplitterHandle>
#include <QStackedWidget>
#include <QTextEdit>
#include <QTimer>
#include <QVBoxLayout>
#include <cmath>
#include <functional>

#include "AnnotationChatConfig.h"
#include "PointCloudIcons.h"
#include "PpocrRichTextEditor.h"
#include "PpocrServiceClient.h"
#include "PpocrTableEditor.h"
#include "QtCompat.h"

namespace {

constexpr int kSidebarWidth = 240;
constexpr int kHandleWidth = 16;
constexpr double kMinSplitRatio = 0.2;
constexpr int kGripWidth = 2;
constexpr int kGripLength = 34;
constexpr int kGripHoverLength = 58;
constexpr int kActionIconSize = 14;
constexpr int kBannerIntervalMs = 420;
constexpr int kPageControlGap = 16;
// Upstream splitter grip hover accent.
const QColor kAccent(70, 88, 255);
const QStringList kSupportedSuffixes{"bmp", "cif", "gif",  "jpeg", "jpg",
                                     "png", "tif", "tiff", "webp", "pdf"};

QString ppocrTr(const char* text) {
    return QCoreApplication::translate("PpocrDialog", text);
}

QString ppocrStyle(const char* name, bool dark) {
    const QByteArray key = QByteArrayLiteral("ppocr_") + name;
    return chatStyle(key.constData(), dark);
}

bool isSupported(const QFileInfo& info) {
    return kSupportedSuffixes.contains(info.suffix().toLower());
}

bool isPdf(const QString& name) {
    return QFileInfo(name).suffix().compare("pdf", Qt::CaseInsensitive) == 0;
}

// Upstream PDF page render cache (files/__PDF_<base>/page_NNN.png).
QString pageImagePath(const QString& root, const QString& name, int page) {
    return root + "/files/__PDF_" + QFileInfo(name).completeBaseName() +
           QStringLiteral("/page_%1.png").arg(page, 3, 10, QLatin1Char('0'));
}

// Upstream format_size.
QString formatSize(qint64 bytes) {
    double size = double(bytes);
    for (const char* const unit : {"B", "KB", "MB", "GB"}) {
        if (size < 1024 || qstrcmp(unit, "GB") == 0) {
            return qstrcmp(unit, "B") == 0
                           ? QStringLiteral("%1B").arg(int(size))
                           : QStringLiteral("%1%2")
                                     .arg(size, 0, 'f', 2)
                                     .arg(QLatin1String(unit));
        }
        size /= 1024;
    }
    return {};
}

QPixmap ppocrPixmap(const QString& name, const QColor& color, int size) {
    return pointCloudSvgIcon(name, color).pixmap(size, size);
}

// Colors composed from the upstream theme (ppocr_theme_* style entries).
struct PpocrTheme {
    QColor text, textSecondary, primary, surfacePressed, backgroundSecondary;
    QColor scrollbar, border;
    bool dark = false;
};

PpocrTheme ppocrTheme(bool dark) {
    const auto color = [dark](const char* key) {
        const QByteArray name = QByteArrayLiteral("ppocr_theme_") + key;
        return QColor(chatStyle(name.constData(), dark));
    };
    PpocrTheme theme;
    theme.text = color("text");
    theme.textSecondary = color("text_secondary");
    theme.primary = color("primary");
    theme.surfacePressed = color("surface_pressed");
    theme.backgroundSecondary = color("background_secondary");
    theme.scrollbar = color("scrollbar");
    theme.border = color("border");
    theme.dark = dark;
    return theme;
}

// Upstream get_card_label_style keyed by the block category.
const char* cardLabelStyle(const QString& label) {
    const QString normalized = label.trimmed().toLower();
    if (normalized == "table") return "card_label_table";
    if (QStringList{"image", "chart", "header_image", "footer_image"}.contains(
                normalized))
        return "card_label_image";
    if (normalized == "header") return "card_label_header";
    if (PpocrLatexPreview::isFormula(normalized)) return "card_label_formula";
    return "card_label_text";
}

QFrame* hLine(QWidget* parent, const char* name) {
    auto* line = new QFrame(parent);
    line->setObjectName(name);
    line->setFrameShape(QFrame::HLine);
    return line;
}

QLabel* fixedLabel(const QString& text, int width, QWidget* parent) {
    auto* label = new QLabel(text, parent);
    label->setFixedWidth(width);
    label->setAlignment(Qt::AlignCenter);
    return label;
}

QFrame* controlDivider(QWidget* parent) {
    auto* divider = new QFrame(parent);
    divider->setObjectName("PPOCRPageControlDivider");
    divider->setFixedSize(1, 16);
    return divider;
}

// Upstream PPOCRWorkspaceSplitterHandle: a 16 px track with a centered grip.
class PpocrSplitterHandle final : public QSplitterHandle {
public:
    PpocrSplitterHandle(Qt::Orientation orientation,
                        QSplitter* parent,
                        const PpocrTheme& theme)
        : QSplitterHandle(orientation, parent), m_theme(theme) {
        setObjectName("PPOCRWorkspaceSplitterHandle");
        setCursor(Qt::SplitHCursor);
    }

protected:
    void paintEvent(QPaintEvent* event) override {
        QPainter painter(this);
        painter.fillRect(rect(), m_theme.backgroundSecondary);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(Qt::NoPen);
        painter.setBrush(m_hovered ? kAccent : m_theme.scrollbar);
        const int target = m_hovered ? kGripHoverLength : kGripLength;
        // Upstream: min(target, max(20, height - 24)).
        const int length = qMin(target, qMax(20, height() - 24));
        painter.drawRoundedRect(
                QRectF((width() - kGripWidth) / 2.0, (height() - length) / 2.0,
                       kGripWidth, length),
                1, 1);
        Q_UNUSED(event)
    }
    void enterEvent(QtCompatEnterEvent* event) override {
        m_hovered = true;
        update();
        QSplitterHandle::enterEvent(event);
    }
    void leaveEvent(QEvent* event) override {
        m_hovered = false;
        update();
        QSplitterHandle::leaveEvent(event);
    }

private:
    const PpocrTheme m_theme;
    bool m_hovered = false;
};

class PpocrSplitter final : public QSplitter {
public:
    PpocrSplitter(const PpocrTheme& theme, QWidget* parent)
        : QSplitter(Qt::Horizontal, parent), m_theme(theme) {
        setObjectName("PPOCRWorkspaceSplitter");
        setHandleWidth(kHandleWidth);
        setChildrenCollapsible(false);
    }

protected:
    QSplitterHandle* createHandle() override {
        return new PpocrSplitterHandle(Qt::Horizontal, this, m_theme);
    }

private:
    const PpocrTheme m_theme;
};

// Hosts the preview and the floating page control (positioned on resize).
class PpocrContentFrame final : public QFrame {
public:
    explicit PpocrContentFrame(QWidget* parent) : QFrame(parent) {
        setObjectName("PPOCRPreviewContentFrame");
    }
    std::function<void()> resized;

protected:
    void resizeEvent(QResizeEvent* event) override {
        QFrame::resizeEvent(event);
        if (resized) resized();
    }
};

// Upstream PPOCRRecentListItemWidget: icon, name, status dot and time. The
// delete/favorite buttons appear on hover.
class PpocrRecentItem final : public QFrame {
public:
    PpocrRecentItem(const QString& name,
                    bool pdf,
                    bool favorite,
                    const QString& state,
                    const QString& time,
                    const PpocrTheme& theme,
                    QWidget* parent)
        : QFrame(parent), m_favorite(favorite), m_theme(theme) {
        setObjectName("PPOCRRecentItem");
        setFixedHeight(56);
        setAttribute(Qt::WA_Hover);
        setStyleSheet(
                "QFrame#PPOCRRecentItem, QLabel { background: "
                "transparent; border: none; }");

        auto* layout = new QHBoxLayout(this);
        layout->setContentsMargins(10, 8, 8, 8);
        layout->setSpacing(10);

        auto* icon = new QLabel(this);
        icon->setPixmap(ppocrPixmap(
                pdf ? QStringLiteral("pdf") : QStringLiteral("image"),
                theme.text, 20));
        layout->addWidget(icon);

        auto* text = new QWidget(this);
        auto* textLayout = new QVBoxLayout(text);
        textLayout->setContentsMargins(0, 0, 0, 0);
        textLayout->setSpacing(2);
        auto* nameLabel = new QLabel(name, text);
        nameLabel->setObjectName("PPOCRRecentName");
        nameLabel->setTextFormat(Qt::PlainText);
        nameLabel->setStyleSheet(
                QString("QLabel { color: %1; font-size: 13px; font-weight: "
                        "500; }")
                        .arg(theme.text.name()));
        textLayout->addWidget(nameLabel);

        auto* statusRow = new QWidget(text);
        auto* statusLayout = new QHBoxLayout(statusRow);
        statusLayout->setContentsMargins(0, 0, 0, 0);
        statusLayout->setSpacing(6);
        // Upstream STATUS_COLORS.
        const QColor dot = state == "parsed"  ? QColor(47, 189, 113)
                           : state == "error" ? QColor(255, 69, 58)
                                              : QColor(70, 88, 255);
        auto* statusDot = new QLabel(statusRow);
        statusDot->setObjectName("PPOCRRecentStatusDot");
        statusDot->setFixedSize(8, 8);
        statusDot->setStyleSheet(
                QString("QLabel { background: %1; border-radius: 4px; }")
                        .arg(dot.name()));
        statusLayout->addWidget(statusDot);
        auto* timeLabel = new QLabel(time, statusRow);
        timeLabel->setObjectName("PPOCRRecentTime");
        timeLabel->setStyleSheet(
                QString("QLabel { color: %1; font-size: 11px; }")
                        .arg(theme.textSecondary.name()));
        statusLayout->addWidget(timeLabel, 1);
        textLayout->addWidget(statusRow);
        layout->addWidget(text, 1);

        m_actions = new QWidget(this);
        auto* actionsLayout = new QHBoxLayout(m_actions);
        actionsLayout->setContentsMargins(0, 0, 0, 0);
        actionsLayout->setSpacing(2);
        auto action = [&](const QString& icon, const QColor& tint,
                          const QString& tip, const char* name) {
            auto* button = new QPushButton(m_actions);
            button->setObjectName(name);
            button->setIcon(ppocrPixmap(icon, tint, 16));
            button->setIconSize(QSize(16, 16));
            button->setFixedSize(24, 24);
            button->setToolTip(tip);
            button->setStyleSheet(ppocrStyle("icon_button", theme.dark));
            actionsLayout->addWidget(button);
            return button;
        };
        m_delete = action(QStringLiteral("trash"), theme.textSecondary,
                          ppocrTr("Delete"), "PPOCRRecentDelete");
        m_favoriteButton = action(QString(favorite ? "starred" : "star"),
                                  theme.textSecondary, ppocrTr("Favorite"),
                                  "PPOCRRecentFavorite");
        connect(m_delete, &QPushButton::clicked, this, [this] {
            if (deleteRequested) deleteRequested();
        });
        connect(m_favoriteButton, &QPushButton::clicked, this, [this] {
            m_favorite = !m_favorite;
            m_favoriteButton->setIcon(
                    ppocrPixmap(QString(m_favorite ? "starred" : "star"),
                                m_theme.textSecondary, 16));
            if (favoriteToggled) favoriteToggled();
        });
        layout->addWidget(m_actions);
        m_actions->hide();
    }

    std::function<void()> deleteRequested, favoriteToggled;

    // The selected record owns the stable "PpocrFavorite" entry point.
    void setSelected(bool selected) {
        m_selected = selected;
        m_favoriteButton->setObjectName(selected ? "PpocrFavorite"
                                                 : "PPOCRRecentFavorite");
        update();
    }

protected:
    void enterEvent(QtCompatEnterEvent* event) override {
        m_hovered = true;
        m_actions->show();
        QFrame::enterEvent(event);
    }
    void leaveEvent(QEvent* event) override {
        m_hovered = false;
        m_actions->hide();
        QFrame::leaveEvent(event);
    }
    void paintEvent(QPaintEvent* event) override {
        QFrame::paintEvent(event);
        // Upstream paintEvent: a rounded highlight when selected or hovered.
        if (!m_selected && !m_hovered) return;
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        QColor fill, border;
        if (m_selected) {
            fill = m_theme.dark ? m_theme.surfacePressed
                                : QColor(241, 245, 255);
            border = m_theme.dark ? m_theme.primary : QColor(220, 228, 255);
        } else {
            fill = m_theme.dark ? m_theme.surfacePressed
                                : QColor(249, 251, 255);
            border = m_theme.dark ? m_theme.primary : QColor(229, 234, 244);
        }
        painter.setPen(border);
        painter.setBrush(fill);
        painter.drawRoundedRect(rect().adjusted(1, 1, -1, -1), 10, 10);
    }

private:
    const PpocrTheme m_theme;
    QWidget* m_actions = nullptr;
    QPushButton *m_delete = nullptr, *m_favoriteButton = nullptr;
    bool m_favorite = false, m_selected = false, m_hovered = false;
};

// Upstream PPOCRBlockCard: a category chip and the read-only block content.
// Copy/Correct form a floating pill in upstream and stay on the chip row here.
class PpocrBlockCard final : public QFrame {
public:
    PpocrBlockCard(const PpocrDocument::Block& block,
                   const PpocrTheme& theme,
                   QWidget* parent)
        : QFrame(parent), m_key(block.key), m_theme(theme) {
        setObjectName("PPOCRBlockCard");
        setStyleSheet(
                "QFrame#PPOCRBlockCard { background: transparent; "
                "border: none; }");
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(0);

        auto* content = new QFrame(this);
        content->setObjectName("PPOCRBlockCardContentFrame");
        content->setStyleSheet(
                ppocrStyle(block.edited ? "card_edited" : "card", theme.dark));
        layout->addWidget(content);
        auto* contentLayout = new QVBoxLayout(content);
        contentLayout->setContentsMargins(16, 16, 16, 16);
        contentLayout->setSpacing(12);

        auto* header = new QHBoxLayout;
        header->setContentsMargins(0, 0, 0, 0);
        auto* chip = new QLabel(block.label, content);
        chip->setTextFormat(Qt::PlainText);
        chip->setStyleSheet(
                ppocrStyle(cardLabelStyle(block.label), theme.dark));
        header->addWidget(chip);
        header->addStretch();
        m_actions = new QFrame(content);
        m_actions->setStyleSheet(ppocrStyle("floating_action_bar", theme.dark));
        auto* actionsLayout = new QHBoxLayout(m_actions);
        actionsLayout->setContentsMargins(8, 4, 8, 4);
        actionsLayout->setSpacing(2);
        auto action = [&](const QString& icon, const char* text,
                          const char* name, QWidget* parent) {
            auto* button = new QPushButton(ppocrTr(text), parent);
            button->setObjectName(name);
            button->setIcon(ppocrPixmap(icon, theme.text, 13));
            button->setIconSize(QSize(13, 13));
            button->setCursor(Qt::PointingHandCursor);
            button->setStyleSheet(
                    ppocrStyle("floating_action_button", theme.dark));
            actionsLayout->addWidget(button);
            return button;
        };
        m_copy = action(QStringLiteral("copy"), "Copy", "PPOCRCardCopy",
                        m_actions);
        m_correct = action(QStringLiteral("edit"), "Correct",
                           "PPOCRCardCorrect", m_actions);
        connect(m_copy, &QPushButton::clicked, this, [this] {
            if (copyRequested) copyRequested(m_key);
        });
        connect(m_correct, &QPushButton::clicked, this, [this] {
            if (correctRequested) correctRequested(m_key);
        });
        header->addWidget(m_actions);
        m_actions->hide();
        contentLayout->addLayout(header);

        m_text = new QTextEdit(content);
        m_text->setObjectName("PPOCRBlockContent");
        m_text->setReadOnly(true);
        m_text->setFocusPolicy(Qt::NoFocus);
        m_text->setFrameShape(QFrame::NoFrame);
        m_text->setLineWrapMode(QTextEdit::WidgetWidth);
        m_text->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        m_text->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        // Clicks and double clicks reach the list item below.
        m_text->setAttribute(Qt::WA_TransparentForMouseEvents);
        m_text->viewport()->setAttribute(Qt::WA_TransparentForMouseEvents);
        m_text->setStyleSheet(
                QString("QTextEdit { background: transparent; color: %1; "
                        "border: none; padding: 0px; font-size: 13px; }")
                        .arg(theme.text.name()));
        if (PpocrLatexPreview::isFormula(block.label)) {
            m_text->hide();
            auto* preview = new PpocrLatexPreview(content);
            preview->setAttribute(Qt::WA_TransparentForMouseEvents);
            connect(preview, &PpocrLatexPreview::geometryChanged, this, [this] {
                if (geometryChanged) geometryChanged();
            });
            contentLayout->addWidget(preview);
            preview->setSource(block.text, theme.text, true);
        } else if (PpocrTable::isTable(block.label, block.text)) {
            m_text->setPlainText(block.text);
        } else {
            qtCompatSetMarkdown(*m_text->document(), block.text);
            PpocrLatexPreview::setInlineContent(m_text, block.text, theme.text);
        }
        m_text->document()->setDocumentMargin(0);
        connect(m_text->document()->documentLayout(),
                &QAbstractTextDocumentLayout::documentSizeChanged, this,
                &PpocrBlockCard::updateHeight);
        contentLayout->addWidget(m_text);
        updateHeight();
    }

    std::function<void(const QString& key)> copyRequested, correctRequested;
    std::function<void()> geometryChanged;

    // The current card owns the stable "PpocrEdit" entry point.
    void setSelected(bool selected) {
        m_selected = selected;
        m_correct->setObjectName(selected ? "PpocrEdit" : "PPOCRCardCorrect");
        m_actions->setVisible(selected || m_hovered);
    }

protected:
    void enterEvent(QtCompatEnterEvent* event) override {
        m_hovered = true;
        m_actions->show();
        QFrame::enterEvent(event);
    }
    void leaveEvent(QEvent* event) override {
        m_hovered = false;
        m_actions->setVisible(m_selected);
        QFrame::leaveEvent(event);
    }

private:
    void updateHeight() {
        const int height = int(std::ceil(
                m_text->document()->documentLayout()->documentSize().height()));
        m_text->setFixedHeight(height + 2);
        if (geometryChanged) geometryChanged();
    }

    const QString m_key;
    const PpocrTheme m_theme;
    QFrame* m_actions = nullptr;
    QPushButton *m_copy = nullptr, *m_correct = nullptr;
    QTextEdit* m_text = nullptr;
    bool m_selected = false, m_hovered = false;
};

}  // namespace

class PpocrPreview final : public QGraphicsView {
public:
    explicit PpocrPreview(QWidget* parent, bool dark)
        : QGraphicsView(parent),
          m_background(chatStyle("ppocr_theme_background", dark)) {
        setScene(new QGraphicsScene(this));
        setDragMode(ScrollHandDrag);
        setMouseTracking(true);
        setAlignment(Qt::AlignCenter);
        setFrameShape(QFrame::NoFrame);
        setBackgroundBrush(m_background);
        setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    }
    std::function<void(const QString&)> selected;
    void showPage(const QImage& image,
                  const QVector<PpocrDocument::Block>& blocks,
                  int page) {
        scene()->clear();
        m_overlays.clear();
        setBackgroundBrush(image.isNull() ? m_background : QColor(Qt::white));
        if (!image.isNull()) scene()->addPixmap(QPixmap::fromImage(image));
        for (const auto& block : blocks) {
            if (block.page != page || block.polygon.isEmpty()) continue;
            const QColor color =
                    block.edited ? QColor(255, 156, 40)
                                 : PpocrDocument::categoryColor(block.label);
            QPen pen(color, 2);
            pen.setCosmetic(true);
            auto* item = scene()->addPolygon(block.polygon, pen);
            item->setData(0, block.key);
            item->setToolTip(block.text);
            item->setZValue(1);
            m_overlays.append(item);
        }
        scene()->setSceneRect(scene()->itemsBoundingRect());
        fitInView(sceneRect(), Qt::KeepAspectRatio);
        m_zoom = 1;
    }
    void highlight(const QString& key) {
        for (auto* item : m_overlays) {
            const bool match = item->data(0).toString() == key;
            item->setBrush(match ? QBrush(QColor(133, 144, 255, 60))
                                 : QBrush(Qt::NoBrush));
            if (match) ensureVisible(item);
        }
    }
    void zoom(double delta) {
        const double next = qBound(0.2, m_zoom + delta, 5.0);
        scale(next / m_zoom, next / m_zoom);
        m_zoom = next;
    }

protected:
    void resizeEvent(QResizeEvent* event) override {
        QGraphicsView::resizeEvent(event);
        if (!sceneRect().isEmpty()) {
            fitInView(sceneRect(), Qt::KeepAspectRatio);
            scale(m_zoom, m_zoom);
        }
    }
    void mousePressEvent(QMouseEvent* event) override {
        auto* item = itemAt(qtCompatMouseEventPosInt(event));
        if (item && !item->data(0).toString().isEmpty() && selected)
            selected(item->data(0).toString());
        QGraphicsView::mousePressEvent(event);
    }

private:
    const QColor m_background;
    QVector<QGraphicsPolygonItem*> m_overlays;
    double m_zoom = 1;
};

// Upstream PPOCRFilterDialog (popup): sort, file type and parsing status.
class PpocrFilterDialog final : public QDialog {
public:
    explicit PpocrFilterDialog(QWidget* parent, bool dark)
        : QDialog(parent,
                  Qt::Popup | Qt::FramelessWindowHint |
                          Qt::NoDropShadowWindowHint) {
        setObjectName("PPOCRFilterDialog");
        setFixedWidth(440);
        auto* layout = new QVBoxLayout(this);
        layout->setContentsMargins(16, 16, 16, 16);
        layout->setSpacing(12);
        auto addRow = [this, layout](const char* title, const char* name) {
            auto* row = new QHBoxLayout;
            row->addWidget(new QLabel(ppocrTr(title), this));
            auto* combo = new QComboBox(this);
            combo->setObjectName(name);
            combo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
            row->addWidget(combo, 1);
            layout->addLayout(row);
            return combo;
        };
        sort = addRow("Sort", "PpocrSort");
        sort->addItem(ppocrTr("Newest First"), "newest");
        sort->addItem(ppocrTr("Oldest First"), "oldest");
        type = addRow("File Type", "PpocrTypeFilter");
        type->addItem(ppocrTr("All"), "all");
        type->addItem(ppocrTr("PDF"), "pdf");
        type->addItem(ppocrTr("Image"), "image");
        status = addRow("Parsing Status", "PpocrStatusFilter");
        status->addItem(ppocrTr("All"), "");
        status->addItem(ppocrTr("Pending"), "pending");
        status->addItem(ppocrTr("Parsed"), "parsed");
        status->addItem(ppocrTr("Failed"), "error");
        auto* buttons = new QHBoxLayout;
        buttons->addStretch();
        for (const auto& entry : {std::pair<const char*, const char*>{
                                          "PPOCRFilterCancel", "Cancel"},
                                  {"PPOCRFilterConfirm", "Confirm"}}) {
            auto* button = new QPushButton(ppocrTr(entry.second), this);
            button->setObjectName(entry.first);
            button->setStyleSheet(ppocrStyle("chip_button", dark));
            button->setAutoDefault(false);
            connect(button, &QPushButton::clicked, this, &QDialog::hide);
            buttons->addWidget(button);
        }
        layout->addLayout(buttons);
    }
    QComboBox *sort, *type, *status;
};

PpocrDialog::PpocrDialog(QWidget* parent, const QString& workDirectory)
    : QDialog(parent) {
    setObjectName("AnnotationPaddleOCR");
    // Upstream ppocr/config.py DEFAULT_WINDOW_TITLE.
    setWindowTitle(ppocrTr("Document Parser"));
    if (parent) setPalette(parent->palette());
    setWindowFlags(Qt::Window | Qt::WindowMinMaxButtonsHint |
                   Qt::WindowCloseButtonHint);
    setAttribute(Qt::WA_DeleteOnClose);
    setAcceptDrops(true);
    resize(1560, 920);
    setMinimumSize(1200, 760);
    m_dark = palette().color(QPalette::Window).lightness() < 128;
    setStyleSheet(ppocrStyle("dialog", m_dark));
    const PpocrTheme theme = ppocrTheme(m_dark);
    m_text = theme.text;
    m_textSecondary = theme.textSecondary;
    m_primary = theme.primary;
    const QString work = workDirectory.isEmpty()
                                 ? QSettings()
                                           .value("qAnyLabeling/workDirectory",
                                                  QDir::homePath())
                                           .toString()
                                 : workDirectory;
    m_root = QDir(work).filePath("xanylabeling_data/paddleocr");
    QDir().mkpath(m_root + "/files");
    QDir().mkpath(m_root + "/jsons");
    m_state = load(m_root + "/ui_state.json");
    m_settings = load(m_root + "/api_settings.json");
    m_client = new PpocrServiceClient(this);
    m_pendingTimer = new QTimer(this);
    m_pendingTimer->setInterval(kBannerIntervalMs);
    connect(m_pendingTimer, &QTimer::timeout, this, [this] {
        if (m_banner != Banner::Parsing) return;
        m_pendingDots = (m_pendingDots + 1) % 4;
        applyBanner();
    });

    auto* root = new QHBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);
    root->addWidget(buildSidebar());
    m_splitter = new PpocrSplitter(theme, this);
    m_splitter->addWidget(buildPreviewPanel());
    m_splitter->addWidget(buildResultPanel());
    root->addWidget(m_splitter, 1);
    m_splitter->setSizes({700, 700});
    connect(m_splitter, &QSplitter::splitterMoved, this, [this] {
        enforceSplitterRatio();
        updatePageControlPosition();
    });

    m_model->addItem("PaddleOCR-VL-1.6 (API)",
                     "__ppocr_api__:PaddleOCR-VL-1.6");
    m_model->addItem("PaddleOCR-VL (API)", "__ppocr_api__:PaddleOCR-VL");
    const QString apiModel =
            m_settings.value("api_model").toString("PaddleOCR-VL-1.6");
    const QString selected =
            m_settings.value("pipeline_model")
                    .toString(QStringLiteral("__ppocr_api__:%1").arg(apiModel));
    m_model->setCurrentIndex(qMax(0, m_model->findData(selected)));
    if (!selected.isEmpty() && m_model->findData(selected) < 0) {
        m_model->addItem(selected, selected);
        m_model->setCurrentIndex(m_model->count() - 1);
    }
    for (int i = 0; i < m_model->count(); ++i)
        m_model->setItemData(i, int(Qt::AlignCenter), Qt::TextAlignmentRole);
    updateModelComboWidth();

    m_preview->selected = [this](const QString& key) { selectBlock(key); };
    connect(m_records, &QListWidget::currentItemChanged, this,
            [this] { selectRecord(); });
    connect(m_blocks, &QListWidget::currentItemChanged, this,
            [this] { updateCardSelection(); });
    connect(m_blocks, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem* item) {
                editBlock(item->data(Qt::UserRole).toString());
            });
    for (auto* combo : {m_filter->sort, m_filter->type, m_filter->status})
        connect(combo, QOverload<int>::of(&QComboBox::currentIndexChanged),
                this, [this] { refresh(m_name); });
    connect(m_model, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this] {
                m_settings.insert("pipeline_model",
                                  m_model->currentData().toString());
                if (m_model->currentIndex() < 2)
                    m_settings.insert(
                            "api_model",
                            m_model->currentData().toString().section(':', 1));
                saveSettings();
                updateModelComboWidth();
            });
    connect(m_client, &PpocrServiceClient::progress, this,
            [this](const QString& message) {
                m_progress = message;
                if (m_banner == Banner::Parsing) applyBanner();
            });
    connect(m_client, &PpocrServiceClient::finished, this,
            [this](QJsonObject document, const QString& error) {
                if (document.isEmpty()) document = load(jsonPath(m_active));
                auto meta = document.value("_ppocr_meta").toObject();
                meta.insert("status", error.isEmpty() ? "parsed" : "error");
                meta.insert("error_message", error);
                meta.insert("source_path",
                            QStringLiteral("files/%1").arg(m_active));
                meta.insert("updated_at", QDateTime::currentDateTime().toString(
                                                  "yyyy-MM-dd HH:mm:ss"));
                document.insert("_ppocr_meta", meta);
                QString failure;
                const bool saved = PpocrDocument::save(jsonPath(m_active),
                                                       document, &failure);
                const auto selected = m_name;
                m_active.clear();
                m_progress.clear();
                m_cancelling = false;
                refresh(selected);
                if (!saved)
                    QMessageBox::warning(this, ppocrTr("Document Parser"),
                                         failure);
                QTimer::singleShot(0, this, [this] { nextQueued(); });
            });
    connect(m_client, &PpocrServiceClient::serviceProbed, this,
            [this](const QJsonArray& models, const QString& selected,
                   const QString& base, const QString& error) {
                Q_UNUSED(base)
                if (!error.isEmpty()) {
                    // An automatic probe on first show stays silent.
                    if (m_reportProbeFailure)
                        QMessageBox::warning(
                                this, ppocrTr("Document Parser"),
                                ppocrTr("Service offline: %1").arg(error));
                    return;
                }
                const QSignalBlocker blocker(m_model);
                while (m_model->count() > 2) m_model->removeItem(2);
                for (const auto& value : models) {
                    const auto model = value.toObject();
                    const auto id =
                            model.value("model_id").toString().trimmed();
                    if (id.isEmpty() || id == "ppocr_api" ||
                        m_model->findData(id) >= 0)
                        continue;
                    m_model->addItem(model.value("display_name").toString(),
                                     id);
                }
                m_model->setCurrentIndex(qMax(0, m_model->findData(selected)));
                m_settings.insert("pipeline_model", selected);
                saveSettings();
                updateModelComboWidth();
            });
    refresh();
}

PpocrDialog::~PpocrDialog() {
    m_client->disconnect(this);
    m_client->cancel();
}

QIcon PpocrDialog::tinted(const QString& name, const QColor& color) const {
    return pointCloudSvgIcon(name, color);
}

QString PpocrDialog::recordState(const QString& name, QString* error) const {
    const auto document = load(jsonPath(name));
    const auto meta = document.value("_ppocr_meta").toObject();
    if (error) *error = meta.value("error_message").toString();
    auto state = meta.value("status").toString(document.isEmpty() ? "pending"
                                                                  : "parsed");
    if (!QStringList{"pending", "parsed", "error"}.contains(state))
        state = "pending";
    return state;
}

// Upstream result/page-control icon buttons: 26x26 with a 14 px glyph.
// "style" selects the per-widget style sheet; nullptr keeps the button under
// its parent's objectName rule (that rule has no min-width, so the fixed size
// holds).
QPushButton* PpocrDialog::iconButton(const QString& name,
                                     const QString& tip,
                                     const char* objectName,
                                     const QColor& color,
                                     std::function<void()> callback,
                                     const char* style) {
    auto* button = new QPushButton(this);
    button->setObjectName(objectName);
    button->setIcon(ppocrPixmap(name, color, kActionIconSize));
    button->setIconSize(QSize(kActionIconSize, kActionIconSize));
    button->setFixedSize(26, 26);
    button->setToolTip(tip);
    if (style) button->setStyleSheet(ppocrStyle(style, m_dark));
    connect(button, &QPushButton::clicked, this, std::move(callback));
    return button;
}

QWidget* PpocrDialog::buildSidebar() {
    auto* sidebar = new QWidget(this);
    sidebar->setObjectName("PPOCRSidebar");
    sidebar->setFixedWidth(kSidebarWidth);
    sidebar->setStyleSheet(ppocrStyle("sidebar_panel", m_dark));
    auto* layout = new QVBoxLayout(sidebar);
    layout->setContentsMargins(12, 12, 12, 12);
    layout->setSpacing(10);
    auto* import = new QPushButton(ppocrTr("+ New Parsing"), sidebar);
    import->setObjectName("PpocrImport");
    import->setStyleSheet(ppocrStyle("secondary_button", m_dark));
    import->setAutoDefault(false);
    import->setDefault(false);
    connect(import, &QPushButton::clicked, this, [this] {
        confirmImport(QFileDialog::getOpenFileNames(
                this, ppocrTr("New Parsing"), {},
                ppocrTr("Documents (*.bmp *.cif *.gif *.jpeg *.jpg *.png "
                        "*.tif *.tiff *.webp *.pdf)")));
    });
    layout->addWidget(import);
    layout->addWidget(hLine(sidebar, "PPOCRSidebarDivider"));

    auto* toolbarRow = new QHBoxLayout;
    toolbarRow->setContentsMargins(0, 0, 0, 0);
    toolbarRow->setSpacing(8);
    m_tabRecents = new QPushButton(ppocrTr("Recents"), sidebar);
    m_tabRecents->setObjectName("PpocrTabRecents");
    m_tabFavorites = new QPushButton(ppocrTr("Favorites"), sidebar);
    m_tabFavorites->setObjectName("PpocrTabFavorites");
    auto applyTabs = [this] {
        m_tabRecents->setStyleSheet(ppocrStyle(
                m_favorites ? "sidebar_tab" : "sidebar_tab_active", m_dark));
        m_tabFavorites->setStyleSheet(ppocrStyle(
                m_favorites ? "sidebar_tab_active" : "sidebar_tab", m_dark));
    };
    for (auto* tab : {m_tabRecents, m_tabFavorites})
        connect(tab, &QPushButton::clicked, this, [this, tab, applyTabs] {
            m_favorites = tab == m_tabFavorites;
            applyTabs();
            refresh(m_name);
        });
    applyTabs();
    toolbarRow->addWidget(m_tabRecents);
    toolbarRow->addWidget(m_tabFavorites);
    toolbarRow->addStretch();

    auto* actionsRow = new QHBoxLayout;
    actionsRow->setContentsMargins(0, 0, 0, 0);
    actionsRow->setSpacing(2);
    m_search = new QLineEdit(sidebar);
    m_search->setObjectName("PpocrSearch");
    m_search->setPlaceholderText(ppocrTr("Search by Name"));
    m_search->setStyleSheet(ppocrStyle("sidebar_search", m_dark));
    m_search->hide();
    connect(m_search, &QLineEdit::textChanged, this,
            [this] { refresh(m_name); });
    auto* searchButton =
            iconButton(QStringLiteral("search"), QString(), "PpocrSearchToggle",
                       m_textSecondary, [this] {
                           if (!m_search->isHidden()) m_search->clear();
                           m_search->setHidden(!m_search->isHidden());
                       });
    m_filter = new PpocrFilterDialog(this, m_dark);
    QPushButton* filterButton = nullptr;
    filterButton = iconButton(
            QStringLiteral("import-export"), QString(), "PpocrFilterToggle",
            m_textSecondary, [this, filterButton] {
                if (m_filter->isVisible()) {
                    m_filter->hide();
                    return;
                }
                // Upstream opens the popover below the filter button.
                m_filter->move(filterButton->mapToGlobal(
                        QPoint(0, filterButton->height() + 8)));
                m_filter->show();
            });
    for (auto* button : {searchButton, filterButton}) {
        button->setStyleSheet(ppocrStyle("sidebar_icon_button", m_dark));
        actionsRow->addWidget(button);
    }
    toolbarRow->addLayout(actionsRow);
    layout->addLayout(toolbarRow);
    layout->addWidget(m_search);

    m_records = new QListWidget(sidebar);
    m_records->setObjectName("PpocrRecords");
    m_records->setSelectionMode(QAbstractItemView::SingleSelection);
    m_records->setFocusPolicy(Qt::NoFocus);
    m_records->setFrameShape(QFrame::NoFrame);
    m_records->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    // The item widgets paint their own selection highlight.
    m_records->setStyleSheet(
            "QListWidget { background: transparent; border: none; }"
            "QListWidget::item { background: transparent; }");
    layout->addWidget(m_records, 1);
    return sidebar;
}

QWidget* PpocrDialog::buildPreviewPanel() {
    auto* panel = new QWidget(m_splitter);
    panel->setObjectName("PPOCRPreviewPanel");
    panel->setStyleSheet(ppocrStyle("preview_panel", m_dark));
    auto* layout = new QVBoxLayout(panel);
    layout->setContentsMargins(24, 24, 0, 0);
    layout->setSpacing(0);
    auto* title = new QLabel(ppocrTr("Source File"), panel);
    title->setObjectName("PPOCRSourceFileTitle");
    title->setStyleSheet(ppocrStyle("source_file_info", m_dark));
    layout->addWidget(title, 0, Qt::AlignLeft);

    auto* frame = new QFrame(panel);
    frame->setObjectName("PPOCRPreviewFrame");
    frame->setStyleSheet(ppocrStyle("preview_panel", m_dark));
    auto* frameLayout = new QVBoxLayout(frame);
    frameLayout->setContentsMargins(0, 0, 0, 0);
    frameLayout->setSpacing(0);
    auto* info = new QFrame(frame);
    info->setObjectName("PPOCRSourceFileInfoFrame");
    info->setStyleSheet(ppocrStyle("source_file_info", m_dark));
    info->setFixedHeight(44);
    auto* row = new QHBoxLayout(info);
    row->setContentsMargins(11, 0, 11, 0);
    row->setSpacing(0);
    m_fileIcon = new QLabel(info);
    m_fileIcon->setFixedSize(16, 16);
    m_fileName = new QLabel(ppocrTr("No file selected"), info);
    m_fileName->setObjectName("PPOCRSourceFileName");
    m_fileName->setTextInteractionFlags(Qt::TextSelectableByMouse |
                                        Qt::TextSelectableByKeyboard);
    m_fileName->setCursor(Qt::IBeamCursor);
    m_fileSize = new QLabel(info);
    m_fileSize->setObjectName("PPOCRSourceFileSize");
    row->addWidget(m_fileIcon);
    row->addSpacing(6);
    row->addWidget(m_fileName);
    row->addSpacing(18);
    row->addWidget(m_fileSize);
    row->addStretch();
    frameLayout->addWidget(info);
    frameLayout->addWidget(hLine(frame, "PPOCRSourceFileDivider"));

    m_contentFrame = new PpocrContentFrame(frame);
    auto* contentLayout = new QVBoxLayout(m_contentFrame);
    contentLayout->setContentsMargins(0, 0, 0, 0);
    contentLayout->setSpacing(0);
    m_preview = new PpocrPreview(m_contentFrame, m_dark);
    m_preview->setObjectName("PpocrPreview");
    contentLayout->addWidget(m_preview, 1);

    // Floating page control, positioned at the bottom center on resize.
    m_pageControl = new QWidget(m_contentFrame);
    m_pageControl->setObjectName("PageControl");
    m_pageControl->setFixedSize(286, 44);
    m_pageControl->setStyleSheet(ppocrStyle("page_control", m_dark));
    auto* control = new QHBoxLayout(m_pageControl);
    control->setContentsMargins(10, 4, 10, 4);
    control->setSpacing(4);
    m_prevPage =
            iconButton(QStringLiteral("arrow-left"), ppocrTr("Previous Page"),
                       "PpocrPrevious", m_text, [this] {
                           setPage(m_pageNo - 1);
                           renderRightPanel();
                       });
    m_page = new QLineEdit(QStringLiteral("1"), m_pageControl);
    m_page->setObjectName("PpocrPage");
    m_page->setFixedSize(48, 26);
    m_page->setAlignment(Qt::AlignCenter);
    m_page->setValidator(new QIntValidator(1, 9999, m_pageControl));
    connect(m_page, &QLineEdit::editingFinished, this, [this] {
        setPage(m_page->text().toInt());
        renderRightPanel();
    });
    auto* separator = fixedLabel(QStringLiteral("/"), 10, m_pageControl);
    m_pageTotal = new QLabel(QStringLiteral("1"), m_pageControl);
    m_pageTotal->setObjectName("PpocrPageTotal");
    m_pageTotal->setFixedWidth(20);
    m_pageTotal->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    m_nextPage = iconButton(QStringLiteral("arrow-right"), ppocrTr("Next Page"),
                            "PpocrNext", m_text, [this] {
                                setPage(m_pageNo + 1);
                                renderRightPanel();
                            });
    m_resetZoom = iconButton(QStringLiteral("refresh"), ppocrTr("Reset Zoom"),
                             "PpocrResetZoom", m_text,
                             [this] { renderPreviewPage(); });
    control->addWidget(m_prevPage);
    control->addWidget(m_page);
    control->addWidget(separator);
    control->addWidget(m_pageTotal);
    control->addWidget(m_nextPage);
    control->addWidget(controlDivider(m_pageControl));
    control->addWidget(iconButton(QStringLiteral("zoom-out"),
                                  ppocrTr("Zoom Out"), "PpocrZoomOut", m_text,
                                  [this] {
                                      m_preview->zoom(-0.1);
                                      m_resetZoom->setEnabled(true);
                                  }));
    control->addWidget(iconButton(QStringLiteral("zoom-in"), ppocrTr("Zoom In"),
                                  "PpocrZoomIn", m_text, [this] {
                                      m_preview->zoom(0.1);
                                      m_resetZoom->setEnabled(true);
                                  }));
    control->addWidget(controlDivider(m_pageControl));
    control->addWidget(m_resetZoom);

    frameLayout->addWidget(m_contentFrame, 1);
    layout->addWidget(frame, 1);
    return panel;
}

QWidget* PpocrDialog::buildResultPanel() {
    m_resultPanel = new QWidget(m_splitter);
    m_resultPanel->setObjectName("PPOCRResultPanel");
    // Upstream scrolls the cards in a QScrollArea; the cards live in the
    // block list here, so its scrollbar rules are retargeted. The result action
    // buttons keep distinct object names for tests and automation, so their ID
    // selector is retargeted to the container instead.
    m_resultPanel->setStyleSheet(
            ppocrStyle("result_header", m_dark)
                    .replace("QScrollArea#PPOCRResultCardsScrollArea",
                             "QListWidget#PpocrBlocks")
                    .replace("QPushButton#PPOCRResultActionButton",
                             "QFrame#PPOCRResultActionsFrame QPushButton"));
    auto* layout = new QVBoxLayout(m_resultPanel);
    layout->setContentsMargins(0, 24, 24, 0);
    layout->setSpacing(0);

    // The header height equals the "Source File" title height upstream.
    m_modelHeader = new QFrame(m_resultPanel);
    m_modelHeader->setObjectName("PPOCRParsingModelHeader");
    m_modelHeader->setFixedHeight(36);
    auto* modelRow = new QHBoxLayout(m_modelHeader);
    modelRow->setContentsMargins(11, 0, 11, 0);
    modelRow->setSpacing(24);
    m_modelTitle = new QLabel(ppocrTr("Parsing model"), m_modelHeader);
    m_modelTitle->setObjectName("PPOCRParsingModelTitle");
    modelRow->addWidget(m_modelTitle);
    m_model = new QComboBox(m_modelHeader);
    m_model->setObjectName("PpocrModel");
    m_model->setStyleSheet(ppocrStyle("model_combo", m_dark));
    m_model->setCursor(Qt::PointingHandCursor);
    m_model->setInsertPolicy(QComboBox::NoInsert);
    m_model->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    m_model->setMinimumWidth(96);
    m_model->setMaximumWidth(320);
    m_model->setMaxVisibleItems(6);
    modelRow->addWidget(m_model);
    modelRow->addStretch();
    layout->addWidget(m_modelHeader, 0, Qt::AlignLeft);

    auto* info = new QFrame(m_resultPanel);
    info->setObjectName("PPOCRResultInfoFrame");
    info->setFixedHeight(44);
    auto* infoRow = new QHBoxLayout(info);
    infoRow->setContentsMargins(11, 0, 11, 0);
    infoRow->setSpacing(8);
    m_modeDocument = new QPushButton(ppocrTr("Document parsing"), info);
    m_modeJson = new QPushButton(ppocrTr("JSON"), info);
    for (auto* button : {m_modeDocument, m_modeJson}) {
        button->setObjectName("PPOCRResultModeButton");
        button->setCheckable(true);
        button->setAutoExclusive(true);
        button->setIconSize(QSize(kActionIconSize, kActionIconSize));
    }
    m_modeDocument->setChecked(true);
    connect(m_modeDocument, &QPushButton::clicked, this,
            [this] { switchResultMode(false); });
    connect(m_modeJson, &QPushButton::clicked, this,
            [this] { switchResultMode(true); });
    infoRow->addWidget(m_modeDocument);
    infoRow->addWidget(m_modeJson);
    infoRow->addStretch();
    auto* actions = new QFrame(info);
    actions->setObjectName("PPOCRResultActionsFrame");
    actions->setFixedHeight(26);
    auto* actionsRow = new QHBoxLayout(actions);
    actionsRow->setContentsMargins(0, 0, 0, 0);
    actionsRow->setSpacing(2);
    // Result actions are styled by the panel rule only: no per-widget style
    // sheet, so setFixedSize(26, 26) is not overridden by a min-width rule.
    m_parse = iconButton(
            QStringLiteral("refresh"), ppocrTr("Reparse"), "PpocrParse",
            m_textSecondary, [this] { parseCurrent(); }, nullptr);
    m_copy = iconButton(
            QStringLiteral("copy"), ppocrTr("Copy"), "PpocrCopy",
            m_textSecondary, [this] { copyResult(); }, nullptr);
    m_download = iconButton(
            QStringLiteral("download"), ppocrTr("Download"), "PpocrDownload",
            m_textSecondary, [this] { exportResult(); }, nullptr);
    for (auto* button :
         {iconButton(
                  QStringLiteral("settings"), ppocrTr("Settings"),
                  "PpocrSettings", m_textSecondary, [this] { settings(); },
                  nullptr),
          m_parse, m_copy, m_download,
          iconButton(
                  QStringLiteral("network"), ppocrTr("Refresh Service"),
                  "PpocrRefreshService", m_textSecondary,
                  [this] {
                      m_reportProbeFailure = true;
                      probeService();
                  },
                  nullptr)})
        actionsRow->addWidget(button);
    infoRow->addWidget(actions);
    layout->addWidget(info);
    layout->addWidget(hLine(m_resultPanel, "PPOCRResultDivider"));

    auto* documentTab = new QWidget(m_resultPanel);
    documentTab->setObjectName("PPOCRResultDocumentTab");
    auto* documentLayout = new QVBoxLayout(documentTab);
    documentLayout->setContentsMargins(0, 0, 0, 0);
    documentLayout->setSpacing(0);
    m_documentStack = new QStackedWidget(documentTab);
    m_documentStack->setContentsMargins(9, 9, 9, 9);
    m_documentStack->layout()->setSpacing(6);
    m_blocks = new QListWidget(m_documentStack);
    m_blocks->setObjectName("PpocrBlocks");
    m_blocks->setSelectionMode(QAbstractItemView::SingleSelection);
    m_blocks->setFocusPolicy(Qt::NoFocus);
    m_blocks->setFrameShape(QFrame::NoFrame);
    m_blocks->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    // The card widgets paint their own selection highlight.
    m_blocks->setStyleSheet("QListWidget::item { background: transparent; }");
    m_documentStack->addWidget(m_blocks);

    // Upstream PPOCRStatusBanner: title, detail and up to three actions.
    m_bannerWidget = new QFrame(m_documentStack);
    m_bannerWidget->setObjectName("PPOCRStatusBanner");
    m_bannerWidget->setStyleSheet(
            "QFrame { border: none; background: transparent; }");
    auto* bannerLayout = new QVBoxLayout(m_bannerWidget);
    bannerLayout->setContentsMargins(24, 24, 24, 24);
    bannerLayout->setSpacing(12);
    m_bannerTitle = new QLabel(m_bannerWidget);
    m_bannerTitle->setAlignment(Qt::AlignCenter);
    m_bannerTitle->setStyleSheet(ppocrStyle("overlay_label", m_dark));
    m_bannerDescription = new QLabel(m_bannerWidget);
    m_bannerDescription->setWordWrap(true);
    m_bannerDescription->setAlignment(Qt::AlignCenter);
    m_copyLog = new QPushButton(ppocrTr("Copy Log"), m_bannerWidget);
    m_copyLog->setObjectName("PpocrCopyLog");
    m_bannerReparse = new QPushButton(ppocrTr("Reparse"), m_bannerWidget);
    m_bannerReparse->setObjectName("PpocrBannerReparse");
    m_cancel = new QPushButton(ppocrTr("Cancel Parsing"), m_bannerWidget);
    m_cancel->setObjectName("PpocrCancel");
    auto* bannerActions = new QHBoxLayout;
    bannerActions->setSpacing(8);
    bannerActions->addStretch();
    for (auto* button : {m_copyLog, m_bannerReparse, m_cancel}) {
        button->setStyleSheet(ppocrStyle("chip_button", m_dark));
        bannerActions->addWidget(button);
    }
    bannerActions->addStretch();
    connect(m_copyLog, &QPushButton::clicked, this,
            [this] { QApplication::clipboard()->setText(m_bannerDetail); });
    connect(m_bannerReparse, &QPushButton::clicked, this,
            [this] { parseCurrent(); });
    connect(m_cancel, &QPushButton::clicked, this, [this] {
        m_queue.clear();
        m_client->cancel();
        m_cancelling = true;
        renderRightPanel();
    });
    bannerLayout->addStretch();
    bannerLayout->addWidget(m_bannerTitle);
    bannerLayout->addWidget(m_bannerDescription);
    bannerLayout->addLayout(bannerActions);
    bannerLayout->addStretch();
    m_documentStack->addWidget(m_bannerWidget);
    documentLayout->addWidget(m_documentStack);

    m_contentStack = new QStackedWidget(m_resultPanel);
    m_contentStack->setObjectName("PPOCRResultContentStack");
    m_contentStack->setContentsMargins(9, 9, 9, 9);
    m_contentStack->layout()->setSpacing(6);
    m_contentStack->addWidget(documentTab);
    m_json = new QPlainTextEdit(m_contentStack);
    m_json->setObjectName("PPOCRResultJsonViewer");
    m_json->setReadOnly(true);
    m_contentStack->addWidget(m_json);
    layout->addWidget(m_contentStack, 1);
    switchResultMode(false);
    return m_resultPanel;
}

QString PpocrDialog::jsonPath(const QString& name) const {
    return m_root + "/jsons/" + name + ".json";
}

QJsonObject PpocrDialog::load(const QString& path) const {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return QJsonDocument::fromJson(file.readAll()).object();
}

bool PpocrDialog::saveCurrent() {
    if (m_name.isEmpty()) return false;
    auto meta = m_document.value("_ppocr_meta").toObject();
    meta.insert("status", "parsed");
    meta.insert("source_path", QStringLiteral("files/%1").arg(m_name));
    meta.insert("updated_at",
                QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss"));
    m_document.insert("_ppocr_meta", meta);
    QString error;
    if (!PpocrDocument::save(jsonPath(m_name), m_document, &error)) {
        QMessageBox::warning(this, ppocrTr("Document Parser"), error);
        return false;
    }
    return true;
}

int PpocrDialog::pageCount() const {
    const int pages = m_document.value("layoutParsingResults").toArray().size();
    if (pages > 0) return pages;
    if (!isPdf(m_name)) return 1;
    // Upstream lists the rendered PDF pages; count the page render cache.
    int count = 0;
    while (QFileInfo::exists(pageImagePath(m_root, m_name, count + 1))) ++count;
    return qMax(1, count);
}

void PpocrDialog::refresh(const QString& selected) {
    const QSignalBlocker blocked(m_records);
    if (auto* item = m_records->currentItem()) {
        if (item->data(Qt::UserRole).isValid())
            static_cast<PpocrRecentItem*>(m_records->itemWidget(item))
                    ->setSelected(false);
    }
    m_records->clear();
    const auto favorites = m_state.value("favorites").toArray();
    const auto files =
            QDir(m_root + "/files")
                    .entryInfoList(QDir::Files,
                                   m_filter->sort->currentData() == "oldest"
                                           ? QDir::Time | QDir::Reversed
                                           : QDir::Time);
    const PpocrTheme theme = ppocrTheme(m_dark);
    QVector<QWidget*> widgets;
    for (const auto& file : files) {
        if (!isSupported(file)) continue;
        const auto name = file.fileName();
        if (m_filter->type->currentData() != "all" &&
            m_filter->type->currentData() != (isPdf(name) ? "pdf" : "image"))
            continue;
        if (!name.contains(m_search->text(), Qt::CaseInsensitive) ||
            (m_favorites && !favorites.contains(name)))
            continue;
        QString error;
        const auto state = recordState(name, &error);
        if (!m_filter->status->currentData().toString().isEmpty() &&
            m_filter->status->currentData() != state)
            continue;
        // Upstream PPOCRRecentListItemWidget inside a 64 px item.
        auto* item = new QListWidgetItem(m_records);
        item->setData(Qt::UserRole, name);
        item->setSizeHint(QSize(0, 64));
        auto* widget = new PpocrRecentItem(
                name, isPdf(name), favorites.contains(name), state,
                file.lastModified().toString("yyyy-MM-dd HH:mm"), theme,
                m_records->viewport());
        widget->deleteRequested = [this, name] { deleteRecord(name); };
        widget->favoriteToggled = [this, name] { toggleFavorite(name); };
        m_records->setItemWidget(item, widget);
        widgets.append(widget);
        if (name == selected) m_records->setCurrentItem(item);
    }
    if (!m_records->currentItem() && m_records->count())
        m_records->setCurrentRow(0);
    // Upstream tail item: "No More Data" below the records, "No Data" when
    // the list is empty. It is never selectable.
    auto* tail = new QListWidgetItem(m_records);
    tail->setFlags(Qt::NoItemFlags);
    tail->setSizeHint(QSize(0, 48));
    auto* tailLabel = new QLabel(
            widgets.isEmpty() ? ppocrTr("No Data") : ppocrTr("No More Data"),
            m_records->viewport());
    tailLabel->setAlignment(Qt::AlignCenter);
    tailLabel->setStyleSheet(QString("QLabel { color: %1; padding: 12px 0px; }")
                                     .arg(m_textSecondary.name()));
    m_records->setItemWidget(tail, tailLabel);
    selectRecord();
}

void PpocrDialog::selectRecord() {
    for (int i = 0; i < m_records->count(); ++i) {
        auto* item = m_records->item(i);
        if (item->data(Qt::UserRole).isValid())
            static_cast<PpocrRecentItem*>(m_records->itemWidget(item))
                    ->setSelected(item == m_records->currentItem());
    }
    m_name = m_records->currentItem()
                     ? m_records->currentItem()->data(Qt::UserRole).toString()
                     : QString();
    m_document = m_name.isEmpty() ? QJsonObject() : load(jsonPath(m_name));
    render();
}

void PpocrDialog::selectBlock(const QString& key) {
    for (int i = 0; i < m_blocks->count(); ++i)
        if (m_blocks->item(i)->data(Qt::UserRole).toString() == key) {
            m_blocks->setCurrentRow(i);
            m_blocks->scrollToItem(m_blocks->item(i));
            return;
        }
}

void PpocrDialog::toggleFavorite(const QString& name) {
    auto values = m_state.value("favorites").toArray();
    if (values.contains(name)) {
        for (int i = values.size() - 1; i >= 0; --i)
            if (values[i] == name) values.removeAt(i);
    } else {
        values.append(name);
    }
    m_state.insert("favorites", values);
    QString error;
    if (!PpocrDocument::save(m_root + "/ui_state.json", m_state, &error))
        QMessageBox::warning(this, ppocrTr("Document Parser"), error);
    refresh(m_name);
}

void PpocrDialog::deleteRecord(const QString& name) {
    if (name == m_active || m_queue.contains(name)) return;
    if (QMessageBox::question(
                this, ppocrTr("Delete File"),
                ppocrTr("Are you sure you want to delete this file? This "
                        "action cannot be undone and will remove all "
                        "associated data.") +
                        "\n\n" + name,
                QMessageBox::Yes | QMessageBox::No,
                QMessageBox::No) != QMessageBox::Yes)
        return;
    const bool removed = QFile::remove(m_root + "/files/" + name);
    QFile::remove(jsonPath(name));
    if (isPdf(name))
        QDir(m_root + "/files/__PDF_" + QFileInfo(name).completeBaseName())
                .removeRecursively();
    if (!removed)
        QMessageBox::warning(this, ppocrTr("Document Parser"),
                             ppocrTr("Could not delete source file"));
    if (m_name == name) m_name.clear();
    refresh();
}

void PpocrDialog::render() {
    ++m_renderGeneration;
    m_editor = nullptr;
    m_pageNo = 1;
    // Cards and overlays derive from the current document (an edit commits
    // into m_document before rendering), never from a stale block snapshot.
    m_blocksData = PpocrDocument::blocks(m_document);
    const QFileInfo source(m_root + "/files/" + m_name);
    m_fileIcon->setPixmap(
            m_name.isEmpty()
                    ? QPixmap()
                    : ppocrPixmap(isPdf(m_name) ? "pdf" : "image", m_text, 16));
    m_fileName->setText(m_name.isEmpty() ? ppocrTr("No file selected")
                                         : m_name);
    m_fileSize->setText(m_name.isEmpty() ? QString()
                                         : formatSize(source.size()));
    renderPreviewPage();
    updatePageControl();
    renderRightPanel();
}

void PpocrDialog::renderPreviewPage() {
    QImage image;
    m_preview->setToolTip(QString());
    if (!m_name.isEmpty()) {
        QString path = m_root + "/files/" + m_name;
        if (isPdf(m_name)) {
            QString error;
            const auto pages = PpocrDocument::ensurePdfPages(path, &error);
            path = pages.value(m_pageNo - 1);
            m_preview->setToolTip(error);
        }
        if (!path.isEmpty()) {
            QImageReader reader(path);
            reader.setAutoTransform(true);
            image = reader.read();
        }
    }
    auto blocks = m_blocksData;
    const auto pages = m_document.value("layoutParsingResults").toArray();
    if (!image.isNull() && m_pageNo <= pages.size()) {
        const auto dimensions =
                pages[m_pageNo - 1].toObject().value("prunedResult").toObject();
        const double width = dimensions.value("width").toDouble(image.width());
        const double height =
                dimensions.value("height").toDouble(image.height());
        if (width > 0 && height > 0)
            for (auto& block : blocks)
                for (auto& point : block.polygon)
                    point = QPointF(point.x() * image.width() / width,
                                    point.y() * image.height() / height);
    }
    m_preview->showPage(image, blocks, m_pageNo - 1);
    if (m_blocks->currentItem())
        m_preview->highlight(
                m_blocks->currentItem()->data(Qt::UserRole).toString());
    m_resetZoom->setEnabled(false);
}

void PpocrDialog::setPage(int page) {
    m_pageNo = qBound(1, page, qMax(1, pageCount()));
    renderPreviewPage();
    updatePageControl();
}

void PpocrDialog::rebuildCards() {
    ++m_cardsGeneration;
    const QString keep =
            m_blocks->currentItem()
                    ? m_blocks->currentItem()->data(Qt::UserRole).toString()
                    : QString();
    m_editor = nullptr;
    const bool pdf = isPdf(m_name);
    int lastPage = -1;
    int pageRow = -1;
    {
        const QSignalBlocker blocked(m_blocks);
        m_blocks->clear();
        for (const auto& block : m_blocksData) {
            // Upstream inserts a page divider before each new PDF page.
            if (pdf && block.page != lastPage) {
                addPageDivider(block.page + 1);
                lastPage = block.page;
            }
            if (pdf && pageRow < 0 && block.page == m_pageNo - 1)
                pageRow = m_blocks->count();
            addCard(block);
        }
        if (!keep.isEmpty())
            selectBlock(keep);
        else if (pageRow >= 0)
            m_blocks->scrollToItem(m_blocks->item(pageRow));
    }
    updateCardSelection();
}

void PpocrDialog::addCard(const PpocrDocument::Block& block) {
    const quint64 generation = m_cardsGeneration;
    auto* item = new QListWidgetItem(m_blocks);
    item->setData(Qt::UserRole, block.key);
    item->setData(Qt::UserRole + 1, block.text);
    auto* card =
            new PpocrBlockCard(block, ppocrTheme(m_dark), m_blocks->viewport());
    item->setSizeHint(QSize(0, card->sizeHint().height()));
    card->copyRequested = [this](const QString& key) {
        selectBlock(key);
        copyResult();
    };
    card->correctRequested = [this](const QString& key) { editBlock(key); };
    // A refresh deletes the item before the card; ignore late layout growth.
    card->geometryChanged = [this, item, card, generation] {
        if (generation != m_cardsGeneration) return;
        const int height = card->sizeHint().height();
        if (item->sizeHint().height() != height)
            item->setSizeHint(QSize(0, height));
    };
    m_blocks->setItemWidget(item, card);
}

void PpocrDialog::addPageDivider(int page) {
    auto* item = new QListWidgetItem(m_blocks);
    item->setFlags(Qt::NoItemFlags);
    item->setSizeHint(QSize(0, 28));
    auto* divider = new QWidget(m_blocks->viewport());
    divider->setObjectName("PPOCRPageDivider");
    auto* layout = new QHBoxLayout(divider);
    layout->setContentsMargins(8, 10, 8, 10);
    layout->setSpacing(10);
    auto* left = new QFrame(divider);
    left->setObjectName("PPOCRPageDividerLineLeft");
    auto* label = new QLabel(ppocrTr("Page %1").arg(page), divider);
    label->setObjectName("PPOCRPageDividerText");
    label->setAlignment(Qt::AlignCenter);
    auto* right = new QFrame(divider);
    right->setObjectName("PPOCRPageDividerLineRight");
    layout->addWidget(left, 1);
    layout->addWidget(label);
    layout->addWidget(right, 1);
    m_blocks->setItemWidget(item, divider);
}

void PpocrDialog::renderRightPanel() {
    m_json->setPlainText(
            m_document.isEmpty()
                    ? QString()
                    : QString::fromUtf8(QJsonDocument(m_document).toJson()));
    if (m_name.isEmpty()) {
        setBanner(Banner::Empty,
                  ppocrTr("Use New Parsing to import images or PDFs."));
    } else {
        QString error;
        const auto state = recordState(m_name, &error);
        if (state == "error")
            setBanner(Banner::Error,
                      error.isEmpty() ? ppocrTr("Parsing failed.") : error);
        else if (state == "pending" || m_name == m_active ||
                 m_queue.contains(m_name))
            setBanner(m_name == m_active ? Banner::Parsing : Banner::Pending,
                      m_name == m_active
                              ? m_cancelling
                                        ? ppocrTr("Cancelling parsing task. "
                                                  "Waiting for current step "
                                                  "to finish.")
                                        : (m_progress.isEmpty()
                                                   ? ppocrTr("Parsing is "
                                                             "running for "
                                                             "this file.")
                                                   : m_progress)
                              : (m_queue.contains(m_name)
                                         ? ppocrTr("Waiting in the parsing "
                                                   "queue.")
                                         : ppocrTr("Waiting to parse this "
                                                   "file.")));
        else
            setBanner(Banner::Parsed, {});
    }
    if (m_banner == Banner::Parsed)
        rebuildCards();
    else {
        // Only the banner is visible; drop stale cards and editors.
        const QSignalBlocker blocked(m_blocks);
        m_blocks->clear();
        m_editor = nullptr;
    }
    updateActions();
}

void PpocrDialog::updateActions() {
    m_parse->setEnabled(!m_name.isEmpty());
    m_copy->setEnabled(!m_name.isEmpty() &&
                       (m_jsonMode ? !m_json->toPlainText().trimmed().isEmpty()
                                   : !m_blocksData.isEmpty()));
    m_download->setEnabled(!m_name.isEmpty() && !m_document.isEmpty());
}

void PpocrDialog::updateCardSelection() {
    const QString key =
            m_blocks->currentItem()
                    ? m_blocks->currentItem()->data(Qt::UserRole).toString()
                    : QString();
    if (!key.isEmpty())
        // Selecting a card of another page shows that page (upstream
        // on_card_selected). The cards are not rebuilt here.
        for (const auto& block : m_blocksData)
            if (block.key == key && block.page + 1 != m_pageNo) {
                setPage(block.page + 1);
                break;
            }
    m_preview->highlight(key);
    for (int i = 0; i < m_blocks->count(); ++i)
        if (auto* card = dynamic_cast<PpocrBlockCard*>(
                    m_blocks->itemWidget(m_blocks->item(i))))
            card->setSelected(
                    m_blocks->item(i)->data(Qt::UserRole).toString() == key);
}

void PpocrDialog::setBanner(Banner banner, const QString& description) {
    m_banner = banner;
    m_bannerDetail = description;
    applyBanner();
}

void PpocrDialog::applyBanner() {
    m_documentStack->setCurrentWidget(m_banner == Banner::Parsed
                                              ? static_cast<QWidget*>(m_blocks)
                                              : m_bannerWidget);
    m_copyLog->setVisible(m_banner == Banner::Error);
    m_bannerReparse->setVisible(m_banner == Banner::Error);
    m_cancel->setVisible(m_banner == Banner::Parsing ||
                         (m_banner == Banner::Pending && m_client->busy()));
    m_cancel->setEnabled(!m_cancelling);
    m_bannerTitle->setText(m_banner == Banner::Error ? ppocrTr("Parsing Failed")
                                                     : ppocrTr("Parsing"));
    QString text = m_bannerDetail;
    // Upstream appends an animated dot suffix to the running text.
    if (m_banner == Banner::Parsing && m_pendingDots)
        text += QStringLiteral(" ") + QString(m_pendingDots, '.');
    m_bannerDescription->setText(text);
    if (m_banner == Banner::Parsing && !text.isEmpty()) {
        if (!m_pendingTimer->isActive()) m_pendingTimer->start();
    } else {
        m_pendingTimer->stop();
        m_pendingDots = 0;
    }
}

void PpocrDialog::updatePageControl() {
    const int total = qMax(1, pageCount());
    m_prevPage->setEnabled(total > 1 && m_pageNo > 1);
    m_nextPage->setEnabled(total > 1 && m_pageNo < total);
    m_page->setEnabled(total > 1);
    const QSignalBlocker blocked(m_page);
    m_page->setText(QString::number(m_pageNo));
    m_pageTotal->setText(QString::number(total));
}

void PpocrDialog::updatePageControlPosition() {
    if (!m_contentFrame || !m_pageControl) return;
    const int hostWidth = m_contentFrame->width();
    const int hostHeight = m_contentFrame->height();
    if (hostWidth <= 0 || hostHeight <= 0) return;
    m_pageControl->move(
            qMax(0, (hostWidth - m_pageControl->width()) / 2),
            qMax(0, hostHeight - m_pageControl->height() - kPageControlGap));
    m_pageControl->raise();
}

void PpocrDialog::updateModelComboWidth() {
    m_model->updateGeometry();
    const QFontMetrics metrics(m_model->font());
    int content = 0;
    for (int i = 0; i < m_model->count(); ++i)
        content =
                qMax(content, QTCOMPAT_FONTMETRICS_WIDTH(
                                      metrics, m_model->itemText(i).trimmed()));
    content = qMax(content, QTCOMPAT_FONTMETRICS_WIDTH(
                                    metrics, m_model->currentText().trimmed()));
    int target = qMax(qMax(content + 28, m_model->minimumSizeHint().width()),
                      m_model->sizeHint().width());
    if (m_model->view()) {
        const int column = m_model->view()->sizeHintForColumn(0);
        if (column > 0) target = qMax(target, column + 28);
    }
    const int host = m_resultPanel->width() > 0 ? m_resultPanel->width()
                                                : m_modelHeader->width();
    const QLayout* headerLayout = m_modelHeader->layout();
    const int available =
            host -
            (headerLayout ? headerLayout->contentsMargins().left() +
                                    headerLayout->contentsMargins().right() +
                                    headerLayout->spacing()
                          : 0) -
            m_modelTitle->sizeHint().width() - 12;
    target = qMax(96, qMin(qMin(520, target), qMax(96, available)));
    m_model->setFixedWidth(target);
    m_model->view()->setMinimumWidth(target);
    m_model->view()->setTextElideMode(Qt::ElideNone);
}

void PpocrDialog::enforceSplitterRatio() {
    if (!m_splitter || m_resizingSplitter) return;
    const auto sizes = m_splitter->sizes();
    if (sizes.size() < 2) return;
    const int total = sizes[0] + sizes[1];
    if (total <= 0) return;
    const int minimum = int(total * kMinSplitRatio);
    if (sizes[0] >= minimum && sizes[1] >= minimum) return;
    int left = sizes[0], right = sizes[1];
    if (left < minimum) {
        left = minimum;
        right = total - left;
    }
    if (right < minimum) {
        right = minimum;
        left = total - right;
    }
    m_resizingSplitter = true;
    m_splitter->setSizes({left, right});
    m_resizingSplitter = false;
}

void PpocrDialog::switchResultMode(bool json) {
    m_jsonMode = json;
    m_contentStack->setCurrentWidget(json ? static_cast<QWidget*>(m_json)
                                          : m_contentStack->widget(0));
    m_modeDocument->setChecked(!json);
    m_modeJson->setChecked(json);
    // Upstream tints the active mode icon with the text color.
    m_modeDocument->setIcon(tinted(QStringLiteral("document"),
                                   json ? m_textSecondary : m_text));
    m_modeJson->setIcon(
            tinted(QStringLiteral("json"), json ? m_text : m_textSecondary));
    updateActions();
}

void PpocrDialog::copyResult() {
    QString text;
    if (m_jsonMode)
        text = m_json->toPlainText();
    else if (m_blocks->currentItem())
        text = m_blocks->currentItem()->data(Qt::UserRole + 1).toString();
    if (text.isEmpty()) text = PpocrDocument::markdown(m_document);
    QApplication::clipboard()->setText(text);
}

void PpocrDialog::parseCurrent() {
    if (m_name.isEmpty() || m_name == m_active) return;
    startParsing({m_name});
}

void PpocrDialog::startParsing(const QStringList& names) {
    if (m_client->busy()) return;
    if (names.isEmpty()) return;
    if (m_model->currentIndex() < 2 &&
        m_settings.value("api_key").toString().trimmed().isEmpty()) {
        settings();
        if (m_settings.value("api_key").toString().trimmed().isEmpty()) return;
    }
    m_queue = names;
    m_cancelling = false;
    nextQueued();
}

void PpocrDialog::confirmImport(const QStringList& paths) {
    if (paths.isEmpty()) return;
    QMessageBox question(QMessageBox::Question, ppocrTr("Confirm Parsing"),
                         ppocrTr("Start parsing selected files?"),
                         QMessageBox::Ok | QMessageBox::Cancel, this);
    question.setDefaultButton(QMessageBox::Cancel);
    question.setEscapeButton(QMessageBox::Cancel);
    QStringList preview;
    for (const auto& path : paths.mid(0, 5))
        preview.append(QFileInfo(path).fileName());
    if (paths.size() > 5)
        preview.append(ppocrTr("...and %1 more").arg(paths.size() - 5));
    question.setInformativeText(preview.join('\n'));
    question.button(QMessageBox::Ok)->setText(ppocrTr("Start Parsing"));
    if (question.exec() == QMessageBox::Ok) startParsing(importFiles(paths));
}

QStringList PpocrDialog::importFiles(const QStringList& paths) {
    QStringList imported;
    for (const auto& path : paths) {
        const QFileInfo source(path);
        if (!kSupportedSuffixes.contains(source.suffix().toLower())) continue;
        QString name = source.fileName();
        int copy = 1;
        while (QFileInfo::exists(m_root + "/files/" + name))
            name = source.completeBaseName() +
                   QStringLiteral("_%1.").arg(copy++) + source.suffix();
        if (!QFile::copy(path, m_root + "/files/" + name)) {
            QMessageBox::warning(this, ppocrTr("Document Parser"),
                                 ppocrTr("Cannot import %1").arg(path));
            continue;
        }
        imported.append(name);
    }
    refresh(imported.isEmpty() ? m_name : imported.first());
    return imported;
}

void PpocrDialog::nextQueued() {
    if (m_client->busy() || m_queue.isEmpty()) return;
    m_active = m_queue.takeFirst();
    PpocrServiceClient::Settings settings;
    settings.apiKey = m_settings.value("api_key").toString();
    settings.model = m_model->currentData().toString();
    if (m_model->currentIndex() < 2)
        settings.model = settings.model.section(':', 1);
    settings.jobsUrl = QUrl(
            m_settings.value("api_url").toString(settings.jobsUrl.toString()));
    m_progress.clear();
    if (m_model->currentIndex() < 2) {
        m_client->parseFile(m_root + "/files/" + m_active, settings);
    } else {
        const auto configured =
                m_settings.value("remote_server_settings").toObject();
        PpocrServiceClient::RemoteSettings remote;
        remote.serverUrl =
                configured.value("server_url").toString(remote.serverUrl);
        remote.apiKey = configured.value("api_key").toString();
        remote.timeoutMs = configured.value("timeout").toInt(180) * 1000;
        remote.documentTimeoutMs =
                configured.value("document_timeout").toInt(3600) * 1000;
        m_client->parseRemoteFile(m_root + "/files/" + m_active, remote,
                                  settings.model);
    }
    // The request is already running, so the record shows the parsing banner.
    refresh(m_name);
}

void PpocrDialog::editBlock(const QString& key) {
    if (key.isEmpty() || m_name == m_active) return;
    QListWidgetItem* item = nullptr;
    QString original, label, imagePath;
    for (int i = 0; i < m_blocks->count() && !item; ++i)
        if (m_blocks->item(i)->data(Qt::UserRole).toString() == key)
            item = m_blocks->item(i);
    if (!item) return;
    original = item->data(Qt::UserRole + 1).toString();
    for (const auto& block : m_blocksData)
        if (block.key == key) {
            label = block.label;
            if (!block.imagePath.isEmpty())
                imagePath = QDir(m_root).filePath(block.imagePath);
            break;
        }
    // Replace only this block with an inline editor. A refresh or source
    // switch invalidates its callbacks before the old widget is deleted.
    if (m_editor) render();
    item = nullptr;  // render() rebuilt the list; the old item is gone.
    for (int i = 0; i < m_blocks->count() && !item; ++i)
        if (m_blocks->item(i)->data(Qt::UserRole).toString() == key)
            item = m_blocks->item(i);
    if (!item) return;
    if (auto* card = dynamic_cast<PpocrBlockCard*>(m_blocks->itemWidget(item)))
        card->geometryChanged = {};
    auto* latex =
            PpocrLatexPreview::isFormula(label)
                    ? new PpocrLatexBlockEditor(original, m_blocks->viewport())
                    : nullptr;
    auto* table = !latex && PpocrTable::isTable(label, original)
                          ? new PpocrTableEditor(original, m_blocks->viewport())
                          : nullptr;
    auto* rich = (latex || table)
                         ? nullptr
                         : new PpocrRichTextEditor(
                                   original, m_blocks->viewport(), imagePath);
    QWidget* editor = latex   ? static_cast<QWidget*>(latex)
                      : table ? static_cast<QWidget*>(table)
                              : static_cast<QWidget*>(rich);
    m_editor = editor;
    const auto generation = m_renderGeneration;
    const auto source = m_name;
    const auto current = [this, editor, generation, source]() {
        return m_editor == editor && generation == m_renderGeneration &&
               source == m_name && m_name != m_active;
    };
    const auto save = [this, current, key](const QString& value) {
        if (current()) commitBlockEdit(key, value);
    };
    const auto cancel = [this, current, key]() {
        if (!current()) return;
        render();
        selectBlock(key);
    };
    const auto geometry = [current, item, editor]() {
        if (!current()) return;
        const QSize size(0, editor->sizeHint().height());
        if (item->sizeHint() != size) item->setSizeHint(size);
    };
    if (latex) {
        connect(latex, &PpocrLatexBlockEditor::saveRequested, this, save);
        connect(latex, &PpocrLatexBlockEditor::cancelRequested, this, cancel);
        connect(latex, &PpocrLatexBlockEditor::geometryChanged, this, geometry);
    } else if (table) {
        connect(table, &PpocrTableEditor::saveRequested, this, save);
        connect(table, &PpocrTableEditor::cancelRequested, this, cancel);
        connect(table, &PpocrTableEditor::geometryChanged, this, geometry);
    } else {
        connect(rich, &PpocrRichTextEditor::saveRequested, this, save);
        connect(rich, &PpocrRichTextEditor::cancelRequested, this, cancel);
        connect(rich, &PpocrRichTextEditor::geometryChanged, this, geometry);
    }
    item->setText({});
    item->setSizeHint(QSize(0, editor->sizeHint().height()));
    m_blocks->setItemWidget(item, editor);
    m_blocks->setCurrentItem(item);
    m_blocks->scrollToItem(item);
    editor->show();
}

void PpocrDialog::commitBlockEdit(const QString& key, const QString& text) {
    auto updated = m_document;
    if (!PpocrDocument::edit(&updated, key, text)) return;
    const auto previous = m_document;
    m_document = updated;
    if (!saveCurrent()) {
        m_document = previous;
        return;
    }
    render();
    selectBlock(key);
}

void PpocrDialog::settings() {
    QDialog dialog(this);
    dialog.setObjectName("PpocrApiSettings");
    dialog.setWindowTitle(ppocrTr("PPOCR API Settings"));
    dialog.setMinimumWidth(600);
    QFormLayout layout(&dialog);
    QLineEdit key(m_settings.value("api_key").toString(), &dialog);
    key.setObjectName("PpocrApiKey");
    key.setEchoMode(QLineEdit::Password);
    QLineEdit url(m_settings.value("api_url").toString(
                          PpocrServiceClient::Settings().jobsUrl.toString()),
                  &dialog);
    url.setObjectName("PpocrApiUrl");
    layout.addRow(ppocrTr("Jobs URL"), &url);
    layout.addRow(ppocrTr("API key"), &key);
    const auto remote = m_settings.value("remote_server_settings").toObject();
    QLineEdit server(
            remote.value("server_url").toString("http://127.0.0.1:8000"),
            &dialog);
    server.setObjectName("PpocrServerUrl");
    QLineEdit token(remote.value("api_key").toString(), &dialog);
    token.setObjectName("PpocrServerToken");
    token.setEchoMode(QLineEdit::Password);
    QSpinBox timeout(&dialog);
    timeout.setObjectName("PpocrServerTimeout");
    timeout.setRange(1, 3600);
    timeout.setValue(remote.value("timeout").toInt(180));
    timeout.setSuffix(ppocrTr(" s"));
    layout.addRow(ppocrTr("Remote server URL"), &server);
    layout.addRow(ppocrTr("Remote server token (optional)"), &token);
    layout.addRow(ppocrTr("Remote timeout"), &timeout);
    QPushButton save(ppocrTr("Save"), &dialog);
    save.setObjectName("PpocrSettingsSave");
    layout.addRow(&save);
    connect(&save, &QPushButton::clicked, &dialog, &QDialog::accept);
    if (dialog.exec() != QDialog::Accepted) return;
    m_settings.insert("api_key", key.text().trimmed());
    if (m_model->currentIndex() < 2)
        m_settings.insert("api_model",
                          m_model->currentData().toString().section(':', 1));
    QJsonObject remoteSettings;
    remoteSettings.insert("server_url", server.text().trimmed());
    remoteSettings.insert("api_key", token.text().trimmed());
    remoteSettings.insert("timeout", timeout.value());
    m_settings.insert("remote_server_settings", remoteSettings);
    if (!url.text().trimmed().isEmpty())
        m_settings.insert("api_url", url.text().trimmed());
    m_settings.insert("api_mode", "async_jobs");
    saveSettings();
}

void PpocrDialog::saveSettings() {
    QString error;
    if (!PpocrDocument::save(m_root + "/api_settings.json", m_settings, &error))
        QMessageBox::warning(this, ppocrTr("Document Parser"), error);
    QFile::setPermissions(m_root + "/api_settings.json",
                          QFileDevice::ReadOwner | QFileDevice::WriteOwner);
}

void PpocrDialog::probeService() {
    if (m_client->busy()) return;
    const auto configured =
            m_settings.value("remote_server_settings").toObject();
    PpocrServiceClient::RemoteSettings remote;
    remote.serverUrl =
            configured.value("server_url").toString(remote.serverUrl);
    remote.apiKey = configured.value("api_key").toString();
    remote.timeoutMs = configured.value("timeout").toInt(180) * 1000;
    remote.documentTimeoutMs =
            configured.value("document_timeout").toInt(3600) * 1000;
    m_client->probeService(remote, m_model->currentData().toString());
}

void PpocrDialog::exportResult() {
    if (m_document.isEmpty()) return;
    if (!m_jsonMode) {
        auto path = QFileDialog::getSaveFileName(
                this, ppocrTr("Download Document Parsing"),
                QFileInfo(m_name).completeBaseName() + "_document_parsing.zip",
                ppocrTr("ZIP Files (*.zip)"));
        if (path.isEmpty()) return;
        if (!path.endsWith(".zip", Qt::CaseInsensitive)) path += ".zip";
        QStringList pagePaths;
        if (!isPdf(m_name))
            pagePaths.append(m_root + "/files/" + m_name);
        else
            for (int p = 1, n = m_document.value("layoutParsingResults")
                                        .toArray()
                                        .size();
                 p <= n; ++p) {
                const QString rendered = pageImagePath(m_root, m_name, p);
                pagePaths.append(QFileInfo::exists(rendered) ? rendered
                                                             : QString());
            }
        QString error;
        if (!PpocrDocument::exportBundle(m_document, m_root, pagePaths, path,
                                         &error))
            QMessageBox::warning(this, ppocrTr("Document Parser"), error);
        return;
    }
    const auto path = QFileDialog::getSaveFileName(
            this, ppocrTr("Download result"), m_name + ".json",
            ppocrTr("JSON (*.json)"));
    if (path.isEmpty()) return;
    QSaveFile file(path);
    const auto bytes = QJsonDocument(m_document).toJson();
    if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() ||
        !file.commit())
        QMessageBox::warning(this, ppocrTr("Document Parser"),
                             file.errorString());
}

void PpocrDialog::dragEnterEvent(QDragEnterEvent* event) {
    if (event->mimeData()->hasUrls()) event->acceptProposedAction();
}

void PpocrDialog::dropEvent(QDropEvent* event) {
    QStringList paths;
    for (const auto& url : event->mimeData()->urls())
        if (url.isLocalFile()) paths.append(url.toLocalFile());
    confirmImport(paths);
    event->acceptProposedAction();
}

void PpocrDialog::resizeEvent(QResizeEvent* event) {
    QDialog::resizeEvent(event);
    enforceSplitterRatio();
    updatePageControlPosition();
    updateModelComboWidth();
}

void PpocrDialog::showEvent(QShowEvent* event) {
    QDialog::showEvent(event);
    QTimer::singleShot(0, this, [this] {
        enforceSplitterRatio();
        updatePageControlPosition();
        updateModelComboWidth();
    });
    // Upstream re-measures once more after the first layout pass has settled
    // the combo view column width.
    QTimer::singleShot(60, this, [this] { updateModelComboWidth(); });
    // Upstream refresh_service_state() at init; stays silent when offline.
    if (!m_probed) {
        m_probed = true;
        m_reportProbeFailure = false;
        probeService();
    }
}

void PpocrDialog::closeEvent(QCloseEvent* event) {
    m_queue.clear();
    m_client->cancel();
    QDialog::closeEvent(event);
}
