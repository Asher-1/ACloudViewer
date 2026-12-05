// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Upstream widgets/image_tags_widget.py port: flow-layout tag chips with
// inline round action buttons, inline add/edit editors and a batch mode.

#include "AnnotationImageTags.h"

#include <QtCompat.h>

#include <QApplication>
#include <QClipboard>
#include <QDrag>
#include <QDragEnterEvent>
#include <QDragLeaveEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QFile>
#include <QFocusEvent>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QMessageBox>
#include <QMimeData>
#include <QPainter>
#include <QPushButton>
#include <QResizeEvent>
#include <QScrollArea>
#include <QScrollBar>
#include <QSvgRenderer>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidgetItem>
#include <optional>

#include "AnnotationPopup.h"

namespace {
constexpr char kTagMimeType[] = "application/x-xanylabeling-image-tag";
constexpr int kTagHeight = 28;
constexpr int kTagSpacing = 6;
constexpr int kTagMaxRows = 3;
constexpr int kTagRadius = kTagHeight / 2;
constexpr int kTagCloseSize = 12;

QString tagResourcePath(const QString& name) {
    return QStringLiteral(":/CC/plugin/qAnyLabeling/images/") + name;
}

// Upstream utils/qt.py:new_icon -- substitute currentColor with the active
// text color and rasterize at 96x96 so QIcon downsamples a crisp glyph.
QIcon tagIcon(const QString& name, const QWidget* context) {
    QFile svg(tagResourcePath(name + QStringLiteral(".svg")));
    if (svg.open(QIODevice::ReadOnly)) {
        QByteArray data = svg.readAll();
        data.replace(
                "currentColor",
                context->palette().color(QPalette::WindowText).name().toUtf8());
        QSvgRenderer renderer(data);
        if (renderer.isValid()) {
            QPixmap pixmap(96, 96);
            pixmap.fill(Qt::transparent);
            QPainter painter(&pixmap);
            renderer.render(&painter);
            painter.end();
            return QIcon(pixmap);
        }
    }
    return QIcon(tagResourcePath(name + QStringLiteral(".png")));
}

qreal tagLuminance(const QColor& color) {
    return 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue();
}

QString tagForeground(const QColor& color) {
    return tagLuminance(color) > 160 ? QStringLiteral("#111111")
                                     : QStringLiteral("#ffffff");
}
}  // namespace

// Upstream ImageTagsFlowLayout: wrapping horizontal flow with height-for-
// width so the bar grows row by row instead of scrolling horizontally.
class AnnotationImageTagsFlowLayout final : public QLayout {
public:
    explicit AnnotationImageTagsFlowLayout(QWidget* parent = nullptr,
                                           int margin = 0,
                                           int spacing = 6)
        : QLayout(parent) {
        setContentsMargins(margin, margin, margin, margin);
        setSpacing(spacing);
    }
    ~AnnotationImageTagsFlowLayout() override { clear(); }

    void addItem(QLayoutItem* item) override { m_items.append(item); }
    void insertWidget(int index, QWidget* widget) {
        addChildWidget(widget);
        m_items.insert(index, new QWidgetItem(widget));
        invalidate();
    }
    int count() const override { return m_items.size(); }
    QLayoutItem* itemAt(int index) const override {
        return (index >= 0 && index < m_items.size()) ? m_items.at(index)
                                                      : nullptr;
    }
    QLayoutItem* takeAt(int index) override {
        return (index >= 0 && index < m_items.size()) ? m_items.takeAt(index)
                                                      : nullptr;
    }
    Qt::Orientations expandingDirections() const override {
        return Qt::Orientations();
    }
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override {
        return doLayout(QRect(0, 0, width, 0), true);
    }
    void setGeometry(const QRect& rect) override {
        QLayout::setGeometry(rect);
        doLayout(rect, false);
    }
    QSize sizeHint() const override { return minimumSize(); }
    QSize minimumSize() const override {
        QSize size;
        for (QLayoutItem* item : m_items)
            size = size.expandedTo(item->minimumSize());
        const QMargins margins = contentsMargins();
        size += QSize(margins.left() + margins.right(),
                      margins.top() + margins.bottom());
        return size;
    }
    void clear() {
        while (!m_items.isEmpty()) {
            QLayoutItem* item = takeAt(0);
            if (QWidget* widget = item->widget()) {
                widget->hide();
                widget->setParent(nullptr);
                widget->deleteLater();
            }
            delete item;
        }
    }

private:
    int doLayout(const QRect& rect, bool testOnly) const {
        const QMargins margins = contentsMargins();
        const QRect area = rect.adjusted(margins.left(), margins.top(),
                                         -margins.right(), -margins.bottom());
        int x = area.x();
        int y = area.y();
        int lineHeight = 0;
        for (QLayoutItem* item : m_items) {
            const QSize hint = item->sizeHint();
            int nextX = x + hint.width();
            if (nextX > area.right() + 1 && lineHeight > 0) {
                x = area.x();
                y += lineHeight + spacing();
                nextX = x + hint.width();
                lineHeight = 0;
            }
            if (!testOnly) item->setGeometry(QRect(QPoint(x, y), hint));
            x = nextX + spacing();
            lineHeight = qMax(lineHeight, hint.height());
        }
        return y + lineHeight + margins.bottom() - rect.y();
    }

    QList<QLayoutItem*> m_items;
};

namespace {
// Upstream _TagLineEdit: Escape cancels, focus loss commits; the panel owns
// the mode so a single commit entry point dispatches add vs edit.
class TagLineEdit final : public QLineEdit {
public:
    TagLineEdit(QWidget* parent, AnnotationImageTags* panel)
        : QLineEdit(parent), m_panel(panel) {}

protected:
    void keyPressEvent(QKeyEvent* event) override {
        if (event->key() == Qt::Key_Escape) {
            m_panel->cancelInput();
            event->accept();
            return;
        }
        QLineEdit::keyPressEvent(event);
    }
    void focusOutEvent(QFocusEvent* event) override {
        QLineEdit::focusOutEvent(event);
        m_panel->commitActiveInput();
    }

private:
    AnnotationImageTags* m_panel;
};
}  // namespace

// Upstream ImageTagChip: rounded pill with hover-revealed delete glyph,
// double-click edit, drag reorder and batch strikethrough selection.
class AnnotationImageTagChip final : public QFrame {
public:
    AnnotationImageTagChip(int index,
                           const QString& text,
                           const QColor& color,
                           AnnotationImageTags* panel,
                           QWidget* parent)
        : QFrame(parent),
          m_index(index),
          m_text(text),
          m_color(color),
          m_panel(panel) {
        setObjectName(QStringLiteral("imageTagChip"));
        setFixedHeight(kTagHeight);
        setMinimumWidth(kTagHeight);
        setCursor(Qt::ArrowCursor);
        setAccessibleName(text);

        m_textLabel = new QLabel(this);
        m_textLabel->setAlignment(Qt::AlignCenter);
        m_textLabel->setTextFormat(Qt::PlainText);
        m_textLabel->setTextInteractionFlags(Qt::NoTextInteraction);
        m_textLabel->setMaximumWidth(220);

        m_deleteButton = new QPushButton(QStringLiteral("\u00d7"), this);
        m_deleteButton->setObjectName(QStringLiteral("imageTagDeleteButton"));
        m_deleteButton->setFixedSize(kTagCloseSize, kTagCloseSize);
        m_deleteButton->setCursor(Qt::PointingHandCursor);
        m_deleteButton->setToolTip(tr("Delete tag"));
        m_deleteButton->setAccessibleName(tr("Delete tag"));
        m_deleteButton->setStyleSheet(QStringLiteral(
                "QPushButton#imageTagDeleteButton {"
                "background-color: rgba(45, 45, 45, 190); color: white; "
                "border: none; border-radius: 6px; font-size: 10px; "
                "font-weight: bold; padding: 0; min-width: 12px; "
                "max-width: 12px; min-height: 12px; max-height: 12px; }"
                "QPushButton#imageTagDeleteButton:hover {"
                "background-color: rgb(205, 55, 55); }"));
        connect(m_deleteButton, &QPushButton::clicked, this,
                [this]() { m_panel->requestDeleteTag(m_index); });
        setDeleteVisible(false);

        auto* layout = new QHBoxLayout(this);
        layout->setContentsMargins(9, 0, 9, 0);
        layout->addWidget(m_textLabel);
        updateText();
        updateStyle();
    }

    void setColor(const QColor& color) {
        m_color = color;
        updateStyle();
    }
    void setBatchMode(bool enabled, bool selected) {
        m_batchMode = enabled;
        m_selected = selected;
        if (enabled && m_hovered) {
            m_hovered = false;
            m_panel->showStatus(QString());
        }
        setDeleteVisible(false);
        setCursor(Qt::ArrowCursor);
        updateStyle();
        update();
    }
    void setDropPosition(const QString& position) { updateStyle(position); }

protected:
    void resizeEvent(QResizeEvent* event) override {
        QFrame::resizeEvent(event);
        m_deleteButton->move(width() - kTagCloseSize, 0);
        m_deleteButton->raise();
    }
    void paintEvent(QPaintEvent* event) override {
        QFrame::paintEvent(event);
        if (!m_batchMode || !m_selected) return;
        const QRect textRect = m_textLabel->geometry();
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        QPen pen(m_foreground, 2);
        pen.setCapStyle(Qt::RoundCap);
        painter.setPen(pen);
        const int y = textRect.center().y();
        painter.drawLine(textRect.left(), y, textRect.right(), y);
    }
    void enterEvent(QtCompatEnterEvent* event) override {
        if (!m_batchMode) {
            m_hovered = true;
            setDeleteVisible(true);
            m_panel->showStatus(tr("Double-click a tag to edit its text."));
        }
        QFrame::enterEvent(event);
    }
    void leaveEvent(QEvent* event) override {
        setDeleteVisible(false);
        if (m_hovered) {
            m_hovered = false;
            m_panel->showStatus(QString());
        }
        QFrame::leaveEvent(event);
    }
    void mouseDoubleClickEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton && !m_batchMode) {
            m_panel->startEdit(m_index);
            event->accept();
            return;
        }
        QFrame::mouseDoubleClickEvent(event);
    }
    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton)
            m_pressPosition = qtCompatMouseEventPosInt(event);
        QFrame::mousePressEvent(event);
    }
    void mouseMoveEvent(QMouseEvent* event) override {
        if (m_batchMode || !m_pressPosition.has_value()) return;
        if (!(event->buttons() & Qt::LeftButton)) return;
        const QPoint position = qtCompatMouseEventPosInt(event);
        if ((position - *m_pressPosition).manhattanLength() >=
            QApplication::startDragDistance()) {
            m_pressPosition.reset();
            m_panel->startDrag(m_index, this);
        }
    }
    void mouseReleaseEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton && m_batchMode) {
            m_panel->toggleSelection(m_index);
            event->accept();
            return;
        }
        m_pressPosition.reset();
        QFrame::mouseReleaseEvent(event);
    }

private:
    void updateText() {
        const QFontMetrics metrics(m_textLabel->font());
        m_textLabel->setText(metrics.elidedText(m_text, Qt::ElideRight, 220));
    }
    void updateStyle(const QString& dropPosition = QString()) {
        const QString foreground = tagForeground(m_color);
        m_foreground = QColor(foreground);
        QString dropStyle;
        if (!dropPosition.isEmpty()) {
            const QString highlight =
                    palette().color(QPalette::Highlight).name();
            dropStyle = QStringLiteral("border-%1: 4px solid %2;")
                                .arg(dropPosition, highlight);
        }
        setStyleSheet(QStringLiteral("QFrame#imageTagChip {"
                                     "background-color: %1; color: %2; "
                                     "border: none; %3 border-radius: %4px; }"
                                     "QFrame#imageTagChip QLabel { color: %2; "
                                     "border: none; }")
                              .arg(m_color.name(), foreground, dropStyle)
                              .arg(kTagRadius));
    }
    void setDeleteVisible(bool visible) {
        m_deleteButton->setVisible(visible && !m_batchMode);
    }

    int m_index;
    QString m_text;
    QColor m_color;
    QColor m_foreground;
    AnnotationImageTags* m_panel;
    QLabel* m_textLabel = nullptr;
    QPushButton* m_deleteButton = nullptr;
    bool m_batchMode = false;
    bool m_selected = false;
    bool m_hovered = false;
    std::optional<QPoint> m_pressPosition;
};

namespace {
// Upstream _TagsDropWidget: accepts chip reorder drops and forwards drag
// tracking to the panel.
class TagsDropWidget final : public QWidget {
public:
    explicit TagsDropWidget(AnnotationImageTags* panel)
        : QWidget(panel), m_panel(panel) {
        setAcceptDrops(true);
    }

protected:
    void dragEnterEvent(QDragEnterEvent* event) override {
        if (event->mimeData()->hasFormat(QLatin1String(kTagMimeType)))
            event->acceptProposedAction();
    }
    void dragMoveEvent(QDragMoveEvent* event) override {
        if (event->mimeData()->hasFormat(QLatin1String(kTagMimeType))) {
            m_panel->updateDragTarget(qtCompatDropEventPosInt(event));
            event->acceptProposedAction();
        }
    }
    void dragLeaveEvent(QDragLeaveEvent* event) override {
        m_panel->clearDragTarget();
        QWidget::dragLeaveEvent(event);
    }
    void dropEvent(QDropEvent* event) override {
        if (event->mimeData()->hasFormat(QLatin1String(kTagMimeType))) {
            const int source = event->mimeData()
                                       ->data(QLatin1String(kTagMimeType))
                                       .toInt();
            m_panel->finishDrag(source, qtCompatDropEventPosInt(event));
            event->acceptProposedAction();
        }
    }

private:
    AnnotationImageTags* m_panel;
};
}  // namespace

AnnotationImageTags::AnnotationImageTags(
        std::function<QColor(const QString&)> colorForTag, QWidget* parent)
    : QFrame(parent), m_colorForTag(std::move(colorForTag)) {
    setObjectName(QStringLiteral("imageTagsPanel"));
    setFrameShape(QFrame::NoFrame);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Maximum);

    m_content = new TagsDropWidget(this);
    m_flow = new AnnotationImageTagsFlowLayout(m_content, 0, kTagSpacing);
    m_flow->setContentsMargins(kTagSpacing, 0, kTagSpacing, 0);
    m_content->setLayout(m_flow);

    m_scroll = new QScrollArea(this);
    m_scroll->setWidget(m_content);
    m_scroll->setWidgetResizable(true);
    m_scroll->setFrameShape(QFrame::NoFrame);
    m_scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    m_scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    layout->addWidget(m_scroll);
    setStyleSheet(
            QStringLiteral("QFrame#imageTagsPanel { border: none; background: "
                           "transparent; }"));
    render();
}

void AnnotationImageTags::setTags(const QStringList& tags) {
    if (m_mode == Add || m_mode == Edit)
        cancelInput();
    else if (m_mode == Batch)
        cancelBatchMode();
    else
        clearDragTarget();
    m_tags = tags;
    render();
}

void AnnotationImageTags::refreshColors() {
    for (int i = 0; i < m_chips.size() && i < m_tags.size(); ++i) {
        if (m_chips[i]) m_chips[i]->setColor(m_colorForTag(m_tags[i]));
    }
}

void AnnotationImageTags::setInteractionsEnabled(bool enabled) {
    m_interactionsEnabled = enabled;
    m_content->setEnabled(enabled);
}

void AnnotationImageTags::finishForImageChange() {
    if (m_mode == Add) {
        if (!commitAdd()) cancelInput();
    } else if (m_mode == Edit) {
        if (!commitEdit()) cancelInput();
    } else if (m_mode == Batch) {
        cancelBatchMode();
    }
}

void AnnotationImageTags::render() {
    m_flow->clear();
    m_chips.clear();
    m_copyAllButton = nullptr;
    m_selectAllButton = nullptr;
    m_deleteSelectedButton = nullptr;
    m_cancelButton = nullptr;
    for (int index = 0; index < m_tags.size(); ++index) {
        if (m_mode == Edit && index == m_editingIndex) {
            m_chips.append(nullptr);
            continue;
        }
        auto* chip = new AnnotationImageTagChip(index, m_tags[index],
                                                m_colorForTag(m_tags[index]),
                                                this, m_content);
        chip->setBatchMode(m_mode == Batch, m_selected.contains(index));
        m_flow->addWidget(chip);
        m_chips.append(chip);
    }

    if (m_mode == Add) {
        m_input = createInput(nextDefaultTag());
        m_flow->addWidget(m_input);
        QLineEdit* editor = m_input;
        QTimer::singleShot(0, this,
                           [this, editor]() { focusEditor(editor, true); });
    } else if (m_mode == Edit && m_editingIndex >= 0) {
        m_input = createInput(m_tags[m_editingIndex]);
        m_flow->insertWidget(m_editingIndex, m_input);
        QLineEdit* editor = m_input;
        QTimer::singleShot(0, this,
                           [this, editor]() { focusEditor(editor, false); });
    } else if (m_mode == Batch) {
        m_input = nullptr;
        addBatchActionButtons();
    } else {
        m_input = nullptr;
        QPushButton* addButton = createRoundActionButton(
                QStringLiteral("circle-plus"),
                QStringLiteral("addImageTagButton"), tr("Add image tag"));
        connect(addButton, &QPushButton::clicked, this,
                &AnnotationImageTags::startAdd);
        m_flow->addWidget(addButton);
        if (!m_tags.isEmpty()) {
            QPushButton* batchButton = createRoundActionButton(
                    QStringLiteral("circle-minus"),
                    QStringLiteral("batchDeleteImageTagsButton"),
                    tr("Batch Delete Tags"));
            connect(batchButton, &QPushButton::clicked, this,
                    &AnnotationImageTags::startBatchMode);
            m_flow->addWidget(batchButton);
            m_copyAllButton = createRoundActionButton(
                    QStringLiteral("copyright"),
                    QStringLiteral("copyAllImageTagsButton"),
                    tr("Copy All Tags"));
            connect(m_copyAllButton, &QPushButton::clicked, this,
                    &AnnotationImageTags::copyAllTags);
            m_flow->addWidget(m_copyAllButton);
        }
    }

    if (m_mode == Batch) updateBatchControls();
    QTimer::singleShot(0, this, [this]() { refreshHeight(); });
}

void AnnotationImageTags::addBatchActionButtons() {
    m_selectAllButton = createBatchActionButton(
            tr("Select All"), QStringLiteral("imageTagsSelectAllButton"));
    m_deleteSelectedButton = createBatchActionButton(
            tr("Delete"), QStringLiteral("imageTagsDeleteSelectedButton"));
    m_cancelButton = createBatchActionButton(
            tr("Cancel"), QStringLiteral("imageTagsCancelButton"));
    const QFontMetrics metrics(m_selectAllButton->fontMetrics());
    const int selectAllWidth =
            qMax(QTCOMPAT_FONTMETRICS_WIDTH(metrics, tr("Select All")),
                 QTCOMPAT_FONTMETRICS_WIDTH(metrics, tr("Deselect All")));
    m_selectAllButton->setFixedWidth(selectAllWidth + 32);
    m_deleteSelectedButton->setStyleSheet(
            m_deleteSelectedButton->styleSheet() +
            QStringLiteral(
                    "QPushButton#imageTagsDeleteSelectedButton:enabled {"
                    "background-color: rgb(210, 66, 66); color: white; }"
                    "QPushButton#imageTagsDeleteSelectedButton:enabled:hover {"
                    "background-color: rgb(190, 48, 48); }"
                    "QPushButton#imageTagsDeleteSelectedButton:disabled {"
                    "background-color: rgba(128, 128, 128, 35); "
                    "color: palette(placeholder-text); }"));
    connect(m_selectAllButton, &QPushButton::clicked, this,
            &AnnotationImageTags::toggleSelectAll);
    connect(m_deleteSelectedButton, &QPushButton::clicked, this,
            &AnnotationImageTags::deleteSelected);
    connect(m_cancelButton, &QPushButton::clicked, this,
            &AnnotationImageTags::cancelBatchMode);
    for (QPushButton* button :
         {m_selectAllButton, m_deleteSelectedButton, m_cancelButton})
        m_flow->addWidget(button);
}

QPushButton* AnnotationImageTags::createBatchActionButton(
        const QString& text, const QString& objectName) {
    auto* button = new QPushButton(text, m_content);
    button->setObjectName(objectName);
    button->setFixedHeight(kTagHeight);
    button->setCursor(Qt::PointingHandCursor);
    const QString selector = QStringLiteral("QPushButton#") + objectName;
    button->setStyleSheet(
            QStringLiteral("%1 { background-color: rgba(128, 128, 128, "
                           "35); color: palette(text); border: none; "
                           "border-radius: %2px; padding: 0 14px; "
                           "min-height: %3px; max-height: %3px; }"
                           "%1:hover { background-color: "
                           "rgba(128, 128, 128, 65); }"
                           "%1:pressed { background-color: "
                           "rgba(128, 128, 128, 90); }")
                    .arg(selector)
                    .arg(kTagRadius)
                    .arg(kTagHeight));
    return button;
}

QPushButton* AnnotationImageTags::createRoundActionButton(
        const QString& icon,
        const QString& objectName,
        const QString& tooltip) {
    auto* button = new QPushButton(m_content);
    button->setIcon(tagIcon(icon, this));
    button->setIconSize(QSize(20, 20));
    button->setObjectName(objectName);
    button->setFixedSize(kTagHeight, kTagHeight);
    button->setCursor(Qt::PointingHandCursor);
    button->setToolTip(tooltip);
    button->setAccessibleName(tooltip);
    const QString selector = QStringLiteral("QPushButton#") + objectName;
    button->setStyleSheet(
            QStringLiteral("%1 { background-color: rgba(128, 128, 128, "
                           "35); color: palette(text); border: none; "
                           "border-radius: %2px; font-size: 18px; "
                           "font-weight: bold; padding: 0; "
                           "min-width: %3px; max-width: %3px; "
                           "min-height: %3px; max-height: %3px; }"
                           "%1:hover { background-color: "
                           "rgba(128, 128, 128, 65); }"
                           "%1:pressed { background-color: "
                           "rgba(128, 128, 128, 90); }")
                    .arg(selector)
                    .arg(kTagRadius)
                    .arg(kTagHeight));
    return button;
}

void AnnotationImageTags::copyAllTags() {
    if (!m_interactionsEnabled || m_mode != Normal || m_tags.isEmpty()) return;
    QApplication::clipboard()->setText(m_tags.join(QStringLiteral(",")));
    AnnotationPopup popup(window());
    popup.showMessage(tr("Copy Successful"));
}

QLineEdit* AnnotationImageTags::createInput(const QString& text) {
    auto* editor = new TagLineEdit(m_content, this);
    editor->setObjectName(QStringLiteral("imageTagEditor"));
    m_input = editor;
    editor->setText(text);
    editor->setFixedHeight(kTagHeight);
    editor->setAccessibleName(tr("Image tag editor"));
    connect(editor, &QLineEdit::textEdited, this,
            [this]() { showInputHint(); });
    connect(editor, &QLineEdit::returnPressed, this,
            &AnnotationImageTags::commitActiveInput);
    setInputAppearance(editor, m_colorForTag(text));
    return editor;
}

QString AnnotationImageTags::nextDefaultTag() const {
    // QSet's iterator-range constructor needs Qt 5.14; insert() works on
    // every supported Qt.
    QSet<QString> existing;
    for (const QString& tag : m_tags) existing.insert(tag);
    if (!existing.contains(QStringLiteral("tag"))) return QStringLiteral("tag");
    int suffix = 1;
    while (existing.contains(QStringLiteral("tag%1").arg(suffix))) ++suffix;
    return QStringLiteral("tag%1").arg(suffix);
}

void AnnotationImageTags::setInputAppearance(QLineEdit* editor,
                                             const QColor& color) {
    const QString foreground = tagForeground(color);
    editor->setStyleSheet(
            QStringLiteral(
                    "QLineEdit#imageTagEditor {"
                    "background-color: %1; color: %2; border: none; "
                    "border-radius: %3px; padding: 0 9px; min-height: %4px; "
                    "max-height: %4px; selection-background-color: %2; "
                    "selection-color: %1; }")
                    .arg(color.name(), foreground)
                    .arg(kTagRadius)
                    .arg(kTagHeight));
    const QFontMetrics metrics(editor->font());
    editor->setFixedWidth(qMax(
            54, qMin(260, QTCOMPAT_FONTMETRICS_WIDTH(metrics, editor->text()) +
                                  18)));
}

void AnnotationImageTags::showInputHint() {
    if (m_input) m_input->setToolTip(QString());
    QString message;
    if (m_mode == Add)
        message = tr("Press Enter to add, or Esc to cancel.");
    else if (m_mode == Edit)
        message = tr("Press Enter to save, or Esc to cancel.");
    else
        return;
    emit statusMessage(message);
}

void AnnotationImageTags::focusEditor(QLineEdit* editor, bool selectAll) {
    if (editor != m_input) return;
    editor->setFocus();
    if (selectAll)
        editor->selectAll();
    else
        editor->setCursorPosition(editor->text().size());
}

void AnnotationImageTags::refreshHeight() {
    const int width = qMax(80, m_scroll->viewport()->width());
    int contentHeight = m_flow->heightForWidth(width);
    const QMargins margins = m_flow->contentsMargins();
    const int verticalMargins = margins.top() + margins.bottom();
    contentHeight = qMax(kTagHeight + verticalMargins, contentHeight);
    m_content->setMinimumHeight(contentHeight);
    const int maximumHeight = kTagMaxRows * kTagHeight +
                              (kTagMaxRows - 1) * kTagSpacing + verticalMargins;
    m_scroll->setFixedHeight(qMin(contentHeight, maximumHeight));
    updateGeometry();
}

void AnnotationImageTags::resizeEvent(QResizeEvent* event) {
    QFrame::resizeEvent(event);
    refreshHeight();
}

void AnnotationImageTags::startAdd() {
    if (!m_interactionsEnabled || m_mode != Normal) return;
    m_mode = Add;
    render();
    showInputHint();
}

void AnnotationImageTags::commitActiveInput() {
    if (m_mode == Add)
        commitAdd();
    else if (m_mode == Edit)
        commitEdit();
}

bool AnnotationImageTags::commitAdd() {
    if (m_mode != Add || !m_input) return false;
    const QString text = m_input->text();
    if (text.trimmed().isEmpty()) {
        cancelInput();
        return true;
    }
    bool ok = false;
    const QString tag = validateInput(text, -1, &ok);
    if (!ok) return false;
    m_tags.append(tag);
    m_mode = Normal;
    m_input = nullptr;
    render();
    emit statusMessage(QString());
    emit tagsChanged(m_tags);
    return true;
}

void AnnotationImageTags::startEdit(int index) {
    if (!m_interactionsEnabled || m_mode != Normal) return;
    m_mode = Edit;
    m_editingIndex = index;
    render();
    showInputHint();
}

bool AnnotationImageTags::commitEdit() {
    if (m_mode != Edit || !m_input) return false;
    const int index = m_editingIndex;
    const QString text = m_input->text();
    if (text.trimmed().isEmpty()) {
        m_tags.removeAt(index);
        m_mode = Normal;
        m_editingIndex = -1;
        m_input = nullptr;
        render();
        emit statusMessage(QString());
        emit tagsChanged(m_tags);
        return true;
    }
    bool ok = false;
    const QString tag = validateInput(text, index, &ok);
    if (!ok) return false;
    const bool changed = tag != m_tags[index];
    if (changed) m_tags[index] = tag;
    m_mode = Normal;
    m_editingIndex = -1;
    m_input = nullptr;
    render();
    emit statusMessage(QString());
    if (changed) emit tagsChanged(m_tags);
    return true;
}

QString AnnotationImageTags::validateInput(const QString& text,
                                           int currentIndex,
                                           bool* ok) {
    const QString tag = text.trimmed();
    if (tag.isEmpty() || tag.contains(QChar('\n')) ||
        tag.contains(QChar('\r'))) {
        showInputError(tr("Tags cannot be empty or contain line breaks."));
        *ok = false;
        return QString();
    }
    for (int index = 0; index < m_tags.size(); ++index) {
        if (m_tags[index] == tag && index != currentIndex) {
            showInputError(tr("This tag already exists."));
            *ok = false;
            return QString();
        }
    }
    *ok = true;
    return tag;
}

void AnnotationImageTags::showInputError(const QString& message) {
    if (m_input) m_input->setToolTip(message);
    emit statusMessage(message);
}

void AnnotationImageTags::cancelInput() {
    if (m_mode != Add && m_mode != Edit) return;
    m_mode = Normal;
    m_editingIndex = -1;
    m_input = nullptr;
    render();
    emit statusMessage(QString());
}

void AnnotationImageTags::requestDeleteTag(int index) {
    if (m_mode != Normal || !confirmSingleDelete(index)) return;
    m_tags.removeAt(index);
    render();
    emit tagsChanged(m_tags);
}

bool AnnotationImageTags::confirmSingleDelete(int index) {
    QMessageBox box(this);
    box.setIcon(QMessageBox::Question);
    box.setWindowTitle(tr("Delete Image Tag"));
    box.setTextFormat(Qt::PlainText);
    box.setText(tr("Delete tag \"%1\"?").arg(m_tags[index]));
    box.setStandardButtons(QMessageBox::Yes | QMessageBox::Cancel);
    box.setDefaultButton(QMessageBox::Cancel);
    return box.exec() == QMessageBox::Yes;
}

void AnnotationImageTags::startBatchMode() {
    if (!m_interactionsEnabled || m_tags.isEmpty()) return;
    m_mode = Batch;
    m_selected.clear();
    render();
}

void AnnotationImageTags::toggleSelection(int index) {
    if (m_mode != Batch) return;
    if (m_selected.contains(index))
        m_selected.remove(index);
    else
        m_selected.insert(index);
    m_chips[index]->setBatchMode(true, m_selected.contains(index));
    updateBatchControls();
}

void AnnotationImageTags::toggleSelectAll() {
    if (m_selected.size() == m_tags.size()) {
        m_selected.clear();
    } else {
        m_selected.clear();
        for (int i = 0; i < m_tags.size(); ++i) m_selected.insert(i);
    }
    for (int index = 0; index < m_chips.size(); ++index)
        if (m_chips[index])
            m_chips[index]->setBatchMode(true, m_selected.contains(index));
    updateBatchControls();
}

void AnnotationImageTags::updateBatchControls() {
    const int count = m_selected.size();
    m_deleteSelectedButton->setEnabled(count > 0);
    const bool allSelected = !m_tags.isEmpty() && count == m_tags.size();
    m_selectAllButton->setText(allSelected ? tr("Deselect All")
                                           : tr("Select All"));
}

void AnnotationImageTags::deleteSelected() {
    if (m_mode != Batch || m_selected.isEmpty()) return;
    if (!confirmBatchDelete()) return;
    QStringList kept;
    for (int index = 0; index < m_tags.size(); ++index)
        if (!m_selected.contains(index)) kept.append(m_tags[index]);
    m_tags = kept;
    m_mode = Normal;
    m_selected.clear();
    render();
    emit tagsChanged(m_tags);
}

bool AnnotationImageTags::confirmBatchDelete() {
    return QMessageBox::question(
                   this, tr("Delete Image Tags"),
                   tr("Delete %1 selected tags?").arg(m_selected.size()),
                   QMessageBox::Yes | QMessageBox::Cancel,
                   QMessageBox::Cancel) == QMessageBox::Yes;
}

void AnnotationImageTags::cancelBatchMode() {
    if (m_mode != Batch) return;
    m_mode = Normal;
    m_selected.clear();
    render();
}

void AnnotationImageTags::showStatus(const QString& message) {
    emit statusMessage(message);
}

void AnnotationImageTags::startDrag(int index, QWidget* chip) {
    if (m_mode != Normal) return;
    QDrag drag(chip);
    auto* mime = new QMimeData;
    mime->setData(QLatin1String(kTagMimeType), QByteArray::number(index));
    drag.setMimeData(mime);
    const QPixmap source = chip->grab();
    QPixmap preview(source.size());
    preview.fill(Qt::transparent);
    QPainter painter(&preview);
    painter.setOpacity(0.65);
    painter.drawPixmap(0, 0, source);
    painter.end();
    drag.setPixmap(preview);
    drag.setHotSpot(QPoint(preview.width() / 2, preview.height() / 2));
    drag.exec(Qt::MoveAction);
    clearDragTarget();
}

int AnnotationImageTags::targetIndex(const QPoint& position) const {
    for (int index = 0; index < m_chips.size(); ++index) {
        if (!m_chips[index]) continue;
        const QRect geometry = m_chips[index]->geometry();
        const QPoint center = geometry.center();
        if (position.y() < center.y()) return index;
        const bool sameRow = geometry.top() <= position.y() &&
                             position.y() <= geometry.bottom();
        if (sameRow && position.x() < center.x()) return index;
    }
    return m_chips.size();
}

void AnnotationImageTags::updateDragTarget(const QPoint& position) {
    m_dropIndex = targetIndex(position);
    for (int index = 0; index < m_chips.size(); ++index) {
        if (!m_chips[index]) continue;
        QString dropPosition;
        if (index == m_dropIndex)
            dropPosition = QStringLiteral("left");
        else if (index == m_chips.size() - 1 && m_dropIndex == m_chips.size())
            dropPosition = QStringLiteral("right");
        m_chips[index]->setDropPosition(dropPosition);
    }
    const QPoint viewportPosition =
            m_content->mapTo(m_scroll->viewport(), position);
    QScrollBar* bar = m_scroll->verticalScrollBar();
    if (viewportPosition.y() < 20)
        bar->setValue(bar->value() - 18);
    else if (viewportPosition.y() > m_scroll->viewport()->height() - 20)
        bar->setValue(bar->value() + 18);
}

void AnnotationImageTags::clearDragTarget() {
    m_dropIndex = -1;
    for (AnnotationImageTagChip* chip : m_chips)
        if (chip) chip->setDropPosition(QString());
}

void AnnotationImageTags::finishDrag(int source, const QPoint& position) {
    int target = targetIndex(position);
    if (source < target) --target;
    clearDragTarget();
    if (source == target) return;
    const QString tag = m_tags.takeAt(source);
    m_tags.insert(target, tag);
    render();
    emit tagsChanged(m_tags);
}