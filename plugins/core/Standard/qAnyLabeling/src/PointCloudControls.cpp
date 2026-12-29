// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "PointCloudControls.h"

#include <QAction>
#include <QApplication>
#include <QColorDialog>
#include <QDialog>
#include <QGridLayout>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHash>
#include <QHelpEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidgetItem>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QRegularExpression>
#include <QScreen>
#include <QScrollBar>
#include <QSpinBox>
#include <QStyle>
#include <QStyledItemDelegate>
#include <QToolButton>
#include <QToolTip>
#include <QVBoxLayout>
#include <QWheelEvent>

#include "AnnotationChatConfig.h"
#include "PointCloudDocument.h"
#include "PointCloudIcons.h"
#include "QtCompat.h"

QColor pointCloudThemeColor(const char* key, bool dark) {
    const QByteArray name = QByteArray("pointcloud_theme_") + key;
    return QColor(chatStyle(name.constData(), dark));
}

bool pointCloudDarkTheme(const QWidget* widget) {
    return widget->palette().color(QPalette::Window).lightness() < 128;
}

QIcon pointCloudTintedIcon(const QString& name, bool dark) {
    return pointCloudIcon(name, pointCloudThemeColor("text", dark),
                          pointCloudThemeColor("primary", dark));
}

QToolButton* pointCloudToolButton(QAction* action,
                                  QWidget* parent,
                                  int size,
                                  const char* property) {
    auto* button = new QToolButton(parent);
    button->setObjectName(QStringLiteral("pointcloudIconButton"));
    button->setDefaultAction(action);
    button->setAccessibleName(action->text());
    button->setIconSize(QSize(18, 18));
    button->setFixedSize(size, size);
    button->setFocusPolicy(Qt::NoFocus);
    if (property) button->setProperty(property, true);
    button->setVisible(action->isVisible());
    QObject::connect(action, &QAction::changed, button, [button, action] {
        button->setVisible(action->isVisible());
    });
    return button;
}

PointCloudToolScrollArea::PointCloudToolScrollArea(QWidget* content,
                                                   QWidget* parent)
    : QScrollArea(parent) {
    setObjectName(QStringLiteral("pointcloudToolScroll"));
    setWidgetResizable(true);
    setFrameShape(QFrame::NoFrame);
    setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    setFocusPolicy(Qt::NoFocus);
    setFixedHeight(42);
    setWidget(content);
    connect(horizontalScrollBar(), &QScrollBar::rangeChanged, this,
            [this](int minimum, int maximum) {
                setFixedHeight(maximum > minimum ? 42 + horizontalScrollBar()
                                                                   ->sizeHint()
                                                                   .height()
                                                 : 42);
            });
}

void PointCloudToolScrollArea::wheelEvent(QWheelEvent* event) {
    // The row never scrolls vertically; the wheel steps the horizontal bar.
    const int delta = int(qtCompatWheelEventDelta(event));
    if (delta != 0 && horizontalScrollBar()->maximum() > 0) {
        horizontalScrollBar()->setValue(horizontalScrollBar()->value() - delta);
        event->accept();
        return;
    }
    QScrollArea::wheelEvent(event);
}

PointCloudPointSizeSlider::PointCloudPointSizeSlider(QWidget* parent)
    : QSlider(Qt::Horizontal, parent) {
    setObjectName(QStringLiteral("PointCloudPointSize"));
    setRange(1, 10);
    setFixedHeight(44);
    setFocusPolicy(Qt::StrongFocus);
    setAccessibleName(tr("Point size (px)"));
}

void PointCloudPointSizeSlider::paintEvent(QPaintEvent*) {
    const bool dark = pointCloudDarkTheme(this);
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    const qreal width = this->width() - 36;
    painter.setPen(Qt::NoPen);
    painter.setBrush(dark ? QColor(60, 60, 62) : QColor(232, 231, 232));
    painter.drawRoundedRect(QRectF(2, 7, this->width() - 4, 30), 15, 15);
    const qreal x = 18 + (value() - 1) * width / 9.0;
    painter.setBrush(pointCloudThemeColor("primary", dark));
    painter.drawRoundedRect(QRectF(2, 7, x - 2, 30), 15, 15);
    painter.setBrush(dark ? QColor(90, 90, 94) : QColor(181, 181, 183));
    for (int index = 0; index < 10; ++index)
        painter.drawEllipse(QPointF(18 + index * width / 9.0, 22), 2, 2);
    painter.setBrush(Qt::white);
    painter.setPen(QPen(QColor(217, 217, 217), 1));
    painter.drawEllipse(QPointF(x, 22), 15, 15);
}

void PointCloudPointSizeSlider::setValueAt(int x) {
    // Upstream: round(1 + (x - 18) * 9 / (w - 36)), clamped by the range.
    const int next = qRound(1 + (x - 18) * 9.0 / (width() - 36));
    setValue(qBound(1, next, 10));
}

void PointCloudPointSizeSlider::mousePressEvent(QMouseEvent* event) {
    setValueAt(qtCompatMouseEventPosInt(event).x());
    event->accept();
}

void PointCloudPointSizeSlider::mouseMoveEvent(QMouseEvent* event) {
    if (!(event->buttons() & Qt::LeftButton)) return;
    setValueAt(qtCompatMouseEventPosInt(event).x());
    event->accept();
}

void PointCloudPointSizeSlider::wheelEvent(QWheelEvent* event) {
    // Upstream steps one unit per 120 wheel units.
    setValue(value() + (qtCompatWheelEventDelta(event) > 0 ? 1 : -1));
    event->accept();
}

PointCloudPointSizePopup::PointCloudPointSizePopup(QWidget* parent)
    : QFrame(parent, Qt::Popup | Qt::FramelessWindowHint) {
    setObjectName(QStringLiteral("PointSizePopup"));
    setAttribute(Qt::WA_TranslucentBackground);
    setFixedWidth(270);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(14, 12, 14, 12);
    layout->setSpacing(6);
    m_title = new QLabel(this);
    m_title->setAlignment(Qt::AlignCenter);
    layout->addWidget(m_title);
    m_slider = new PointCloudPointSizeSlider(this);
    layout->addWidget(m_slider);
    auto* hint = new QLabel(tr("Scroll to adjust point size"), this);
    hint->setObjectName(QStringLiteral("pointcloudMuted"));
    hint->setAlignment(Qt::AlignCenter);
    layout->addWidget(hint);
    connect(m_slider, &QSlider::valueChanged, this, [this](int value) {
        m_title->setText(tr("Point size (%1 px)").arg(value));
        emit valueChanged(value);
    });
    m_title->setText(tr("Point size (%1 px)").arg(m_slider->value()));
}

void PointCloudPointSizePopup::paintEvent(QPaintEvent*) {
    const bool dark = pointCloudDarkTheme(this);
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(QPen(pointCloudThemeColor("border", dark), 1));
    painter.setBrush(pointCloudThemeColor("surface", dark));
    painter.drawRoundedRect(QRectF(rect()).adjusted(1, 1, -1, -1), 16, 16);
}

void PointCloudPointSizePopup::showBelow(QWidget* button) {
    adjustSize();
    const QPoint local = button->mapToGlobal(QPoint(0, button->height() + 6));
    QScreen* screen = QGuiApplication::screenAt(local);
    if (!screen) screen = QGuiApplication::primaryScreen();
    const QRect available = screen->availableGeometry();
    move(qBound(available.left(), local.x() - width() / 2,
                available.right() - width()),
         local.y());
    m_slider->setFocus(Qt::PopupFocusReason);
    show();
}

QIcon pointCloudReviewedIcon(bool reviewed, bool dark) {
    QPixmap pixmap(16, 16);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    const QColor color = reviewed
                                 ? pointCloudThemeColor("primary", dark)
                                 : pointCloudThemeColor("text_secondary", dark);
    painter.setPen(QPen(color, 2));
    painter.setBrush(reviewed ? QBrush(color) : QBrush(Qt::NoBrush));
    painter.drawEllipse(1, 1, 14, 14);
    painter.end();
    return QIcon(pixmap);
}

namespace {

// Upstream controls.py _RemoveDelegate for the object control lists.
class PointCloudRowDelegate final : public QStyledItemDelegate {
public:
    explicit PointCloudRowDelegate(PointCloudListWidget* list)
        : QStyledItemDelegate(list), m_list(list) {}

    QSize sizeHint(const QStyleOptionViewItem& option,
                   const QModelIndex& index) const override {
        QSize size = QStyledItemDelegate::sizeHint(option, index);
        size.setHeight(qMax(28, size.height()));
        return size;
    }

    void paint(QPainter* painter,
               const QStyleOptionViewItem& option,
               const QModelIndex& index) const override {
        QStyleOptionViewItem options(option);
        initStyleOption(&options, index);
        QStyle* style = m_list->style();
        const bool colored = index.data(Qt::BackgroundRole).isValid();
        QRect textRect = style->subElementRect(QStyle::SE_ItemViewItemText,
                                               &options, m_list);
        textRect.setLeft(options.rect.left() + 8);
        textRect.setRight(m_list->lockRect(index).left() - 4);
        options.features &= ~QStyleOptionViewItem::HasCheckIndicator;
        const QString text = options.fontMetrics.elidedText(
                options.text, Qt::ElideRight, qMax(0, textRect.width()));
        options.text.clear();
        painter->save();
        const bool dark = pointCloudDarkTheme(m_list);
        const bool selected = options.state & QStyle::State_Selected;
        const bool hovered = options.state & QStyle::State_MouseOver;
        const bool locked =
                index.data(PointCloudListWidget::LockedRole).toBool();
        const bool hidden = options.checkState == Qt::Unchecked;
        // Upstream theme["selection_text"] / theme["text"].
        QColor color = pointCloudThemeColor(
                selected ? "selection_text" : "text", dark);
        if (colored) {
            // A colored row is painted here: the class color, a 3px black
            // bar when selected, and black or white text by background gray.
            const QColor background = options.backgroundBrush.color();
            painter->fillRect(options.rect, background);
            if (selected)
                painter->fillRect(QRect(options.rect.topLeft(),
                                        QSize(3, options.rect.height())),
                                  QColor(Qt::black));
            color = qGray(background.rgb()) > 128 ? QColor(Qt::black)
                                                  : QColor(Qt::white);
        } else {
            style->drawControl(QStyle::CE_ItemViewItem, &options, painter,
                               m_list);
        }
        if (!(options.state & QStyle::State_Enabled))
            color = pointCloudThemeColor("text_secondary", dark);
        painter->setFont(options.font);
        painter->setPen(color);
        painter->drawText(textRect,
                          int(options.displayAlignment | Qt::AlignVCenter),
                          text);
        // Upstream _icon(color, name): get_icon(name, color, color), else the
        // shipped SVG tinted with the color.
        const auto icon = [this](const QColor& tint, const QString& name) {
            const QString key = tint.name() + name;
            auto it = m_icons.constFind(key);
            if (it == m_icons.constEnd()) {
                QIcon result = pointCloudIcon(name, tint, tint);
                if (result.isNull()) result = pointCloudSvgIcon(name, tint);
                it = m_icons.insert(key, result);
            }
            return it.value();
        };
        if (m_list->allowRemove() && hovered) {
            painter->save();
            if (!m_list->isRemovable(index)) painter->setOpacity(0.35);
            icon(color, QStringLiteral("trash"))
                    .paint(painter,
                           m_list->removeRect(index).adjusted(4, 4, -4, -4));
            painter->restore();
        }
        if (hovered || locked)
            icon(color,
                 locked ? QStringLiteral("lock") : QStringLiteral("unlock"))
                    .paint(painter,
                           m_list->lockRect(index).adjusted(4, 4, -4, -4));
        if (hovered || hidden)
            icon(color,
                 hidden ? QStringLiteral("eye-off") : QStringLiteral("eye"))
                    .paint(painter, m_list->visibilityRect(index).adjusted(
                                            4, 4, -4, -4));
        painter->restore();
    }

private:
    PointCloudListWidget* m_list;
    mutable QHash<QString, QIcon> m_icons;
};

}  // namespace

PointCloudListWidget::PointCloudListWidget(bool allowRemove,
                                           bool toggleSelection,
                                           const QString& removeTooltip,
                                           QWidget* parent)
    : QListWidget(parent),
      m_allowRemove(allowRemove),
      m_toggleSelection(toggleSelection),
      m_removeTooltip(removeTooltip) {
    setMouseTracking(true);
    viewport()->setAttribute(Qt::WA_Hover);
    setItemDelegate(new PointCloudRowDelegate(this));
    setEditTriggers(QAbstractItemView::NoEditTriggers);
    if (toggleSelection) setSelectionMode(QAbstractItemView::ExtendedSelection);
}

bool PointCloudListWidget::isRemovable(const QModelIndex& index) const {
    const QVariant value = index.data(RemovableRole);
    return !value.isValid() || value.toBool();
}

QRect PointCloudListWidget::removeRect(const QModelIndex& index) const {
    const QRect rect = visualRect(index);
    return QRect(rect.right() - 27, rect.center().y() - 12, 24, 24);
}

QRect PointCloudListWidget::visibilityRect(const QModelIndex& index) const {
    return removeRect(index).translated(m_allowRemove ? -24 : 0, 0);
}

QRect PointCloudListWidget::lockRect(const QModelIndex& index) const {
    return removeRect(index).translated(m_allowRemove ? -48 : -24, 0);
}

QPair<QModelIndex, PointCloudListWidget::Control>
PointCloudListWidget::controlAt(const QPoint& position) const {
    const QModelIndex index = indexAt(position);
    if (index.isValid()) {
        if (lockRect(index).contains(position)) return {index, Control::Lock};
        if (visibilityRect(index).contains(position))
            return {index, Control::Visibility};
        if (m_allowRemove && removeRect(index).contains(position))
            return {index, Control::Remove};
    }
    return {QModelIndex(), Control::None};
}

void PointCloudListWidget::setHeaderLayout(QHBoxLayout* header) {
    m_header = header;
    alignHeader();
}

// Upstream _align_header: the header's right margin absorbs the distance
// between the panel edge and the viewport edge, so the last header button
// stays over the last row control column even with a vertical scrollbar.
void PointCloudListWidget::alignHeader() {
    if (!m_header) return;
    QWidget* parent = m_header->parentWidget();
    if (!parent || !parent->layout()) return;
    const int right =
            viewport()->mapTo(parent, viewport()->rect().topRight()).x();
    m_header->setContentsMargins(4, 2,
                                 parent->contentsRect().right() - right + 4, 2);
    parent->layout()->activate();
}

void PointCloudListWidget::mousePressEvent(QMouseEvent* event) {
    m_pressedControl = Control::None;
    m_pressedRow = QPersistentModelIndex();
    m_skipRelease = false;
    if (event->button() == Qt::LeftButton) {
        const QPoint pos = qtCompatMouseEventPosInt(event);
        const auto hit = controlAt(pos);
        if (hit.second != Control::None) {
            m_pressedControl = hit.second;
            m_pressedRow = QPersistentModelIndex(hit.first);
            event->accept();
            return;
        }
        // Upstream toggle_selection: a plain click on a blank area or on the
        // selected current row clears the selection instead of re-selecting;
        // the release is swallowed so it does not start a rubber band.
        auto* item = itemAt(pos);
        if (m_toggleSelection && event->modifiers() == Qt::NoModifier &&
            (item == nullptr ||
             (item == currentItem() && item->isSelected()))) {
            clearSelection();
            setCurrentItem(nullptr, QItemSelectionModel::NoUpdate);
            m_skipRelease = true;
            event->accept();
            return;
        }
        // ExtendedSelection Shift-click: Qt 6.10 toggles the anchor..clicked
        // range instead of extending the selection like Qt 5 / 6.4, which
        // drops already-selected rows inside the range. Apply the standard
        // additive range selection explicitly on every Qt version.
        if (m_toggleSelection && event->modifiers() == Qt::ShiftModifier &&
            item != nullptr) {
            const int clickedRow = row(item);
            const int currentRow =
                    this->currentRow() >= 0 ? this->currentRow() : clickedRow;
            const int first = qMin(currentRow, clickedRow);
            const int last = qMax(currentRow, clickedRow);
            selectionModel()->select(
                    QItemSelection(model()->index(first, 0),
                                   model()->index(last, 0)),
                    QItemSelectionModel::Select | QItemSelectionModel::Rows);
            setCurrentItem(item, QItemSelectionModel::NoUpdate);
            m_skipRelease = true;
            event->accept();
            return;
        }
    }
    QListWidget::mousePressEvent(event);
}

void PointCloudListWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (m_pressedControl != Control::None) {
        const Control control = m_pressedControl;
        m_pressedControl = Control::None;
        const auto hit = controlAt(qtCompatMouseEventPosInt(event));
        // The control acts only when press and release share row and control.
        if (m_pressedRow.isValid() && QModelIndex(m_pressedRow) == hit.first &&
            control == hit.second) {
            auto* item = itemFromIndex(hit.first);
            if (control == Control::Lock) {
                emit lockRequested(item);
            } else if (control == Control::Visibility) {
                item->setCheckState(item->checkState() == Qt::Checked
                                            ? Qt::Unchecked
                                            : Qt::Checked);
            } else if (isRemovable(hit.first)) {
                emit removeRequested(item);
            }
        }
        m_pressedRow = QPersistentModelIndex();
        event->accept();
        return;
    }
    if (m_skipRelease) {
        m_skipRelease = false;
        event->accept();
        return;
    }
    QListWidget::mouseReleaseEvent(event);
    if (m_toggleSelection && selectedItems().isEmpty())
        setCurrentItem(nullptr, QItemSelectionModel::NoUpdate);
}

void PointCloudListWidget::mouseDoubleClickEvent(QMouseEvent* event) {
    if (controlAt(qtCompatMouseEventPosInt(event)).second != Control::None) {
        event->accept();
        return;
    }
    QListWidget::mouseDoubleClickEvent(event);
}

bool PointCloudListWidget::viewportEvent(QEvent* event) {
    if (event->type() == QEvent::ToolTip) {
        auto* help = static_cast<QHelpEvent*>(event);
        const auto hit = controlAt(help->pos());
        QString title;
        switch (hit.second) {
            case Control::Lock:
                title = hit.first.data(LockedRole).toBool() ? tr("Unlock")
                                                            : tr("Lock");
                break;
            case Control::Visibility:
                title = hit.first.data(Qt::CheckStateRole).toInt() ==
                                        Qt::Checked
                                ? tr("Hide")
                                : tr("Show");
                break;
            case Control::Remove:
                title = isRemovable(hit.first)
                                ? m_removeTooltip
                                : (hit.first.data(LockedRole).toBool()
                                           ? tr("Unlock before deleting")
                                           : tr("This item cannot be deleted"));
                break;
            default:
                break;
        }
        if (hit.second == Control::None)
            QToolTip::hideText();
        else
            QToolTip::showText(help->globalPos(), title, viewport());
        event->accept();
        return true;
    }
    const bool result = QListWidget::viewportEvent(event);
    // Upstream viewportEvent: a viewport resize (scrollbar show/hide) moves
    // the row control columns, so the header follows it.
    if (event->type() == QEvent::Resize) alignHeader();
    return result;
}

namespace {

// Upstream _filter: every casefolded search word must occur in a row's
// description or keys; a group without a matching row is hidden.
struct ShortcutSearch {
    QVector<QPair<QLabel*, QVector<QWidget*>>> groups;
    QLabel* empty = nullptr;
    QStringList terms;

    void filter() const {
        int visible = 0;
        for (const auto& group : groups) {
            bool any = false;
            for (auto* row : group.second) {
                const QString text = row->property("text").toString();
                bool match = true;
                for (const QString& word : terms)
                    match &= text.contains(word, Qt::CaseInsensitive);
                row->setVisible(match);
                any |= match;
            }
            group.first->setVisible(any);
            visible += any;
        }
        empty->setVisible(visible == 0 && !terms.isEmpty());
    }
};

}  // namespace

void pointCloudShowShortcuts(const QVector<PointCloudShortcutGroup>& groups,
                             QWidget* parent) {
    const bool dark = pointCloudDarkTheme(parent);
    QDialog dialog(parent, Qt::FramelessWindowHint | Qt::Dialog);
    dialog.setObjectName(QStringLiteral("pointcloudShortcutsDialog"));
    dialog.setAttribute(Qt::WA_TranslucentBackground);
    dialog.resize(600, 560);
    const QColor background = pointCloudThemeColor("background", dark);
    const QColor secondary = pointCloudThemeColor("background_secondary", dark);
    const QColor border = pointCloudThemeColor("border", dark);
    const QColor text = pointCloudThemeColor("text", dark);
    const QColor muted = background.lightness() > 127
                                 ? QColor(102, 102, 102)
                                 : pointCloudThemeColor("text_secondary", dark);
    dialog.setStyleSheet(
            QStringLiteral(
                    "QDialog { background: transparent; }"
                    "QFrame#shortcutCard { background-color: %1; border: 1px "
                    "solid %2;"
                    " border-radius: 16px; }"
                    "QLabel { color: %3; }"
                    "QLabel#shortcutTitle { font-size: 20px; font-weight: 600; "
                    "}"
                    "QLabel#shortcutGroup { color: %3; }"
                    "QLabel#shortcutKey { background-color: %4; border: 1px "
                    "solid %2;"
                    " border-radius: 4px; padding: 3px 8px; }"
                    "QPushButton#shortcutCloseButton { color: %3; font-size: "
                    "20px;"
                    " border: none; background: transparent; }"
                    "QPushButton#shortcutCloseButton:hover { background-color: "
                    "%4; }"
                    "QLineEdit { background-color: %1; color: %3; border: 1px "
                    "solid %2;"
                    " border-radius: 6px; padding: 6px 6px 6px 34px; }"
                    "QScrollArea { background: transparent; border: none; }"
                    "QWidget#shortcutContents { background: transparent; }")
                    .arg(secondary.name(), border.name(), text.name(),
                         secondary.name()));
    auto* outer = new QVBoxLayout(&dialog);
    outer->setContentsMargins(0, 0, 0, 0);
    auto* card = new QFrame(&dialog);
    card->setObjectName(QStringLiteral("shortcutCard"));
    outer->addWidget(card);
    auto* body = new QVBoxLayout(card);
    body->setContentsMargins(0, 0, 0, 0);
    body->setSpacing(12);
    auto* header = new QHBoxLayout;
    header->setContentsMargins(20, 0, 0, 0);
    auto* title = new QLabel(QCoreApplication::translate("PointCloudControls",
                                                         "Keyboard shortcuts"),
                             card);
    title->setObjectName(QStringLiteral("shortcutTitle"));
    header->addWidget(title);
    header->addStretch();
    auto* close = new QPushButton(QStringLiteral("\303\227"), card);
    close->setObjectName(QStringLiteral("shortcutCloseButton"));
    close->setFixedSize(48, 48);
    close->setFocusPolicy(Qt::NoFocus);
    close->setCursor(Qt::PointingHandCursor);
    QObject::connect(close, &QPushButton::clicked, &dialog, &QDialog::reject);
    header->addWidget(close);
    body->addLayout(header);
    auto* content = new QVBoxLayout;
    content->setContentsMargins(20, 0, 20, 20);
    content->setSpacing(12);
    body->addLayout(content);
    auto* searchRow = new QWidget(card);
    searchRow->setFixedHeight(32);
    auto* search = new QLineEdit(searchRow);
    search->setObjectName(QStringLiteral("shortcutSearch"));
    search->setPlaceholderText(QCoreApplication::translate("PointCloudControls",
                                                           "Search shortcuts"));
    search->setAccessibleName(QCoreApplication::translate("PointCloudControls",
                                                          "Search shortcuts"));
    search->setTextMargins(34, 0, 0, 0);
    auto* searchIcon = new QLabel(searchRow);
    searchIcon->setGeometry(12, 9, 14, 14);
    searchIcon->setPixmap(
            pointCloudSvgIcon("scan-search", muted).pixmap(14, 14));
    searchIcon->setAttribute(Qt::WA_TransparentForMouseEvents);
    auto* searchLayout = new QVBoxLayout(searchRow);
    searchLayout->setContentsMargins(0, 0, 0, 0);
    searchLayout->addWidget(search);
    content->addWidget(searchRow);
    auto* scroll = new QScrollArea(card);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    content->addWidget(scroll, 1);
    auto* contents = new QWidget;
    contents->setObjectName(QStringLiteral("shortcutContents"));
    scroll->setWidget(contents);
    auto* rows = new QVBoxLayout(contents);
    rows->setContentsMargins(0, 0, 12, 0);
    rows->setSpacing(4);
    QVector<QPair<QLabel*, QVector<QWidget*>>> index;
    for (const auto& group : groups) {
        auto* heading = new QLabel(group.title, contents);
        heading->setObjectName(QStringLiteral("shortcutGroup"));
        rows->addWidget(heading);
        QVector<QWidget*> members;
        for (const auto& shortcut : group.shortcuts) {
            auto* row = new QWidget(contents);
            auto* line = new QHBoxLayout(row);
            line->setContentsMargins(0, 7, 0, 7);
            line->setSpacing(6);
            auto* description = new QLabel(shortcut.description, row);
            description->setWordWrap(true);
            line->addWidget(description, 1);
            QString haystack = shortcut.description;
            for (const QString& key : shortcut.keys) {
                auto* label = new QLabel(key, row);
                label->setObjectName(QStringLiteral("shortcutKey"));
                line->addWidget(label);
                haystack += QLatin1Char(' ') + key;
            }
            // The description and keys drive the search.
            row->setProperty("text", haystack);
            rows->addWidget(row);
            members.append(row);
        }
        index.append({heading, members});
    }
    auto* empty =
            new QLabel(QCoreApplication::translate("PointCloudControls",
                                                   "No matching shortcuts"),
                       contents);
    empty->setAlignment(Qt::AlignCenter);
    empty->hide();
    rows->addWidget(empty);
    rows->addStretch();
    ShortcutSearch finder;
    finder.groups = index;
    finder.empty = empty;
    QObject::connect(
            search, &QLineEdit::textChanged, &dialog,
            [finder](const QString& text) mutable {
                finder.terms.clear();
                for (const QString& word : text.split(QLatin1Char(' ')))
                    if (!word.isEmpty()) finder.terms.append(word);
                finder.filter();
            });
    search->setFocus();
    dialog.exec();
}

// Upstream controls.py ClassDefinitionDialog.
PointCloudClassDialog::PointCloudClassDialog(
        const PointCloudTaskClass* original,
        const QSet<int>& usedIds,
        int suggestedId,
        bool detection,
        QWidget* parent)
    : QDialog(parent), m_usedIds(usedIds), m_editing(original != nullptr) {
    setWindowTitle(tr("Class definition"));
    setMinimumWidth(400);
    const bool dark = pointCloudDarkTheme(this);
    setStyleSheet(
            QStringLiteral("QLabel#classDefinitionError { color: %1; }"
                           "QPushButton#classColorPreview {"
                           " min-width: 0; min-height: 0; max-width: 22px;"
                           " max-height: 22px; padding: 0; border: none;"
                           " background-color: transparent; }"
                           "QPushButton#classDefinitionSave {"
                           " color: white; background-color: %2;"
                           " border-color: %2; }")
                    .arg(pointCloudThemeColor("error", dark).name(),
                         pointCloudThemeColor("primary", dark).name()));
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(20, 20, 20, 20);
    layout->setSpacing(16);
    auto* form = new QGridLayout;
    form->setHorizontalSpacing(16);
    form->setVerticalSpacing(12);
    form->setColumnStretch(1, 1);
    m_idInput = new QSpinBox(this);
    m_idInput->setObjectName(QStringLiteral("classDefinitionId"));
    m_idInput->setRange(detection ? 1 : 0, 65535);
    m_idInput->setValue(m_editing ? original->id : suggestedId);
    m_idInput->setEnabled(!m_editing);
    if (m_editing) m_idInput->setButtonSymbols(QAbstractSpinBox::NoButtons);
    m_idInput->setFocusPolicy(Qt::StrongFocus);
    m_idInput->installEventFilter(this);
    m_nameInput = new QLineEdit(m_editing ? original->name : QString(), this);
    m_nameInput->setObjectName(QStringLiteral("classDefinitionName"));
    m_nameInput->setPlaceholderText(tr("Class name"));
    m_colorInput = new QLineEdit(
            m_editing ? original->color.name() : QStringLiteral("#60A5FA"),
            this);
    m_colorInput->setObjectName(QStringLiteral("classDefinitionColor"));
    m_colorInput->setPlaceholderText(QStringLiteral("#RRGGBB"));
    m_colorInput->setMaxLength(7);
    m_colorButton = new QPushButton(m_colorInput);
    m_colorButton->setObjectName(QStringLiteral("classColorPreview"));
    m_colorButton->setFixedSize(22, 22);
    m_colorButton->setIconSize(QSize(22, 22));
    m_colorButton->setAutoDefault(false);
    m_colorButton->setToolTip(tr("Choose color"));
    m_colorButton->setAccessibleName(tr("Choose color"));
    connect(m_colorButton, &QPushButton::clicked, this,
            [this] { chooseColor(); });
    m_colorInput->setTextMargins(0, 0, 32, 0);
    auto* colorRow = new QHBoxLayout(m_colorInput);
    colorRow->setContentsMargins(0, 0, 8, 0);
    colorRow->setSpacing(0);
    colorRow->addStretch();
    colorRow->addWidget(m_colorButton, 0, Qt::AlignVCenter);
    const QVector<QPair<QString, QWidget*>> rows = {
            {detection ? tr("Class ID") : tr("Semantic ID"), m_idInput},
            {tr("Name"), m_nameInput},
            {tr("Color"), m_colorInput},
    };
    int row = 0;
    for (const auto& entry : rows) {
        auto* label = new QLabel(entry.first, this);
        label->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
        label->setBuddy(entry.second);
        form->addWidget(label, row, 0);
        form->addWidget(entry.second, row, 1);
        ++row;
    }
    layout->addLayout(form);
    m_errorLabel = new QLabel(this);
    m_errorLabel->setObjectName(QStringLiteral("classDefinitionError"));
    m_errorLabel->setWordWrap(true);
    m_errorLabel->setMinimumHeight(fontMetrics().height());
    form->addWidget(m_errorLabel, 3, 1);
    auto* buttons = new QHBoxLayout;
    buttons->setSpacing(12);
    m_saveButton = new QPushButton(tr("Save"), this);
    m_saveButton->setObjectName(QStringLiteral("classDefinitionSave"));
    m_cancelButton = new QPushButton(tr("Cancel"), this);
    m_cancelButton->setObjectName(QStringLiteral("classDefinitionCancel"));
    connect(m_saveButton, &QPushButton::clicked, this, &QDialog::accept);
    connect(m_cancelButton, &QPushButton::clicked, this, &QDialog::reject);
    buttons->addWidget(m_saveButton);
    buttons->addStretch();
    buttons->addWidget(m_cancelButton);
    form->addLayout(buttons, 4, 1);
    m_saveButton->setDefault(true);
    connect(m_nameInput, &QLineEdit::textChanged, m_errorLabel, &QLabel::clear);
    connect(m_idInput, qOverload<int>(&QSpinBox::valueChanged), m_errorLabel,
            &QLabel::clear);
    connect(m_colorInput, &QLineEdit::textChanged, m_errorLabel,
            &QLabel::clear);
    connect(m_colorInput, &QLineEdit::textChanged, this,
            [this] { updateColorPreview(); });
    updateColorPreview();
    m_nameInput->setFocus();
}

bool PointCloudClassDialog::eventFilter(QObject* watched, QEvent* event) {
    // Upstream: the ID spin box ignores the wheel unless it has focus.
    if (watched == m_idInput && event->type() == QEvent::Wheel &&
        !m_idInput->hasFocus()) {
        event->ignore();
        return true;
    }
    return QDialog::eventFilter(watched, event);
}

void PointCloudClassDialog::updateColorPreview() {
    const QColor color(m_colorInput->text().trimmed());
    QPixmap pixmap(48, 48);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(Qt::NoPen);
    painter.setBrush(color.isValid()
                             ? color
                             : pointCloudThemeColor("surface",
                                                    pointCloudDarkTheme(this)));
    painter.drawRoundedRect(QRectF(1, 1, 46, 46), 8, 8);
    painter.end();
    m_colorButton->setIcon(QIcon(pixmap));
}

QColor PointCloudClassDialog::pickColor(const QColor& initial) {
    return QColorDialog::getColor(initial, this, tr("Choose color"));
}

void PointCloudClassDialog::chooseColor() {
    const QColor color = pickColor(QColor(m_colorInput->text()));
    if (color.isValid()) m_colorInput->setText(color.name().toUpper());
}

PointCloudTaskClass PointCloudClassDialog::definition() const {
    PointCloudTaskClass definition;
    definition.id = m_idInput->value();
    definition.name = m_nameInput->text().trimmed();
    definition.color = QColor(m_colorInput->text().trimmed().toUpper());
    return definition;
}

void PointCloudClassDialog::accept() {
    const QString name = m_nameInput->text().trimmed();
    const QString color = m_colorInput->text().trimmed().toUpper();
    if (name.isEmpty()) {
        m_errorLabel->setText(tr("Enter a class name."));
        m_nameInput->setFocus();
        return;
    }
    static const QRegularExpression pattern(QStringLiteral("#[0-9A-Fa-f]{6}"));
    if (!pattern.match(color).hasMatch()) {
        m_errorLabel->setText(tr("Enter a color in #RRGGBB format."));
        m_colorInput->setFocus();
        return;
    }
    if (!m_editing && m_usedIds.contains(m_idInput->value())) {
        m_errorLabel->setText(tr("This semantic ID already has a definition."));
        m_idInput->setFocus();
        return;
    }
    QDialog::accept();
}
