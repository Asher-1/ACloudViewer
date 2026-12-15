// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "AnnotationLabelDialog.h"

#include <QCheckBox>
#include <QCompleter>
#include <QFile>
#include <QFrame>
#include <QGridLayout>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpressionValidator>
#include <QSvgRenderer>
#include <QTextEdit>
#include <QVBoxLayout>

#include "QtCompat.h"

namespace {

// Upstream utils/qt.py:new_icon -- currentColor SVG substituted with the
// dialog text color and rasterized into a 96x96 pixmap for crisp downsampling.
QIcon themedIcon(const QString& name, const QPalette& palette) {
    const QString base =
            QStringLiteral(":/CC/plugin/qAnyLabeling/images/") + name;
    const QString toolbar =
            QStringLiteral(":/CC/plugin/qAnyLabeling/images/toolbar/") + name +
            QStringLiteral(".svg");
    QFile svg(QFile::exists(toolbar) ? toolbar : base + QStringLiteral(".svg"));
    if (svg.open(QIODevice::ReadOnly)) {
        QByteArray data = svg.readAll();
        data.replace("currentColor",
                     palette.color(QPalette::WindowText).name().toUtf8());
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
    return QIcon(base + QStringLiteral(".png"));
}

}  // namespace

AnnotationLabelDialog::AnnotationLabelDialog(const QStringList& labels,
                                             bool sortLabels,
                                             bool showTextField,
                                             const QString& completion,
                                             bool fitToColumn,
                                             bool fitToRow,
                                             const QString& selected,
                                             QWidget* parent)
    : QDialog(parent),
      m_labels(labels),
      m_sortLabels(sortLabels),
      m_completion(completion) {
    setObjectName(QStringLiteral("LabelDialog"));
    // Upstream LabelDialog sets no window title; the application name shows.
    // Upstream label_dialog.py:LabelDialog.__init__ shell tokens (radius 8,
    // themed borders, 72x22 buttons) with the workspace palette.
    const bool dark = palette().color(QPalette::Window).lightness() < 128;
    const QString background =
            dark ? QStringLiteral("#1c1c1e") : QStringLiteral("#ffffff");
    const QString surface =
            dark ? QStringLiteral("#2c2c2e") : QStringLiteral("#f5f5f7");
    const QString border =
            dark ? QStringLiteral("#3a3a3c") : QStringLiteral("#E5E5E5");
    const QString borderLight =
            dark ? QStringLiteral("#48484a") : QStringLiteral("#d2d2d7");
    const QString text =
            dark ? QStringLiteral("#f5f5f7") : QStringLiteral("#1d1d1f");
    const QString highlight =
            dark ? QStringLiteral("#0A84FF") : QStringLiteral("#0071e3");
    setStyleSheet(
            QStringLiteral(
                    "QDialog#LabelDialog QLineEdit, "
                    "QDialog#LabelDialog QTextEdit, "
                    "QDialog#LabelDialog QListWidget {"
                    " background-color: %1; color: %2;"
                    " border: 1px solid %3; border-radius: 8px; margin: 0px;"
                    " selection-background-color: %4; selection-color: "
                    "#ffffff; }"
                    "QDialog#LabelDialog QLineEdit { padding: 2px 4px; }"
                    "QDialog#LabelDialog QTextEdit { padding: 4px; }"
                    "QDialog#LabelDialog QListWidget { padding: 0px; outline: "
                    "none; }"
                    "QDialog#LabelDialog QListWidget#AnnotationLabelDialogList "
                    "{"
                    " border: none; border-radius: 0px; }"
                    "QDialog#LabelDialog QListWidget::item {"
                    " padding: 2px 4px; border-radius: 0px; }"
                    "QDialog#LabelDialog QListWidget::item:selected {"
                    " background-color: %4; color: #ffffff; }"
                    "QDialog#LabelDialog QLineEdit:hover, "
                    "QDialog#LabelDialog QTextEdit:hover { border-color: %5; }"
                    "QDialog#LabelDialog QLineEdit:focus, "
                    "QDialog#LabelDialog QTextEdit:focus {"
                    " border: 1px solid %4; }"
                    "QDialog#LabelDialog QPushButton {"
                    " background-color: %6; color: %2;"
                    " border: 1px solid %3; border-radius: 8px; margin: 0px;"
                    " min-width: 72px; min-height: 22px; max-height: 22px;"
                    " padding: 0 8px; }"
                    "QDialog#LabelDialog QPushButton:hover {"
                    " background-color: %5; }"
                    "QDialog#LabelDialog QPushButton:pressed {"
                    " background-color: %3; }")
                    .arg(background, text, border, highlight, borderLight,
                         surface));
    const int controlHeight = 24;
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(10, 10, 10, 10);
    // Upstream layout_fields: a 4:2 grid with 6px horizontal spacing; the
    // label edit shares row 0 with Group ID and row 1 carries the linking
    // input plus its Add button.
    auto* fields = new QGridLayout;
    fields->setHorizontalSpacing(6);
    fields->setColumnStretch(0, 4);
    fields->setColumnStretch(1, 2);
    // Upstream creates the edit unconditionally; show_text_field only
    // controls whether it joins the layout.
    m_edit = new QLineEdit(selected, this);
    m_edit->setPlaceholderText(tr("Enter object label"));
    m_edit->setFixedHeight(controlHeight);
    m_edit->setValidator(new QRegularExpressionValidator(
            qtCompatRegExp(QStringLiteral("^[^ \\t].+")), this));
    if (showTextField) fields->addWidget(m_edit, 0, 0);
    m_groupEdit = new QLineEdit(this);
    m_groupEdit->setPlaceholderText(tr("Group ID"));
    m_groupEdit->setFixedHeight(controlHeight);
    m_groupEdit->setValidator(new QRegularExpressionValidator(
            qtCompatRegExp(QStringLiteral("\\d*")), this));
    m_groupEdit->setAlignment(Qt::AlignCenter);
    if (showTextField) fields->addWidget(m_groupEdit, 0, 1);
    m_linkingInput = new QLineEdit(this);
    m_linkingInput->setPlaceholderText(tr("Enter linking, e.g., [0,1]"));
    m_linkingInput->setFixedHeight(controlHeight);
    QFont linkingFont = m_linkingInput->font();
    linkingFont.setPointSize(8);
    m_linkingInput->setFont(linkingFont);
    fields->addWidget(m_linkingInput, 1, 0);
    auto* addLinkingButton = new QPushButton(tr("Add"), this);
    addLinkingButton->setFixedHeight(controlHeight);
    connect(addLinkingButton, &QPushButton::clicked, this,
            &AnnotationLabelDialog::addLinkingPair);
    fields->addWidget(addLinkingButton, 1, 1);
    layout->addLayout(fields);
    // Upstream linking_list stays hidden until the first pair is added.
    m_linkingList = new QListWidget(this);
    m_linkingList->setHidden(true);
    m_linkingList->setFixedHeight(m_linkingList->fontMetrics().height() * 4 +
                                  2 * m_linkingList->frameWidth());
    layout->addWidget(m_linkingList);
    // Upstream layout_button: the review radios sit in row 0 and their
    // confirm controls in row 1 (Pending -> useDifficult, Missed -> OK,
    // False Positive -> Cancel).
    auto* okButton = new QPushButton(tr("OK"), this);
    auto* cancelButton = new QPushButton(tr("Cancel"), this);
    okButton->setIcon(themedIcon(QStringLiteral("check"), palette()));
    cancelButton->setIcon(themedIcon(QStringLiteral("undo"), palette()));
    okButton->setFixedHeight(controlHeight);
    cancelButton->setFixedHeight(controlHeight);
    okButton->setDefault(true);
    connect(okButton, &QPushButton::clicked, this,
            &AnnotationLabelDialog::validate);
    connect(cancelButton, &QPushButton::clicked, this, &QDialog::reject);
    // Upstream edit_description: a 50px multi-line description field.
    m_description = new QTextEdit(this);
    m_description->setPlaceholderText(tr("Label description"));
    m_description->setFixedHeight(50);
    layout->addWidget(m_description);
    auto* reviewGrid = new QGridLayout;
    reviewGrid->setHorizontalSpacing(6);
    m_difficult = new QCheckBox(tr("useDifficult"), this);
    // Upstream get_checkbox_indicator_style plus the LabelDialog override:
    // primary fill with the white checkmark in both themes.
    m_difficult->setStyleSheet(
            QStringLiteral(
                    "QCheckBox { color: %1; }"
                    "QCheckBox::indicator { width: 16px; height: 16px;"
                    " border-radius: 4px; border: 1px solid %2;"
                    " background-color: %3; }"
                    "QCheckBox::indicator:hover { border-color: %4; }"
                    "QCheckBox::indicator:checked { background-color: %4;"
                    " border: 1px solid %4;"
                    " image: url(:/CC/plugin/qAnyLabeling/images/"
                    "checkmark-white.svg); }")
                    .arg(text, borderLight, background, highlight));
    const QStringList reviewStates{QStringLiteral("pending"),
                                   QStringLiteral("missed"),
                                   QStringLiteral("false_positive")};
    const QStringList reviewTitles{tr("Pending"), tr("Missed"),
                                   tr("False Positive")};
    QWidget* reviewControls[3] = {m_difficult, okButton, cancelButton};
    for (int i = 0; i < reviewStates.size(); ++i) {
        auto* radio = new QRadioButton(reviewTitles.at(i), this);
        radio->setStyleSheet(
                QStringLiteral(
                        "QRadioButton { color: %1; spacing: 6px; }"
                        "QRadioButton::indicator { width: 14px; height: 14px;"
                        " border: 1px solid %2; border-radius: 8px;"
                        " background-color: %3; }"
                        "QRadioButton::indicator:checked { border-color: %4;"
                        " background: qradialgradient(cx: 0.5, cy: 0.5, "
                        "radius: 0.5,"
                        " fx: 0.5, fy: 0.5, stop: 0 %4, stop: 0.5 %4,"
                        " stop: 0.6 %3, stop: 1 %3); }"
                        "QRadioButton::indicator:hover { border-color: %4; }")
                        .arg(text, borderLight, background, highlight));
        m_reviewButtons.insert(reviewStates.at(i), radio);
        reviewGrid->addWidget(radio, 0, i);
        if (reviewControls[i]) reviewGrid->addWidget(reviewControls[i], 1, i);
        reviewGrid->setColumnStretch(i, 1);
    }
    m_reviewButtons[QStringLiteral("pending")]->setChecked(true);
    layout->addLayout(reviewGrid);
    // Upstream label_list lives inside a RoundedPanel(radius=8) with zero
    // margins/spacing; the panel carries the border, the list stays flat.
    auto* labelPanel = new QFrame(this);
    labelPanel->setObjectName(QStringLiteral("labelChoicesPanel"));
    labelPanel->setStyleSheet(
            QStringLiteral("QFrame#labelChoicesPanel { background-color: %1;"
                           " border: 1px solid %2; border-radius: 8px; }")
                    .arg(background, border));
    auto* panelLayout = new QVBoxLayout(labelPanel);
    panelLayout->setContentsMargins(0, 0, 0, 0);
    panelLayout->setSpacing(0);
    m_list = new QListWidget(labelPanel);
    m_list->setObjectName(QStringLiteral("AnnotationLabelDialogList"));
    // fit_to_content: upstream turns the matching scrollbar off and grows
    // with the contents instead of using a fixed size.
    if (fitToRow) m_list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    if (fitToColumn) m_list->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    panelLayout->addWidget(m_list);
    layout->addWidget(labelPanel, 1);
    // Label Flags template fields render under the list when the template
    // defines flags for the shape's label (setFlagFields).
    m_flagLayout = new QVBoxLayout;
    m_flagLayout->setContentsMargins(0, 0, 0, 0);
    layout->addLayout(m_flagLayout);
    // Upstream label_selected / label_double_clicked: picking a list entry
    // fills the edit; double-click validates instead of accepting blindly.
    connect(m_list, &QListWidget::currentItemChanged, this,
            [this](QListWidgetItem* current, QListWidgetItem*) {
                m_edit->setText(current ? current->text() : QString());
            });
    connect(m_list, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem*) { validate(); });
    connect(m_edit, &QLineEdit::editingFinished, this,
            [this]() { m_edit->setText(m_edit->text().trimmed()); });
    populateList();
    // Upstream completion: startswith completes inline, contains pops up a
    // contains-filtered list; the label list itself is never filtered.
    auto* completer = new QCompleter(this);
    if (m_completion == QStringLiteral("contains")) {
        completer->setCompletionMode(QCompleter::PopupCompletion);
        completer->setFilterMode(Qt::MatchContains);
    } else {
        completer->setCompletionMode(QCompleter::InlineCompletion);
    }
    completer->setModel(m_list->model());
    m_edit->setCompleter(completer);
    m_edit->setSelection(0, m_edit->text().size());
    m_edit->setFocus();
    adjustSize();
    if (fitToColumn || fitToRow) {
        const int rows = qMin(m_list->count(), 12);
        if (rows > 0) {
            const int rowHeight = m_list->sizeHintForRow(0);
            if (rowHeight > 0)
                resize(width(), height() + rowHeight * rows - m_list->height());
        }
    }
}

QString AnnotationLabelDialog::selectedLabel() const {
    if (m_edit) return m_edit->text().trimmed();
    if (m_list->currentItem()) return m_list->currentItem()->text().trimmed();
    return QString();
}

void AnnotationLabelDialog::setFlagFields(const QStringList& flags,
                                          const QJsonObject& currentFlags) {
    if (!m_flagLayout) return;
    m_flagNames = flags;
    m_currentFlags = currentFlags;
    // Reuse on repeated opens inside one dialog lifetime.
    while (m_flagLayout->count() > 0) {
        QLayoutItem* item = m_flagLayout->takeAt(0);
        if (item->widget()) item->widget()->deleteLater();
        delete item;
    }
    if (flags.isEmpty()) return;
    auto* title = new QLabel(tr("Flags"), this);
    m_flagLayout->addWidget(title);
    for (const QString& flag : flags) {
        auto* box = new QCheckBox(flag, this);
        box->setObjectName(QStringLiteral("AnnotationLabelFlag_%1").arg(flag));
        box->setChecked(currentFlags.value(flag).toBool(false));
        m_flagLayout->addWidget(box);
    }
    adjustSize();
}

QJsonObject AnnotationLabelDialog::selectedFlags() const {
    QJsonObject flags;
    if (!m_flagLayout) return flags;
    for (int i = 0; i < m_flagLayout->count(); ++i) {
        auto* box = qobject_cast<QCheckBox*>(m_flagLayout->itemAt(i)->widget());
        if (box) flags.insert(box->text(), box->isChecked());
    }
    return flags;
}

void AnnotationLabelDialog::setReviewStatus(const QString& status) {
    auto* button = m_reviewButtons.value(status);
    if (button)
        button->setChecked(true);
    else if (!m_reviewButtons.isEmpty())
        m_reviewButtons.constBegin().value()->setChecked(true);
}

QString AnnotationLabelDialog::selectedReviewStatus() const {
    for (auto it = m_reviewButtons.constBegin();
         it != m_reviewButtons.constEnd(); ++it)
        if (it.value()->isChecked()) return it.key();
    return QStringLiteral("pending");
}

void AnnotationLabelDialog::populateList() {
    if (!m_list) return;
    m_list->clear();
    QStringList labels = m_labels;
    if (m_sortLabels) labels.sort();
    m_list->addItems(labels);
    // Upstream pop_up selects the exact-match entry for the initial text.
    const QString initial = m_edit->text();
    for (int i = 0; i < m_list->count(); ++i) {
        if (m_list->item(i)->text() == initial) {
            m_list->setCurrentRow(i);
            break;
        }
    }
}

void AnnotationLabelDialog::validate() {
    // Upstream validate: OK only accepts a non-empty trimmed label.
    if (!m_edit->text().trimmed().isEmpty()) accept();
}

void AnnotationLabelDialog::addLinkingPair() {
    // Upstream add_linking_pair: a two-integer JSON list, duplicate-checked.
    const QString text = m_linkingInput->text().trimmed();
    QJsonParseError error;
    const QJsonDocument parsed = QJsonDocument::fromJson(text.toUtf8(), &error);
    const QJsonArray pair = parsed.array();
    bool valid = error.error == QJsonParseError::NoError && parsed.isArray() &&
                 pair.size() == 2;
    if (valid) {
        for (const QJsonValue& value : pair) {
            if (!value.isDouble() ||
                value.toDouble() != static_cast<int>(value.toDouble()))
                valid = false;
        }
    }
    if (!valid) {
        QMessageBox::warning(
                this, tr("Invalid Input"),
                tr("Please enter a valid list of linking pairs like [1,2]."));
        return;
    }
    for (int i = 0; i < m_linkingList->count(); ++i) {
        if (m_linkingList->item(i)->data(Qt::UserRole).toJsonArray() == pair) {
            QMessageBox::warning(this, tr("Duplicate Entry"),
                                 tr("This linking pair already exists."));
            return;
        }
    }
    auto* item = new QListWidgetItem(QStringLiteral("[%1, %2]")
                                             .arg(pair.at(0).toInt())
                                             .arg(pair.at(1).toInt()));
    item->setData(Qt::UserRole, pair);
    m_linkingList->addItem(item);
    m_linkingInput->clear();
    m_linkingList->setHidden(false);
}

void AnnotationLabelDialog::setLabelContext(
        const AnnotationLabelContext& context) {
    m_groupEdit->setText(context.groupId.isValid()
                                 ? QString::number(context.groupId.toInt())
                                 : QString());
    m_description->setPlainText(context.description);
    m_difficult->setChecked(context.difficult);
    // Upstream reset_linking: deduplicated pairs, list hidden when empty.
    m_linkingList->clear();
    QJsonArray unique;
    for (const QJsonValue& value : context.kieLinking) {
        const QJsonArray pair = value.toArray();
        if (pair.size() != 2) continue;
        bool duplicate = false;
        for (const QJsonValue& existing : unique) {
            if (existing.toArray() == pair) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        unique.append(pair);
        auto* item = new QListWidgetItem(QStringLiteral("[%1, %2]")
                                                 .arg(pair.at(0).toInt())
                                                 .arg(pair.at(1).toInt()));
        item->setData(Qt::UserRole, pair);
        m_linkingList->addItem(item);
    }
    m_linkingList->setHidden(unique.isEmpty());
}

AnnotationLabelContext AnnotationLabelDialog::labelContext() const {
    AnnotationLabelContext context;
    if (!m_groupEdit->text().isEmpty())
        context.groupId = m_groupEdit->text().toInt();
    context.description = m_description->toPlainText();
    context.difficult = m_difficult->isChecked();
    for (int i = 0; i < m_linkingList->count(); ++i)
        context.kieLinking.append(
                m_linkingList->item(i)->data(Qt::UserRole).toJsonArray());
    return context;
}

void AnnotationLabelDialog::keyPressEvent(QKeyEvent* event) {
    // Upstream keyPressEvent: Delete removes the selected linking pairs.
    if (event->key() == Qt::Key_Delete && m_linkingList) {
        const QList<QListWidgetItem*> selected = m_linkingList->selectedItems();
        for (QListWidgetItem* item : selected)
            delete m_linkingList->takeItem(m_linkingList->row(item));
        if (!selected.isEmpty()) return;
    }
    // Enter accepts the highlighted list entry when the text field already
    // matches it exactly, mirroring the source dialog keyboard flow.
    if (event->key() == Qt::Key_Down || event->key() == Qt::Key_Up) {
        if (m_list) {
            const int delta = event->key() == Qt::Key_Down ? 1 : -1;
            const int row = m_list->currentRow() + delta;
            if (row >= 0 && row < m_list->count()) m_list->setCurrentRow(row);
        }
        return;
    }
    QDialog::keyPressEvent(event);
}
