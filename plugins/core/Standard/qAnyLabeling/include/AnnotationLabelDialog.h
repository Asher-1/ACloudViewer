// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QDialog>
#include <QHash>
#include <QJsonArray>
#include <QJsonObject>
#include <QVariant>

class QCheckBox;
class QLineEdit;
class QListWidget;
class QRadioButton;
class QTextEdit;
class QVBoxLayout;

/** Upstream label_dialog.py pop_up shape context: group id, description,
 *  difficult flag and KIE linking pairs travel with the label edit. */
struct AnnotationLabelContext {
    QVariant groupId;  // int when set, invalid otherwise
    QString description;
    bool difficult = false;
    QJsonArray kieLinking;
};

/** Source-compatible label editing dialog: the text field completes against
 *  the label list (label_completion: startswith inline / contains popup),
 *  the list can be sorted (sort_labels), the text field can be hidden
 *  (show_label_text_field), and the dialog resizes to content
 *  (fit_to_content.column/row). Group ID, linking pairs, description and
 *  useDifficult mirror the upstream fields; when a Label Flags template
 *  defines flags for a label, checkbox fields are rendered for the shape
 *  being labeled. */
class AnnotationLabelDialog final : public QDialog {
    Q_OBJECT
public:
    explicit AnnotationLabelDialog(const QStringList& labels,
                                   bool sortLabels,
                                   bool showTextField,
                                   const QString& completion,
                                   bool fitToColumn,
                                   bool fitToRow,
                                   const QString& selected,
                                   QWidget* parent = nullptr);

    /** Render a checkbox per flag for the labeled shape; checked states
     *  initialize from the shape's current flags object. */
    void setFlagFields(const QStringList& flags,
                       const QJsonObject& currentFlags);
    QString selectedLabel() const;
    QJsonObject selectedFlags() const;
    // Upstream 02c8bd91: the three-state object review selector
    // (pending/missed/false_positive); pending stays the default.
    void setReviewStatus(const QString& status);
    QString selectedReviewStatus() const;
    // Upstream pop_up()/get_* accessors for the non-label shape fields.
    void setLabelContext(const AnnotationLabelContext& context);
    AnnotationLabelContext labelContext() const;

protected:
    void keyPressEvent(QKeyEvent* event) override;

private:
    void populateList();
    void validate();
    void addLinkingPair();

    QLineEdit* m_edit = nullptr;
    QLineEdit* m_groupEdit = nullptr;
    QLineEdit* m_linkingInput = nullptr;
    QListWidget* m_linkingList = nullptr;
    QTextEdit* m_description = nullptr;
    QCheckBox* m_difficult = nullptr;
    QListWidget* m_list = nullptr;
    QVBoxLayout* m_flagLayout = nullptr;
    QHash<QString, QRadioButton*> m_reviewButtons;
    QStringList m_labels;
    QStringList m_flagNames;
    QJsonObject m_currentFlags;
    bool m_sortLabels = true;
    QString m_completion;
};
