// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QFrame>
#include <QPoint>
#include <QSet>
#include <QStringList>
#include <QVector>
#include <functional>

class AnnotationImageTagChip;
class AnnotationImageTagsFlowLayout;
class QLineEdit;
class QPushButton;
class QScrollArea;
class QWidget;

/** Upstream widgets/image_tags_widget.py:ImageTagsWidget -- the bottom image
 *  tag bar rendered as a flow of rounded chips with inline round icon
 *  buttons (add / batch delete / copy all), inline add/edit editors and a
 *  batch selection mode.  The widget owns its mode state machine; the host
 *  window only supplies the per-tag color callback and consumes tagsChanged
 *  to persist the sidecar "tags" array. */
class AnnotationImageTags final : public QFrame {
    Q_OBJECT
public:
    explicit AnnotationImageTags(
            std::function<QColor(const QString&)> colorForTag,
            QWidget* parent = nullptr);

    // Q_INVOKABLE so out-of-process UI contract tests can reach the model
    // through the meta object (the plugin is loaded via QPluginLoader).
    Q_INVOKABLE QStringList tags() const { return m_tags; }
    /** Replace the tag list; any active add/edit/batch mode is cancelled. */
    Q_INVOKABLE void setTags(const QStringList& tags);
    /** Re-apply the color callback to every chip (shape colors changed). */
    void refreshColors();
    /** Upstream set_interactions_enabled: false until an image is loaded. */
    void setInteractionsEnabled(bool enabled);
    /** Upstream finish_for_image_change: commit or cancel the active mode
     *  before the host switches to another image. */
    void finishForImageChange();

    // Callbacks invoked by the internal chip/editor/drop widgets defined in
    // the implementation file; they are public only for that collaboration.
    void startAdd();
    void startEdit(int index);
    void requestDeleteTag(int index);
    void toggleSelection(int index);
    void startDrag(int index, QWidget* chip);
    void commitActiveInput();
    void cancelInput();
    void showStatus(const QString& message);
    void updateDragTarget(const QPoint& position);
    void clearDragTarget();
    void finishDrag(int source, const QPoint& position);

signals:
    void tagsChanged(const QStringList& tags);
    void statusMessage(const QString& message);

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    enum Mode { Normal, Add, Edit, Batch };

    void render();
    void refreshHeight();
    QLineEdit* createInput(const QString& text);
    QString nextDefaultTag() const;
    void setInputAppearance(QLineEdit* editor, const QColor& color);
    void showInputHint();
    void focusEditor(QLineEdit* editor, bool selectAll);
    QString validateInput(const QString& text, int currentIndex, bool* ok);
    void showInputError(const QString& message);
    bool commitAdd();
    bool commitEdit();
    void startBatchMode();
    void toggleSelectAll();
    void updateBatchControls();
    void deleteSelected();
    void cancelBatchMode();
    void copyAllTags();
    bool confirmSingleDelete(int index);
    bool confirmBatchDelete();
    int targetIndex(const QPoint& position) const;
    void addBatchActionButtons();
    QPushButton* createBatchActionButton(const QString& text,
                                         const QString& objectName);
    QPushButton* createRoundActionButton(const QString& icon,
                                         const QString& objectName,
                                         const QString& tooltip);

    std::function<QColor(const QString&)> m_colorForTag;
    QStringList m_tags;
    QVector<AnnotationImageTagChip*> m_chips;
    Mode m_mode = Normal;
    QSet<int> m_selected;
    int m_editingIndex = -1;
    QLineEdit* m_input = nullptr;
    int m_dropIndex = -1;
    bool m_interactionsEnabled = false;
    QPushButton* m_copyAllButton = nullptr;
    QPushButton* m_selectAllButton = nullptr;
    QPushButton* m_deleteSelectedButton = nullptr;
    QPushButton* m_cancelButton = nullptr;
    QWidget* m_content = nullptr;
    QScrollArea* m_scroll = nullptr;
    AnnotationImageTagsFlowLayout* m_flow = nullptr;
};