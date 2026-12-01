// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <QColor>
#include <QDialog>
#include <QFrame>
#include <QHBoxLayout>
#include <QListWidget>
#include <QPersistentModelIndex>
#include <QPointer>
#include <QRect>
#include <QScrollArea>
#include <QSet>
#include <QSlider>
#include <QString>
#include <QVector>

class QAction;
class QModelIndex;
class QMouseEvent;
class QPaintEvent;
class QToolButton;
class QWidget;
class QListWidgetItem;
class QLabel;
class QLineEdit;
class QSpinBox;
class QPushButton;
struct PointCloudTaskClass;

struct PointCloudShortcut {
    QString description;
    QStringList keys;
};

struct PointCloudShortcutGroup {
    QString title;
    QVector<PointCloudShortcut> shortcuts;
};

// Theme color composed into the point cloud styles (pointcloud_theme_*).
QColor pointCloudThemeColor(const char* key, bool dark);
bool pointCloudDarkTheme(const QWidget* widget);

// Upstream pointcloud_dialog.py _icon: the named glyph tinted with the theme
// text color (upstream new_icon(..., "svg").pixmap(36, 36) Normal/Disabled).
QIcon pointCloudTintedIcon(const QString& name, bool dark);

// Upstream _tool_button: a fixed icon-only button bound to an action. A
// QToolButton does not follow the visibility of its default action, so the
// button mirrors the action on every change.
QToolButton* pointCloudToolButton(QAction* action,
                                  QWidget* parent,
                                  int size = 30,
                                  const char* property = nullptr);

// Upstream controls.py PointCloudToolScrollArea: a 42px row that scrolls
// horizontally with the wheel; 16px scrollbar below the row when needed.
class PointCloudToolScrollArea final : public QScrollArea {
    Q_OBJECT

public:
    explicit PointCloudToolScrollArea(QWidget* content, QWidget* parent);

protected:
    void wheelEvent(QWheelEvent* event) override;
};

// Upstream controls.py PointSizeSlider: a 1..10 track with ten ticks and a
// round handle, pressed or dragged anywhere on the track.
class PointCloudPointSizeSlider final : public QSlider {
    Q_OBJECT

public:
    explicit PointCloudPointSizeSlider(QWidget* parent);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    void setValueAt(int x);
};

// Upstream controls.py PointSizePopup: the rounded popup anchored below the
// point size button with a live title, the slider and a hint.
class PointCloudPointSizePopup final : public QFrame {
    Q_OBJECT

public:
    explicit PointCloudPointSizePopup(QWidget* parent);
    int value() const { return m_slider->value(); }
    void setValue(int value) { m_slider->setValue(value); }
    void showBelow(QWidget* button);

signals:
    void valueChanged(int value);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    PointCloudPointSizeSlider* m_slider = nullptr;
    class QLabel* m_title = nullptr;
};

// Upstream controls.py PointCloudListWidget (object_controls=True) with its
// _RemoveDelegate: a 28px row over the class color whose text runs from the
// left inset to the lock control. A hovered or locked row shows lock/unlock,
// a hovered or hidden row shows eye/eye-off over the check state, and a
// hovered row shows the trash when removal is allowed (35% opacity when the
// row is not removable). A control acts only when press and release land on
// the same row and control.
class PointCloudListWidget final : public QListWidget {
    Q_OBJECT

public:
    // QListWidgetItem roles; UserRole and UserRole + 1 stay with the caller.
    enum ItemRole {
        LockedRole = Qt::UserRole + 2,
        // Unset means removable.
        RemovableRole = Qt::UserRole + 3
    };
    enum class Control { None, Lock, Visibility, Remove };

    PointCloudListWidget(bool allowRemove,
                         bool toggleSelection,
                         const QString& removeTooltip,
                         QWidget* parent = nullptr);
    bool allowRemove() const { return m_allowRemove; }
    bool isRemovable(const QModelIndex& index) const;
    QRect removeRect(const QModelIndex& index) const;
    QRect visibilityRect(const QModelIndex& index) const;
    QRect lockRect(const QModelIndex& index) const;
    QPair<QModelIndex, Control> controlAt(const QPoint& position) const;
    // Upstream set_header: the panel header row whose right edge follows the
    // viewport, so the header buttons stay over the row control columns even
    // when a vertical scrollbar shrinks the viewport.
    void setHeaderLayout(QHBoxLayout* header);

signals:
    void lockRequested(QListWidgetItem* item);
    void removeRequested(QListWidgetItem* item);

protected:
    void mousePressEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    bool viewportEvent(QEvent* event) override;

private:
    void alignHeader();
    bool m_allowRemove;
    bool m_toggleSelection;
    QString m_removeTooltip;
    bool m_skipRelease = false;
    Control m_pressedControl = Control::None;
    QPersistentModelIndex m_pressedRow;
    QPointer<QHBoxLayout> m_header;
};

// Upstream _update_file_item: the 16px reviewed/not-reviewed dot.
QIcon pointCloudReviewedIcon(bool reviewed, bool dark);

// Upstream controls.py ShortcutsDialog: a frameless searchable card.
void pointCloudShowShortcuts(const QVector<PointCloudShortcutGroup>& groups,
                             QWidget* parent);

// Upstream controls.py ClassDefinitionDialog: inline validation for the name,
// the #RRGGBB color and, for a new definition, the unused ID; the ID spin box
// is locked while editing. The color preview is a 22px button embedded at the
// right edge of the color input. Not final: tests stand in for the color
// dialog through pickColor.
class PointCloudClassDialog : public QDialog {
    Q_OBJECT

public:
    // A null definition starts a new entry with suggestedId; detection IDs
    // start at 1 ("Class ID"), segmentation at 0 ("Semantic ID").
    PointCloudClassDialog(const PointCloudTaskClass* original,
                          const QSet<int>& usedIds,
                          int suggestedId,
                          bool detection,
                          QWidget* parent);
    PointCloudTaskClass definition() const;

public slots:
    void accept() override;

protected:
    // The QColorDialog.getColor injection point (upstream patch target).
    virtual QColor pickColor(const QColor& initial);
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void updateColorPreview();
    void chooseColor();

    QLabel* m_errorLabel = nullptr;
    QLineEdit* m_nameInput = nullptr;
    QLineEdit* m_colorInput = nullptr;
    QSpinBox* m_idInput = nullptr;
    QPushButton* m_colorButton = nullptr;
    QPushButton* m_saveButton = nullptr;
    QPushButton* m_cancelButton = nullptr;
    QSet<int> m_usedIds;
    bool m_editing = false;
};
