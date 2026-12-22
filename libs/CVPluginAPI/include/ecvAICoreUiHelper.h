// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Shared UI helpers for AICore-based plugin dialogs (qDA3, qDeepLSD,
// qFaceDetect, qLightGlue, qFreeSplatter, qRFDetr, qRMBG, qYOLO).
//
// Provides DPI-aware sizing, consistent spacing/margins, unified button
// styling, and compact grid-layout helpers so every plugin dialog behaves
// consistently across platforms (Linux, macOS, Windows), screen resolutions,
// and Qt 5/6.
// ----------------------------------------------------------------------------

#pragma once

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPointer>
#include <QProgressBar>
#include <QPushButton>
#include <QScreen>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QSpinBox>
#include <QStringList>
#include <QStyle>
#include <QTabWidget>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>

#include "ecvDownloadProgressFormat.h"

// ---------------------------------------------------------------------------
//  DPI-aware logical-pixel helpers
// ---------------------------------------------------------------------------

namespace ecvAICoreUi {

/// Bind a workspace launcher to the lifetime of its actual window. Checked
/// means the workspace is open (also while minimized), not that an inference is
/// busy. Call once when the plugin creates its persistent workspace, never for
/// momentary commands such as Run/Browse or for actions controlling a service.
inline void bindDialogAction(QAction* action, QWidget* window) {
    if (!action || !window) return;
    class WorkspaceActionBinding final : public QObject {
    public:
        WorkspaceActionBinding(QAction* action, QWidget* window)
            : QObject(window), m_action(action), m_window(window) {
            action->setCheckable(true);
            window->installEventFilter(this);
            // A launcher's existing triggered handler shows/raises the window.
            // Resync afterwards: clicking an already-open checkable QAction
            // would otherwise toggle its check off without hiding the window.
            connect(action, &QAction::triggered, this, [this]() {
                if (m_window && m_window->isMinimized()) {
                    m_window->setWindowState(m_window->windowState() &
                                             ~Qt::WindowMinimized);
                    m_window->show();
                }
                sync();
            });
            connect(window, &QObject::destroyed, action, [action]() {
                const QSignalBlocker blocker(action);
                action->setChecked(false);
            });
            sync();
        }

    protected:
        bool eventFilter(QObject* watched, QEvent* event) override {
            if (watched == m_window &&
                (event->type() == QEvent::Show ||
                 event->type() == QEvent::Hide ||
                 event->type() == QEvent::WindowStateChange))
                sync();
            return false;
        }

    private:
        void sync() {
            if (!m_action || !m_window) return;
            const QSignalBlocker blocker(m_action);
            m_action->setChecked(m_window->isVisible());
        }
        QPointer<QAction> m_action;
        QPointer<QWidget> m_window;
    };
    new WorkspaceActionBinding(action, window);
}

/// Multiply a nominal (96-dpi) pixel size by the screen's logical DPI factor.
/// Keeps button heights, preview thumbnails, and minimum sizes consistent
/// across monitors with different scaling.
inline int dpiScaled(int px) {
    const QScreen* screen = QGuiApplication::primaryScreen();
    const qreal dpi = screen ? screen->logicalDotsPerInch() : 96.0;
    return qMax(px, qRound(px * dpi / 96.0));
}

/// DPI-aware spinbox / combo / line-edit height so inline widgets match
/// push-button height regardless of platform style.
inline int controlHeight() { return dpiScaled(24); }

// ---------------------------------------------------------------------------
//  Spacing & margin constants
// ---------------------------------------------------------------------------

/// Tight margins for tab-page layouts — keeps content compact while
/// leaving enough breathing room.
inline QMargins tabMargins() { return QMargins(4, 4, 4, 4); }

/// Even tighter margins for in-group rows (custom model path, threshold
/// rows, etc.).
inline QMargins rowMargins() { return QMargins(0, 0, 0, 0); }

/// Standard vertical spacing between rows inside a group box / tab.
inline int vSpacing() { return 4; }

/// Tighter vertical spacing for dense parameter rows.
inline int tightVSpacing() { return 2; }

/// Horizontal spacing between adjacent controls.
inline int hSpacing() { return 6; }

/// Horizontal spacing inside a row of tightly packed controls.
inline int tightHSpacing() { return 4; }

/// Default minimum width for numeric spinboxes (threshold, threads, etc.).
inline int compactSpinWidth() { return dpiScaled(72); }

/// Default width for "Browse…" buttons.
inline int browseBtnWidth() { return dpiScaled(72); }

/// Preview thumbnail size — DPI-aware so it looks consistent on HiDPI.
inline int previewSize() { return dpiScaled(96); }

/// Small preview thumbnail size for slot-based displays (e.g. LightGlue).
inline int slotPreviewSize() { return dpiScaled(88); }

/// Maximum height of the DB-image list widget.
inline int dbListMaxHeight() { return dpiScaled(140); }

/// Maximum height of the file-pool list widget (LightGlue).
inline int filePoolMaxHeight() { return dpiScaled(120); }

// ---------------------------------------------------------------------------
//  Label helpers
// ---------------------------------------------------------------------------

/// Left-aligned form label with fixed width for two-column grids.
inline QLabel* makeLabel(const QString& text, int fixedWidth = -1) {
    auto* label = new QLabel(text);
    label->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    if (fixedWidth > 0) {
        label->setFixedWidth(dpiScaled(fixedWidth));
        label->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Preferred);
    } else {
        label->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Preferred);
    }
    return label;
}

/// Muted helper / hint label for descriptions.
inline QLabel* makeHintLabel(const QString& text, QWidget* parent = nullptr) {
    auto* label = new QLabel(text, parent);
    label->setWordWrap(true);
    label->setStyleSheet(
            QStringLiteral("color: #666; font-size: 11px; padding: 1px 0;"));
    label->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Minimum);
    return label;
}

// ---------------------------------------------------------------------------
//  Button helpers
// ---------------------------------------------------------------------------

/// Prominent sample-data action shared by every plugin in all appearance modes.
/// This semantic emphasis is intentional, not a replacement for ordinary
/// chrome.
inline QPushButton* makeSampleDataBtn(QWidget* parent = nullptr) {
    auto* btn = new QPushButton(QStringLiteral("\U0001f9ea  Try sample data"),
                                parent);
    btn->setProperty("ecvRole", QStringLiteral("sample-data"));
    btn->setStyleSheet(
            "QPushButton[ecvRole=\"sample-data\"] { background: #00897b; "
            "color: white; font-weight: bold; border: none; border-radius: "
            "4px; "
            "padding: 5px 12px; }"
            "QPushButton[ecvRole=\"sample-data\"]:hover { background: #00796b; "
            "}"
            "QPushButton[ecvRole=\"sample-data\"]:pressed { background: "
            "#00695c; }"
            "QPushButton[ecvRole=\"sample-data\"]:disabled { background: "
            "#b2dfdb; "
            "color: #506b67; }");
    btn->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
    return btn;
}

/// Standard "Browse…" button.
inline QPushButton* makeBrowseBtn(const QString& text,
                                  QWidget* parent = nullptr) {
    auto* btn = new QPushButton(text, parent);
    btn->setFixedWidth(browseBtnWidth());
    btn->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    return btn;
}

/// Image-input file dialog shared by every AICore plugin. The dialog opens
/// in the directory of the current input (after a test-data auto-fill or a
/// previous pick the user stays in that directory). When the field is
/// empty or stale the caller's own directory memory (\p fallbackDir, e.g.
/// the plugin's lastImageFileDir setting) applies, then Qt's own memory.
inline QString browseInputImage(QWidget* parent,
                                const QString& currentPath,
                                const QString& title = {},
                                const QString& fallbackDir = {}) {
    QString dir = fallbackDir;
    const QFileInfo info(currentPath.trimmed());
    if (info.isFile()) dir = info.absolutePath();
    return QFileDialog::getOpenFileName(
            parent, title.isEmpty() ? QObject::tr("Select input image") : title,
            dir,
            QObject::tr(
                    "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;"
                    "All files (*)"));
}

/// Multi-select variant of browseInputImage (image-list dialogs).
inline QStringList browseInputImages(QWidget* parent,
                                     const QString& currentPath,
                                     const QString& title = {},
                                     const QString& fallbackDir = {}) {
    QString dir = fallbackDir;
    const QFileInfo info(currentPath.trimmed());
    if (info.isFile()) dir = info.absolutePath();
    return QFileDialog::getOpenFileNames(
            parent,
            title.isEmpty() ? QObject::tr("Select input images") : title, dir,
            QObject::tr(
                    "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;"
                    "All files (*)"));
}

// ---------------------------------------------------------------------------
//  SpinBox helpers
// ---------------------------------------------------------------------------

inline void setCompactDoubleSpin(QDoubleSpinBox* spin) {
    if (!spin) return;
    spin->setFixedWidth(compactSpinWidth());
    spin->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
}

inline void setCompactSpin(QSpinBox* spin) {
    if (!spin) return;
    spin->setFixedWidth(compactSpinWidth());
    spin->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
}

// ---------------------------------------------------------------------------
//  Layout helpers
// ---------------------------------------------------------------------------

/// Apply standard tab-page layout margins and spacing.
inline void setupTabLayout(QVBoxLayout* layout) {
    if (!layout) return;
    layout->setContentsMargins(tabMargins());
    layout->setSpacing(vSpacing());
}

/// Configure a QGridLayout as a compact two-column form (4 columns: label,
/// field, label, field) with consistent spacing.
inline void setupFormGrid(QGridLayout* grid, int labelColWidth = 0) {
    if (!grid) return;
    grid->setHorizontalSpacing(hSpacing());
    grid->setVerticalSpacing(tightVSpacing());
    grid->setContentsMargins(rowMargins());
    if (labelColWidth > 0) {
        grid->setColumnMinimumWidth(0, dpiScaled(labelColWidth));
        grid->setColumnMinimumWidth(2, dpiScaled(labelColWidth));
    }
    grid->setColumnStretch(0, 0);
    grid->setColumnStretch(1, 1);
    grid->setColumnStretch(2, 0);
    grid->setColumnStretch(3, 1);
}

/// Tighten a group box: Maximum vertical size policy + reduced margins.
inline void tightenGroupBox(QGroupBox* box) {
    if (!box) return;
    box->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Maximum);
    // Remove the extra vertical margin that QGroupBox leaves above the
    // title so it sits tight against the preceding group.
    if (auto* grid = qobject_cast<QGridLayout*>(box->layout())) {
        grid->setContentsMargins(6, 4, 6, 4);
        grid->setVerticalSpacing(tightVSpacing());
    } else if (auto* vbox = qobject_cast<QVBoxLayout*>(box->layout())) {
        vbox->setContentsMargins(6, 4, 6, 4);
        vbox->setSpacing(vSpacing());
    }
}

/// Keep ordinary tabs; native or Custom QStyle owns their visual chrome.
inline void styleTabWidget(QTabWidget* tabs) {
    if (!tabs) return;
    tabs->setDocumentMode(false);
}

// ---------------------------------------------------------------------------
//  Preview-image helpers
// ---------------------------------------------------------------------------

/// Wraps an ecvClickableImageLabel with a tap-to-preview hint below it.
/// The returned widget owns both the label and the hint.
inline QWidget* wrapPreviewWithHint(QWidget* previewLabel,
                                    QWidget* parent = nullptr) {
    auto* container = new QWidget(parent);
    auto* layout = new QVBoxLayout(container);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(2);
    layout->addWidget(previewLabel, 0, Qt::AlignHCenter);
    auto* hint = new QLabel(QStringLiteral("Tap to preview"));
    hint->setAlignment(Qt::AlignCenter);
    hint->setStyleSheet(
            QStringLiteral("color: palette(mid); font-size: 10px;"));
    layout->addWidget(hint);
    return container;
}

// ---------------------------------------------------------------------------
//  Common action-row builder
// ---------------------------------------------------------------------------

/// Build a standard action row: left side = optional checkboxes / output
/// controls; right side = sample-data button + Run + Cancel (+ optional
/// Close).
/// Returns the layout so callers can insert extra buttons at the end.
inline QHBoxLayout* makeActionRow(QPushButton* runBtn,
                                  QPushButton* cancelBtn,
                                  QWidget* leftWidget = nullptr) {
    auto* row = new QHBoxLayout;
    row->setSpacing(hSpacing());
    if (leftWidget) {
        row->addWidget(leftWidget);
    }
    row->addStretch();
    if (runBtn) row->addWidget(runBtn);
    if (cancelBtn) row->addWidget(cancelBtn);
    return row;
}

// ---------------------------------------------------------------------------
//  Model-combo default selection
// ---------------------------------------------------------------------------

/// Select the row a model combo should show, using the single policy
/// shared by every AICore plugin dialog:
///  1. `keepFilename` when the combo holds it (caller's persisted or
///     refreshed selection — explicit user choices win),
///  2. `defaultIndex` when valid — the index the task's C API catalog
///     declares as its default (e.g. aicore_rmbg_model_default_index(),
///     aicore_yolo_model_default_index(role)); pass -1 when the view has
///     no catalog-declared default,
///  3. the first row whose label carries "(recommended)" — guard for
///     views without a declared default,
///  4. row 0.
/// Returns the selected index (-1 on an empty combo). The caller owns the
/// explicit-choice persistence; to keep a programmatic selection from
/// being recorded as user-driven, block the combo's signals around this
/// call and drive the visibility refresh directly.
inline int selectModelRow(QComboBox* combo,
                          const QString& keepFilename,
                          int defaultIndex) {
    if (!combo || combo->count() == 0) return -1;
    if (!keepFilename.isEmpty()) {
        const int idx = combo->findData(keepFilename);
        if (idx >= 0) {
            combo->setCurrentIndex(idx);
            return idx;
        }
    }
    if (defaultIndex >= 0 && defaultIndex < combo->count()) {
        combo->setCurrentIndex(defaultIndex);
        return defaultIndex;
    }
    for (int i = 0; i < combo->count(); ++i) {
        if (combo->itemText(i).contains(QStringLiteral("(recommended)"))) {
            combo->setCurrentIndex(i);
            return i;
        }
    }
    combo->setCurrentIndex(0);
    return 0;
}

/// Add a catalog row to a precision combo with the compact label a
/// two-column form has room for: the quantization plus the parenthetical
/// notes after it ("Q8_0, recommended" -> "Q8_0 (recommended)"). The full
/// catalog display name, the file size and the optional \p note stay in the
/// item tooltip, so a narrow field column never elides the quantization the
/// user is choosing.
inline void addQuantRow(QComboBox* combo,
                        const QString& displayName,
                        const QString& quantization,
                        qlonglong sizeBytes,
                        const QVariant& data,
                        const QString& note = QString()) {
    QString label = quantization.toUpper();
    const int open = displayName.lastIndexOf(QLatin1Char('('));
    const int close = displayName.lastIndexOf(QLatin1Char(')'));
    if (open >= 0 && close > open) {
        const QString notes = displayName.mid(open + 1, close - open - 1);
        const QStringList parts = notes.split(QLatin1Char(','));
        // parts[0] is the quantization itself; the rest are markers.
        for (int i = 1; i < parts.size(); ++i) {
            label += QStringLiteral(" (") + parts[i].trimmed() +
                     QLatin1Char(')');
        }
    }
    combo->addItem(label, data);
    const QString tip =
            displayName + QStringLiteral(" — ") +
            QString::number(sizeBytes >> 20) + QStringLiteral(" MiB") +
            (note.isEmpty() ? QString() : QStringLiteral("\n") + note);
    combo->setItemData(combo->count() - 1, tip, Qt::ToolTipRole);
}

// ---------------------------------------------------------------------------
//  Runtime parameter row (Device / Threads)
// ---------------------------------------------------------------------------
//
// NOTE: device-combo registry projection helpers (populateDeviceCombo,
// currentDeviceId, restoreDeviceCombo) live in ecvAICoreDeviceUiHelper.h —
// they consume the public aicore/backend_capi.h registry, so they must
// stay out of this Qt-only header (optional consumers such as video_base
// include it without an AICore include path).

/// Create a compact device + threads row used in every AICore dialog.
/// Returns the widget so callers can add spinboxes for other params.
inline QWidget* makeRuntimeRow(QComboBox* deviceCombo,
                               QSpinBox* threadsSpin,
                               QWidget* parent = nullptr) {
    auto* widget = new QWidget(parent);
    auto* layout = new QHBoxLayout(widget);
    layout->setContentsMargins(rowMargins());
    layout->setSpacing(hSpacing());

    layout->addWidget(new QLabel(QWidget::tr("Device:")));
    layout->addWidget(deviceCombo, 1);
    layout->addWidget(new QLabel(QWidget::tr("Threads:")));
    layout->addWidget(threadsSpin);
    layout->addStretch();

    return widget;
}

// ---------------------------------------------------------------------------
//  DB-image toggle / list helpers
// ---------------------------------------------------------------------------

/// Create a collapsible DB-image section with a toggle button and a
/// content area.  Returns the toggle button so callers can connect its
/// signals.
inline QToolButton* makeDbSection(QWidget* dbContentWidget) {
    auto* btn = new QToolButton;
    btn->setArrowType(Qt::RightArrow);
    btn->setCheckable(true);
    btn->setChecked(false);
    btn->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    btn->setText(QWidget::tr("DB Source Images (optional)"));
    btn->setCursor(Qt::PointingHandCursor);
    return btn;
}

inline void connectDbToggle(QToolButton* btn, QWidget* contentWidget) {
    if (!btn || !contentWidget) return;
    QObject::connect(
            btn, &QToolButton::toggled, btn,
            [btn, contentWidget](bool checked) {
                btn->setArrowType(checked ? Qt::DownArrow : Qt::RightArrow);
                contentWidget->setVisible(checked);
            });
}

// ---------------------------------------------------------------------------
//  Progress section
// ---------------------------------------------------------------------------

/// Shared download progress bar + status label (both hidden by default).
inline void setupProgressSection(QVBoxLayout* parent,
                                 QLabel*& downloadLabel,
                                 QProgressBar*& progressBar) {
    if (!parent) return;
    downloadLabel = new QLabel;
    downloadLabel->setWordWrap(true);
    downloadLabel->setVisible(false);
    parent->addWidget(downloadLabel);

    progressBar = new QProgressBar;
    progressBar->setRange(0, 100);
    progressBar->setValue(0);
    progressBar->setTextVisible(true);
    progressBar->setVisible(false);
    parent->addWidget(progressBar);
}

// ---------------------------------------------------------------------------
//  Unified model-download progress (all AICore plugins)
// ---------------------------------------------------------------------------
//
// One renderer for every AICore plugin: the progress bar itself carries the
// real-time byte counter and percentage ("99.3 MB / 1.23 GB (7%)"), so the
// size readout and the bar are never split across separate widgets. The
// optional label names the asset being fetched only.

/// Show the immediate busy state before Content-Length is known.
inline void beginDownloadProgress(QProgressBar* bar,
                                  QLabel* label = nullptr,
                                  const QString& name = QString()) {
    if (label != nullptr) {
        label->setText(name.isEmpty()
                               ? QObject::tr("Downloading ...")
                               : QObject::tr("Downloading %1 ...").arg(name));
        label->setVisible(true);
    }
    if (bar != nullptr) {
        bar->setRange(0, 0);
        bar->setTextVisible(true);
        bar->setFormat(QString());
        bar->setVisible(true);
    }
}

/// Apply a real-time byte counter: the bar shows "received / total (pct%)"
/// in its own text; the label (when supplied with a name) carries the asset
/// name without duplicating the size or percentage.
inline void setDownloadProgress(QProgressBar* bar,
                                QLabel* label,
                                qint64 received,
                                qint64 total,
                                const QString& name = QString()) {
    if (label != nullptr && !name.isEmpty()) {
        label->setText(QObject::tr("Downloading %1").arg(name));
        label->setVisible(true);
    }
    if (bar == nullptr) return;
    bar->setVisible(true);
    bar->setTextVisible(true);
    if (total > 0) {
        bar->setRange(0, 100);
        bar->setValue(static_cast<int>(
                std::min<qint64>(100, received * 100 / total)));
        bar->setFormat(ecvDownloadFormat::formatDownloadProgress(received,
                                                                 total));
    } else {
        bar->setRange(0, 0);
        bar->setFormat(ecvDownloadFormat::formatDownloadProgress(received,
                                                                 total));
    }
}

/// Settle the download bar: 100% on success, 0% on failure or cancel.
inline void finishDownloadProgress(QProgressBar* bar, bool ok) {
    if (bar == nullptr) return;
    bar->setRange(0, 100);
    bar->setValue(ok ? 100 : 0);
    bar->setTextVisible(true);
    bar->setFormat(QStringLiteral("%p%"));
}

}  // namespace ecvAICoreUi
