// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvMultiViewWidget.h"

#include "MainWindow.h"
#include "ecvPythonView.h"
#include "ecvSpreadSheetView.h"

#ifdef USE_VTK_BACKEND
#include <Tools/SelectionTools/cvSelectionData.h>
#include <Tools/SelectionTools/cvSelectionHighlighter.h>
#include <Tools/SelectionTools/cvSelectionToolController.h>
#include <Tools/SelectionTools/cvViewSelectionManager.h>
#include <VTKExtensions/Views/vtkChartView.h>
#include <VTKExtensions/Views/vtkComparativeViewWidget.h>
#include <VTKExtensions/Views/vtkOrthoSliceViewWidget.h>
#include <VTKExtensions/Views/vtkPVLODActor.h>
#include <VTKExtensions/Views/vtkSliceViewWidget.h>
#include <VTKExtensions/Widgets/QVTKWidgetCustom.h>
#include <Visualization/VtkVis.h>
#include <Visualization/vtkGLView.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkDataObject.h>
#include <vtkMapper.h>
#include <vtkProp.h>
#include <vtkPropCollection.h>
#include <vtkRenderer.h>
#include <vtkRendererCollection.h>
#endif

#include <QtCompat.h>
#include <ecvHObject.h>
#include <ecvHObjectCaster.h>
#include <ecvRepresentationManager.h>
#include <ecvViewLayoutProxy.h>
#include <ecvViewManager.h>

#include <QApplication>
#include <QCheckBox>
#include <QEvent>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QLayout>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QRubberBand>
#include <QScrollArea>
#include <QSet>
#include <QSpinBox>
#include <QStyle>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <algorithm>
#include <functional>
#include <vector>

namespace {
constexpr int SPLITTER_GAP = 4;  // ParaView PARAVIEW_DEFAULT_LAYOUT_SPACING

QList<ccHObject*> collectDisplayableEntities() {
    QList<ccHObject*> result;
    QSet<ccHObject*> seen;
    auto* mw = MainWindow::TheInstance();
    if (!mw) return result;
    ccHObject* root = mw->dbRootObject();
    if (!root) return result;

    auto addUnique = [&](ccHObject* obj) {
        if (obj && obj->isEnabled() && !seen.contains(obj)) {
            seen.insert(obj);
            result.append(obj);
        }
    };

    ccHObject::Container clouds;
    root->filterChildren(clouds, true, CV_TYPES::POINT_CLOUD, false);
    for (auto* c : clouds) addUnique(c);

    ccHObject::Container meshes;
    root->filterChildren(meshes, true, CV_TYPES::MESH, false);
    for (auto* m : meshes) addUnique(m);

    ccHObject::Container subMeshes;
    root->filterChildren(subMeshes, true, CV_TYPES::SUB_MESH, false);
    for (auto* sm : subMeshes) addUnique(sm);

    ccHObject::Container facets;
    root->filterChildren(facets, true, CV_TYPES::FACET, false);
    for (auto* f : facets) addUnique(f);

    return result;
}
#ifdef USE_VTK_BACKEND
QList<ccHObject*> collectChartImages() {
    QList<ccHObject*> result;
    auto* mw = MainWindow::TheInstance();
    auto* root = mw ? mw->dbRootObject() : nullptr;
    if (!root) return result;
    ccHObject::Container images;
    root->filterChildren(images, true, CV_TYPES::IMAGE, false);
    for (auto* image : images)
        if (image && image->isEnabled()) result.append(image);
    return result;
}

void publishSourceSelection(ccHObject* entity,
                            const QVector<unsigned>& indices,
                            bool cells) {
    if (!entity) return;
    QVector<qint64> ids;
    ids.reserve(indices.size());
    for (unsigned id : indices) ids.append(id);
    cvSelectionData selection(
            ids, cells ? cvSelectionData::CELLS : cvSelectionData::POINTS);
    cvActorSelectionInfo info;
    info.sourceId = entity->getViewId();
    info.sourceIds = ids;
    selection.addActorInfo(info);
    auto* manager = cvViewSelectionManager::instance();
    manager->setSourceObject(entity);
    manager->setCurrentSelection(selection);
}
#endif
}  // namespace

// ============================================================================
// ParaView pqHierarchicalGridLayout / pqHierarchicalGridWidget
//
// The layout proxy is a binary tree; frames are placed by walking that tree
// and splitting the container rectangle. Frames stay direct children of the
// grid widget and are only positioned and shown/hidden. Nothing here
// reparents a frame: reparenting a QOpenGLWidget (or any of its ancestors)
// destroys and recreates its GL context and framebuffer, which costs 70 ms to
// 1 s per view. This is what keeps a reload cheap; a QSplitter tree cannot do
// it because it owns its children.
// ============================================================================

/// One splitter handle after a layout pass
/// (pqHierarchicalGridWidget::SplitterInfo).
struct GridSplitter {
    Qt::Orientation direction;
    QRect bounds;  ///< rectangle of the split cell
    int location;  ///< layout proxy cell index
    int position;  ///< handle offset inside bounds along the direction
};

class GridLayout : public QLayout {
public:
    struct Item {
        QWidget* frame = nullptr;  ///< leaf: the frame shown in this cell
        Qt::Orientation direction = Qt::Horizontal;  ///< split cell
        double fraction = -1.0;  ///< >= 0 marks a split cell
    };

    explicit GridLayout(QWidget* parent) : QLayout(parent) {
        setContentsMargins(0, 0, 0, 0);
        setSpacing(SPLITTER_GAP);
    }
    ~GridLayout() override {
        while (auto* item = takeAt(0)) delete item;
    }

    /// Rebuild the binary tree from `items` (indexed by proxy location).
    /// Items keep their QWidgetItem across calls; frames that are no longer
    /// referenced are returned so the caller can dispose of them.
    QList<QWidget*> rearrange(const QVector<Item>& items) {
        // widget -> QWidgetItem; set to null once the new tree adopts it.
        QHash<QWidget*, QLayoutItem*> frameItems;
        for (auto* item : m_items) {
            if (auto* w = item->widget()) frameItems.insert(w, item);
        }
        m_tree = std::vector<Node>(items.size());
        for (int i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            if (it.fraction >= 0.0) {
                m_tree[i].split = true;
                m_tree[i].direction = it.direction;
                m_tree[i].fraction = it.fraction;
            } else if (it.frame) {
                if (!frameItems.contains(it.frame)) {
                    addWidget(it.frame);
                    frameItems.insert(it.frame, m_items.last());
                }
                m_tree[i].item = frameItems.value(it.frame);
                frameItems[it.frame] = nullptr;
            }
        }
        QList<QWidget*> removed;
        for (auto it = frameItems.constBegin(); it != frameItems.constEnd();
             ++it) {
            if (auto* stale = it.value()) {
                removed.append(it.key());
                m_items.removeOne(stale);
                delete stale;
            }
        }
        invalidate();
        return removed;
    }

    void setMaximizedCell(int location) { m_maximizedCell = location; }

    void setSplitFraction(int location, double fraction) {
        if (location < 0 || location >= static_cast<int>(m_tree.size()) ||
            !m_tree[location].split) {
            return;
        }
        m_tree[location].fraction = std::clamp(fraction, 0.0, 1.0);
        invalidate();
    }

    const QList<GridSplitter>& splitters() const { return m_splitters; }

    // QLayout interface
    void addItem(QLayoutItem* item) override { m_items.append(item); }
    int count() const override { return m_items.size(); }
    QLayoutItem* itemAt(int index) const override {
        return (index >= 0 && index < m_items.size()) ? m_items.at(index)
                                                      : nullptr;
    }
    QLayoutItem* takeAt(int index) override {
        if (index < 0 || index >= m_items.size()) return nullptr;
        auto* item = m_items.takeAt(index);
        for (auto& node : m_tree) {
            if (node.item == item) node.item = nullptr;
        }
        return item;
    }
    Qt::Orientations expandingDirections() const override {
        return Qt::Horizontal | Qt::Vertical;
    }
    QSize minimumSize() const override { return QSize(200, 200); }
    QSize sizeHint() const override { return QSize(); }
    void setGeometry(const QRect& rect) override {
        QLayout::setGeometry(rect);
        m_splitters.clear();
        if (!m_tree.empty()) arrange(rect, 0);
    }

private:
    struct Node {
        bool split = false;
        Qt::Orientation direction = Qt::Horizontal;
        double fraction = 0.5;
        QLayoutItem* item = nullptr;  ///< leaf only; null once its frame died
    };

    static int firstChild(int location) { return 2 * location + 1; }
    static int secondChild(int location) { return 2 * location + 2; }
    static int parent(int location) {
        return location > 0 ? (location - 1) / 2 : -1;
    }
    static bool containsCell(int root, int cell) {
        for (int c = cell; c >= 0; c = parent(c)) {
            if (c == root) return true;
        }
        return false;
    }

    void hideAll(int location) {
        if (location < 0 || location >= static_cast<int>(m_tree.size())) {
            return;
        }
        const auto& node = m_tree[location];
        if (node.split) {
            hideAll(firstChild(location));
            hideAll(secondChild(location));
        } else if (node.item) {
            if (auto* w = node.item->widget()) w->hide();
        }
    }

    void arrange(const QRect& rect, int location) {
        if (location < 0 || location >= static_cast<int>(m_tree.size())) {
            return;
        }
        auto& node = m_tree[location];
        if (m_maximizedCell >= 0 && !containsCell(location, m_maximizedCell)) {
            hideAll(location);
            return;
        }
        const int gap = spacing();
        if (node.split) {
            GridSplitter s{node.direction, rect, location, 0};
            if (node.direction == Qt::Horizontal) {
                const int w0 = static_cast<int>(
                        std::ceil((rect.width() - gap) * node.fraction));
                arrange(QRect(rect.x(), rect.y(), w0, rect.height()),
                        firstChild(location));
                arrange(QRect(rect.x() + w0 + gap, rect.y(),
                              rect.width() - w0 - gap, rect.height()),
                        secondChild(location));
                s.position = w0 + gap / 2;
            } else {
                const int h0 = static_cast<int>(
                        std::ceil((rect.height() - gap) * node.fraction));
                arrange(QRect(rect.x(), rect.y(), rect.width(), h0),
                        firstChild(location));
                arrange(QRect(rect.x(), rect.y() + h0 + gap, rect.width(),
                              rect.height() - h0 - gap),
                        secondChild(location));
                s.position = h0 + gap / 2;
            }
            m_splitters.append(s);
        } else if (node.item) {
            if (auto* w = node.item->widget()) w->show();
            node.item->setGeometry(rect);
        }
    }

    QList<QLayoutItem*> m_items;
    std::vector<Node> m_tree;
    QList<GridSplitter> m_splitters;
    int m_maximizedCell = -1;
};

/// Container laid out by GridLayout: paints the splitter handles and turns a
/// handle drag into a split-fraction change on release (rubber band while
/// dragging), like pqHierarchicalGridWidget.
class ecvHierarchicalGridWidget : public QWidget {
public:
    explicit ecvHierarchicalGridWidget(QWidget* parent) : QWidget(parent) {
        setMouseTracking(true);
        m_layout = new GridLayout(this);
        m_rubberBand = new QRubberBand(QRubberBand::Line, this);
    }

    GridLayout* gridLayout() const { return m_layout; }

    /// Invoked when a handle drag ends.
    std::function<void(int location, double fraction)> onSplitterMoved;

    /// Drop the resize cursor once the pointer left the handles (mouse move
    /// events over a child widget never reach mouseMoveEvent).
    void restoreCursor() {
        if (m_cursorOverridden) {
            m_cursorOverridden = false;
            unsetCursor();
        }
    }

protected:
    void paintEvent(QPaintEvent*) override {
        const QColor handle = palette().color(QPalette::Mid);
        QPainter p(this);
        for (const auto& s : m_layout->splitters()) {
            p.fillRect(handleRect(s), handle);
        }
    }

    void mousePressEvent(QMouseEvent* evt) override {
        if (evt->button() == Qt::LeftButton) {
            const auto& splitters = m_layout->splitters();
            m_dragIndex = -1;
            for (int i = 0; i < splitters.size(); ++i) {
                if (handleRect(splitters.at(i)).contains(evt->pos())) {
                    m_dragIndex = i;
                    return;
                }
            }
        }
        QWidget::mousePressEvent(evt);
    }

    void mouseMoveEvent(QMouseEvent* evt) override {
        const auto& splitters = m_layout->splitters();
        if (m_dragIndex >= 0 && m_dragIndex < splitters.size()) {
            const auto& s = splitters.at(m_dragIndex);
            const int pos =
                    (s.direction == Qt::Horizontal)
                            ? std::clamp(evt->pos().x(), s.bounds.left(),
                                         s.bounds.right())
                            : std::clamp(evt->pos().y(), s.bounds.top(),
                                         s.bounds.bottom());
            m_rubberBand->setGeometry(draggedRect(s, pos));
            m_rubberBand->raise();
            m_rubberBand->show();
            return;
        }
        bool overHandle = false;
        for (const auto& s : splitters) {
            if (handleRect(s).contains(evt->pos())) {
                overHandle = true;
                m_cursorOverridden = true;
                setCursor(s.direction == Qt::Horizontal ? Qt::SplitHCursor
                                                        : Qt::SplitVCursor);
                break;
            }
        }
        if (!overHandle) restoreCursor();
    }

    void mouseReleaseEvent(QMouseEvent* evt) override {
        const auto& splitters = m_layout->splitters();
        if (evt->button() == Qt::LeftButton && m_dragIndex >= 0 &&
            m_dragIndex < splitters.size()) {
            const int index = m_dragIndex;
            m_dragIndex = -1;
            if (m_rubberBand->isVisible()) {
                // A click without movement changes nothing.
                const auto& s = splitters.at(index);
                const QPoint center = m_rubberBand->geometry().center();
                m_rubberBand->hide();
                double fraction =
                        (s.direction == Qt::Horizontal)
                                ? static_cast<double>(center.x() -
                                                      s.bounds.left()) /
                                          s.bounds.width()
                                : static_cast<double>(center.y() -
                                                      s.bounds.top()) /
                                          s.bounds.height();
                m_layout->setSplitFraction(s.location, fraction);
                if (onSplitterMoved) {
                    onSplitterMoved(s.location, fraction);
                }
            }
            return;
        }
        QWidget::mouseReleaseEvent(evt);
    }

private:
    static QRect handleRect(const GridSplitter& s) {
        const int gap = SPLITTER_GAP;
        return (s.direction == Qt::Horizontal)
                       ? QRect(s.bounds.x() + s.position - gap / 2,
                               s.bounds.y(), gap, s.bounds.height())
                       : QRect(s.bounds.x(),
                               s.bounds.y() + s.position - gap / 2,
                               s.bounds.width(), gap);
    }

    /// Handle rect moved so that it sits at `pos` along the split direction.
    static QRect draggedRect(const GridSplitter& s, int pos) {
        QRect r = handleRect(s);
        const int gap = SPLITTER_GAP;
        if (s.direction == Qt::Horizontal) {
            r.moveLeft(std::clamp(pos - gap / 2, s.bounds.left(),
                                  s.bounds.right() - gap + 1));
        } else {
            r.moveTop(std::clamp(pos - gap / 2, s.bounds.top(),
                                 s.bounds.bottom() - gap + 1));
        }
        return r;
    }

    GridLayout* m_layout = nullptr;
    QRubberBand* m_rubberBand = nullptr;
    int m_dragIndex = -1;
    bool m_cursorOverridden = false;
};

ecvMultiViewWidget::ecvMultiViewWidget(QWidget* parent) : QWidget(parent) {
    auto* rootLayout = new QVBoxLayout(this);
    rootLayout->setContentsMargins(0, 0, 0, 0);
    rootLayout->setSpacing(0);

    m_contentContainer = new ecvHierarchicalGridWidget(this);
    m_contentContainer->setObjectName("MVWContentContainer");
    m_splitUndoTimer.setSingleShot(true);
    m_contentContainer->onSplitterMoved = [this](int location,
                                                 double fraction) {
        if (!m_layout) return;
        // Group consecutive drags into one undo set, closed 500 ms after the
        // last one. The proxy change is blocked so no reload is triggered: the
        // grid already moved the handle.
        if (!m_splitUndoActive) {
            m_layout->beginUndoSet(QStringLiteral("Resize Split"));
            m_splitUndoActive = true;
        }
        m_splitUndoTimer.start(500);
        QSignalBlocker blocker(m_layout);
        m_layout->setSplitFraction(location, fraction);
    };
    connect(&m_splitUndoTimer, &QTimer::timeout, this, [this]() {
        if (m_layout && m_splitUndoActive) {
            m_layout->endUndoSet();
            m_splitUndoActive = false;
        }
    });
    rootLayout->addWidget(m_contentContainer);

    auto* placeholderWidget = new QWidget();
    auto* phLayout = new QVBoxLayout(placeholderWidget);
    phLayout->setContentsMargins(20, 20, 20, 20);
    auto* phLabel = new QLabel(tr("Layout shown in separate window"));
    phLabel->setAlignment(Qt::AlignCenter);
    phLayout->addStretch(1);
    phLayout->addWidget(phLabel);
    auto* restoreBtn = new QPushButton(tr("Click to restore"));
    restoreBtn->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    auto* btnLayout = new QHBoxLayout();
    btnLayout->addStretch(1);
    btnLayout->addWidget(restoreBtn);
    btnLayout->addStretch(1);
    phLayout->addWidget(restoreBtn, 0, Qt::AlignCenter);
    phLayout->addStretch(1);
    connect(restoreBtn, &QPushButton::clicked, this,
            [this]() { togglePopout(); });
    m_popoutPlaceholder.reset(placeholderWidget);

    qApp->installEventFilter(this);

    connect(&ecvViewManager::instance(), &ecvViewManager::activeViewChanged,
            this, [this](ecvGenericGLDisplay* newActive, ecvGenericGLDisplay*) {
                markActive(newActive);
            });
}

ecvMultiViewWidget::~ecvMultiViewWidget() { qApp->removeEventFilter(this); }

void ecvMultiViewWidget::setLayoutManager(ecvViewLayoutProxy* layout) {
    if (m_layout == layout) return;

    if (m_layout) {
        disconnect(m_layout, nullptr, this, nullptr);
    }

    m_layout = layout;

    if (m_layout) {
        connect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
                &ecvMultiViewWidget::reload);
    }

    reload();
}

QList<ecvGenericGLDisplay*> ecvMultiViewWidget::viewProxies() const {
    QList<ecvGenericGLDisplay*> result;
    if (!m_layout) return result;
    auto views = m_layout->getViews();
    for (auto* v : views) result.append(v);
    return result;
}

bool ecvMultiViewWidget::isViewAssigned(ecvGenericGLDisplay* view) const {
    return m_layout && m_layout->containsView(view);
}

int ecvMultiViewWidget::activeFrameLocation() const {
    if (!m_activeFrame) return -1;
    return findLocationForFrame(m_activeFrame);
}

// ============================================================================
// Reload — re-lay the frames out along the layout proxy tree
// ============================================================================

void ecvMultiViewWidget::reload() {
    // Suppress painting while frames are re-positioned. ParaView rearranges
    // in place; setUpdatesEnabled gives the same visual atomicity here.
    m_contentContainer->setUpdatesEnabled(false);

    // Frames are owned by what they show, not by their cell index, and survive
    // reloads the way ParaView's pqMultiViewWidget keeps its ViewFrames: a GL
    // frame stays bound to its view (m_viewFrames), a non-GL frame keeps the
    // location its caller mapped it to (split/collapse remap m_cellFrames
    // before reloading), and empty-cell frames are pooled: a split moves the
    // old leaf from K to 2K+1, so a frame cached under K would never be found
    // again and every split would rebuild the whole "Create View" widget.
    m_nonGLFrames.clear();
    m_emptyCellFrames.clear();
    for (auto it = m_cellFrames.constBegin(); it != m_cellFrames.constEnd();
         ++it) {
        QWidget* frame = it.value();
        if (!frame || m_viewFrames.key(frame, nullptr)) continue;
        if (frame->property("IS_EMPTY_CELL").toBool()) {
            m_emptyCellFrames.append(frame);
        } else {
            m_nonGLFrames.insert(it.key(), frame);
        }
    }
    QWidget* prevActive = m_activeFrame;
    m_cellFrames.clear();
    m_activeFrame = nullptr;

    if (!m_layout) {
        m_contentContainer->setUpdatesEnabled(true);
        return;
    }

    // Mirror the proxy tree: split cells carry direction + fraction, leaves
    // carry the frame shown in that cell.
    QVector<GridLayout::Item> items;
    std::function<void(int)> collect = [&](int location) {
        if (items.size() <= location) items.resize(location + 1);
        if (m_layout->isSplitCell(location)) {
            items[location].fraction = m_layout->splitFraction(location);
            items[location].direction =
                    m_layout->splitDirection(location) ==
                                    ecvViewLayoutProxy::HORIZONTAL
                            ? Qt::Horizontal
                            : Qt::Vertical;
            collect(ecvViewLayoutProxy::firstChild(location));
            collect(ecvViewLayoutProxy::secondChild(location));
            return;
        }
        items[location].frame = frameForCell(location);
    };
    collect(0);

    auto* grid = m_contentContainer->gridLayout();
    grid->setMaximizedCell(m_layout->maximizedCell());
    const QList<QWidget*> stale = grid->rearrange(items);

    // Frames of views that left the layout are among the stale ones; only the
    // frame binding goes here, see below.
    QSet<QWidget*> placed;
    for (auto it = m_cellFrames.constBegin(); it != m_cellFrames.constEnd();
         ++it) {
        placed.insert(it.value());
    }
    for (auto it = m_viewFrames.begin(); it != m_viewFrames.end();) {
        QWidget* frame = it.value();
        if (frame && placed.contains(frame)) {
            ++it;
            continue;
        }
        // A view that left the layout is being closed: its stale frame below
        // deletes the view widget (the destroyed() hook unregisters it) and
        // the view's own destructor follows. Pulling the QOpenGLWidget out
        // first would only recreate its GL context.
        it = m_viewFrames.erase(it);
    }
    // Unplaced non-GL / empty-cell frames are discarded (their cell got a view
    // or a new location); they are cheap plain widgets. Hidden right away so a
    // frame awaiting deleteLater never flashes over its successor.
    for (auto* frame : stale) {
        frame->hide();
        frame->deleteLater();
    }
    m_emptyCellFrames.clear();
    m_nonGLFrames.clear();

    // Keep the frame the user had active while it is still in the layout;
    // otherwise fall back to the active view's frame.
    if (prevActive && placed.contains(prevActive)) {
        m_activeFrame = prevActive;
        updateFrameHighlighting();
    } else {
        auto* activeView = ecvViewManager::instance().getActiveView();
        if (activeView && m_layout->containsView(activeView)) {
            markActive(activeView);
        } else if (isVisible()) {
            makeFrameActive();
        }
    }

    // Re-enable painting now that every frame has its place. No forced VTK
    // redraw is needed: no frame was reparented, so every GL framebuffer is
    // still valid and Qt composites the resized widgets itself.
    m_contentContainer->setUpdatesEnabled(true);
}

QWidget* ecvMultiViewWidget::frameForCell(int location) {
    ecvGenericGLDisplay* view = m_layout->getView(location);
    QWidget* frame = nullptr;

    if (view) {
        // A view keeps its frame across reloads (m_viewFrames); only a view
        // new to this widget gets a frame from the factory and is wired.
        frame = m_viewFrames.value(view, nullptr);
        QWidget* viewWidget = view->asWidget();
        if (!frame) {
            if (viewWidget && m_frameFactory) {
                frame = m_frameFactory(viewWidget, view->getTitle());
            } else if (viewWidget) {
                frame = viewWidget;
            }
            // QVTKWidgetCustom hides itself in its constructor and a layout
            // never shows an explicitly hidden child: undo it here, once
            // per frame, like the splitter path did on every reload.
            if (viewWidget && !viewWidget->isVisible()) viewWidget->show();
        }
    } else if (m_nonGLFrames.contains(location)) {
        frame = m_nonGLFrames.take(location);
    } else if (!m_emptyCellFrames.isEmpty()) {
        frame = m_emptyCellFrames.takeLast();
    } else {
        frame = createEmptyCellWidget();
    }

    if (frame) {
        frame->setProperty("CELL_INDEX", location);
        // The root cell cannot be closed; a pooled frame may land anywhere.
        if (frame->property("IS_EMPTY_CELL").toBool()) {
            if (auto* closeBtn = frame->findChild<QToolButton*>(
                        QStringLiteral("closeViewBtn"))) {
                closeBtn->setEnabled(location != 0);
            }
        }
        m_cellFrames[location] = frame;
        if (view) {
            const bool isNewFrame = !m_viewFrames.contains(view);
            m_viewFrames[view] = frame;
            if (isNewFrame && m_frameWiredCallback) {
                m_frameWiredCallback(frame, view);
            }
        }
    }

    return frame;
}

// P6: Copy all per-view representations from sourceView to destView so the
// newly split pane starts with the same visual state as the original.
// Exception: LABEL_2D entities are skipped because labels belong to their
// original view — cc2DLabel::drawMeOnly() uses getDisplay() binding.
// Cloning label reps would cause cross-window pollution.
static void copyRepresentationsOnSplit(ecvGenericGLDisplay* sourceView,
                                       ecvGenericGLDisplay* destView) {
    if (!sourceView || !destView) return;
    auto& repMgr = ecvRepresentationManager::instance();
    auto reps = repMgr.getRepresentationsForView(sourceView);
    for (auto* srcRep : reps) {
        if (!srcRep || !srcRep->getEntity()) continue;
        if (srcRep->getEntity()->isKindOf(CV_TYPES::LABEL_2D)) continue;
        auto* dst = repMgr.ensureRepresentation(srcRep->getEntity(), destView);
        if (dst) {
            dst->setProperties(srcRep->properties());
            if (srcRep->hasVisibilityOverride()) {
                dst->setVisible(srcRep->isVisible());
            }
        }
    }
}

// ============================================================================
// Empty cell placeholder (ParaView pqEmptyView / "Create View" pattern)
// ============================================================================

QWidget* ecvMultiViewWidget::createEmptyCellWidget() {
    auto* frame = new QFrame(this);
    frame->setFrameStyle(QFrame::NoFrame);
    frame->setMinimumSize(50, 50);
    frame->setProperty("IS_EMPTY_CELL", true);

    auto* outerLayout = new QVBoxLayout(frame);
    outerLayout->setContentsMargins(0, 0, 0, 0);
    outerLayout->setSpacing(0);

    // ParaView pqViewFrame-style header for empty cells: split H/V, maximize,
    // close
    auto* headerBar = new QWidget(frame);
    headerBar->setObjectName("ViewTitleBar");
    auto* headerLayout = new QHBoxLayout(headerBar);
    headerLayout->setContentsMargins(0, 0, 0, 0);
    headerLayout->setSpacing(1);
    headerLayout->addStretch(1);

    static constexpr int kBtnSize = 20;
    auto makeBtn = [headerBar](const QIcon& icon, const QString& tip) {
        auto* btn = new QToolButton(headerBar);
        btn->setIcon(icon);
        btn->setToolTip(tip);
        btn->setAutoRaise(true);
        btn->setIconSize(QSize(kBtnSize - 4, kBtnSize - 4));
        btn->setFixedSize(kBtnSize, kBtnSize);
        return btn;
    };

    auto* splitHBtn =
            makeBtn(QIcon(":/Resources/images/svg/pq/pqSplitHorizontal.svg"),
                    tr("Split Left|Right"));
    connect(splitHBtn, &QToolButton::clicked, this,
            [this, frame]() { onSplitHorizontal(frame); });
    headerLayout->addWidget(splitHBtn);

    auto* splitVBtn =
            makeBtn(QIcon(":/Resources/images/svg/pq/pqSplitVertical.svg"),
                    tr("Split Top|Bottom"));
    connect(splitVBtn, &QToolButton::clicked, this,
            [this, frame]() { onSplitVertical(frame); });
    headerLayout->addWidget(splitVBtn);

    auto* maxBtn = makeBtn(
            headerBar->style()->standardIcon(QStyle::SP_TitleBarMaxButton),
            tr("Maximize"));
    connect(maxBtn, &QToolButton::clicked, this,
            [this, frame]() { onMaximize(frame); });
    headerLayout->addWidget(maxBtn);

    auto* closeBtn = makeBtn(QIcon(":/Resources/images/svg/pq/pqCloseView.svg"),
                             tr("Close View"));
    closeBtn->setObjectName(QStringLiteral("closeViewBtn"));
    connect(closeBtn, &QToolButton::clicked, this,
            [this, frame]() { onCloseView(frame); });
    headerLayout->addWidget(closeBtn);

    outerLayout->addWidget(headerBar);

    auto* scrollArea = new QScrollArea(frame);
    scrollArea->setWidgetResizable(true);
    scrollArea->setFrameShape(QFrame::NoFrame);

    auto* scrollContent = new QWidget(scrollArea);
    auto* gridLayout = new QGridLayout(scrollContent);

    // Centered content with spacers (ParaView pqEmptyView.ui pattern)
    gridLayout->addItem(new QSpacerItem(20, 40, QSizePolicy::Minimum,
                                        QSizePolicy::Expanding),
                        0, 1);
    gridLayout->addItem(new QSpacerItem(40, 20, QSizePolicy::Expanding,
                                        QSizePolicy::Minimum),
                        1, 0);
    gridLayout->addItem(new QSpacerItem(40, 20, QSizePolicy::Expanding,
                                        QSizePolicy::Minimum),
                        1, 2);
    gridLayout->addItem(new QSpacerItem(20, 40, QSizePolicy::Minimum,
                                        QSizePolicy::Expanding),
                        2, 1);

    auto* actionsFrame = new QFrame(scrollContent);
    actionsFrame->setFrameShape(QFrame::NoFrame);
    auto* btnLayout = new QVBoxLayout(actionsFrame);
    btnLayout->setSpacing(2);

    auto* title =
            new QLabel(QStringLiteral("<b>Create View</b>"), actionsFrame);
    title->setAlignment(Qt::AlignCenter);
    btnLayout->addWidget(title);

    // ParaView-style view type list (sorted alphabetically, Render View first)
    struct ViewType {
        QString canonicalName;
        QString label;
        bool available;
    };
#ifdef USE_VTK_BACKEND
    constexpr bool vtkAvail = true;
#else
    constexpr bool vtkAvail = false;
#endif
    QList<ViewType> viewTypes = {
            {QStringLiteral("Render View"), tr("Render View"), true},
            {QStringLiteral("Render View (Comparative)"),
             tr("Render View (Comparative)"), vtkAvail},
            {QStringLiteral("Bar Chart View"), tr("Bar Chart View"), vtkAvail},
            {QStringLiteral("Bar Chart View (Comparative)"),
             tr("Bar Chart View (Comparative)"), vtkAvail},
            {QStringLiteral("Box Chart View"), tr("Box Chart View"), vtkAvail},
            {QStringLiteral("Eye Dome Lighting"), tr("Eye Dome Lighting"),
             vtkAvail},
            {QStringLiteral("Histogram View"), tr("Histogram View"), vtkAvail},
            {QStringLiteral("Image Chart View"), tr("Image Chart View"),
             vtkAvail},
            {QStringLiteral("Line Chart View"), tr("Line Chart View"),
             vtkAvail},
            {QStringLiteral("Line Chart View (Comparative)"),
             tr("Line Chart View (Comparative)"), vtkAvail},
            {QStringLiteral("Orthographic Slice View"),
             tr("Orthographic Slice View"), vtkAvail},
            {QStringLiteral("Parallel Coordinates View"),
             tr("Parallel Coordinates View"), vtkAvail},
            {QStringLiteral("Plot Matrix View"), tr("Plot Matrix View"),
             vtkAvail},
            {QStringLiteral("Point Chart View"), tr("Point Chart View"),
             vtkAvail},
            {QStringLiteral("Python View"), tr("Python View"), true},
            {QStringLiteral("Quartile Chart View"), tr("Quartile Chart View"),
             vtkAvail},
            {QStringLiteral("Slice View"), tr("Slice View"), vtkAvail},
            {QStringLiteral("SpreadSheet View"), tr("SpreadSheet View"), true},
    };

    // The frame is pooled and may be placed on any empty leaf: read the cell
    // at click time rather than capturing the cell it was built for.
    auto cellOf = [frame]() { return frame->property("CELL_INDEX").toInt(); };

    auto createRenderViewForCell = [this, cellOf]() {
        if (!m_viewFactory || !m_layout) return;
        const int location = cellOf();

        ecvGenericGLDisplay* siblingView = nullptr;
        int parentIdx = ecvViewLayoutProxy::parent(location);
        if (parentIdx >= 0) {
            int sibling =
                    (location == ecvViewLayoutProxy::firstChild(parentIdx))
                            ? ecvViewLayoutProxy::secondChild(parentIdx)
                            : ecvViewLayoutProxy::firstChild(parentIdx);
            siblingView = m_layout->getView(sibling);
        }
        if (!siblingView) {
            auto views = m_layout->getViews();
            for (auto* v : views) {
                if (v) {
                    siblingView = v;
                    break;
                }
            }
        }

        auto* newView = m_viewFactory();
        if (!newView) return;

        if (auto* glNew = dynamic_cast<vtkGLView*>(newView)) {
            if (auto* glSibling = dynamic_cast<vtkGLView*>(siblingView)) {
                MainWindow::TheInstance()->copyPrimaryViewConfig(glNew,
                                                                 glSibling);
            } else {
                MainWindow::TheInstance()->copyPrimaryViewConfig(glNew);
            }
        }

        m_layout->assignView(location, newView);
        if (siblingView) {
            copyRepresentationsOnSplit(siblingView, newView);
        }
        ecvViewManager::instance().setActiveView(newView);
    };

    auto createSpreadSheetForCell = [this, cellOf, frame]() {
        const int location = cellOf();
        auto* spreadSheet = new ecvSpreadSheetView(this);
        spreadSheet->setEntityListProvider(collectDisplayableEntities);
        auto& sel = MainWindow::TheInstance()->getSelectedEntities();
        if (!sel.empty()) {
            spreadSheet->setEntity(sel.front());
        }

        connect(spreadSheet, &ecvSpreadSheetView::tableSelectionChanged, this,
                [spreadSheet](ccHObject* entity,
                              const QVector<unsigned>& indices) {
#ifdef USE_VTK_BACKEND
                    publishSourceSelection(
                            entity, indices,
                            spreadSheet->getModel()->attributeType() ==
                                    ecvSpreadSheetModel::CELL_DATA);
#else
                    if (entity) emit ecvViewManager::instance().pointIndicesSelected(
                        entity, qtCompatQSetFromVector(indices));
#endif
                });

        QWidget* wrapped = spreadSheet;
        if (m_frameFactory) {
            wrapped = m_frameFactory(spreadSheet, spreadSheet->title());
        }
        if (!wrapped) return;

        wrapped->setProperty("CELL_INDEX", location);
        m_cellFrames[location] = wrapped;
        makeActive(wrapped);
        reload();
    };

    auto createPythonViewForCell = [this, cellOf]() {
        const int location = cellOf();
        auto* pyView = new ecvPythonView(this);
#ifdef USE_VTK_BACKEND
        const QPointer<vtkGLView> sourceView = dynamic_cast<vtkGLView*>(
                ecvViewManager::instance().getActiveView());
        pyView->setDataObjectProvider([sourceView](ccHObject* entity) {
            QList<vtkSmartPointer<vtkDataObject>> result;
            auto* vis = sourceView ? dynamic_cast<Visualization::VtkVis*>(
                                             sourceView->getVisualizer3D())
                                   : nullptr;
            if (!vis) return result;
            const auto sources =
                    entity ? vis->representationActors(
                                     entity->getViewId().toStdString())
                           : vis->sourceRepresentationActors();
            QSet<vtkDataObject*> seen;
            for (const auto& source : sources) {
                if (!source.actor || !source.actor->GetVisibility()) continue;
                // A native aggregate and its registered leaves are one input,
                // not duplicate visible data objects. Explicit leaf scopes keep
                // their original data object rather than widening to the group.
                if (source.block &&
                    std::any_of(sources.begin(), sources.end(),
                                [&](const auto& candidate) {
                                    return candidate.actor == source.actor &&
                                           !candidate.block;
                                }))
                    continue;
                auto* mapper = source.actor->GetMapper();
                if (auto* lod = vtkPVLODActor::SafeDownCast(source.actor))
                    if (lod->GetFullResolutionMapper())
                        mapper = lod->GetFullResolutionMapper();
                if (!mapper) continue;
                mapper->Update();
                auto* data = source.block ? source.block
                                          : mapper->GetInputDataObject(0, 0);
                if (data && !seen.contains(data)) {
                    seen.insert(data);
                    result.append(data);
                }
            }
            return result;
        });
#endif
        pyView->setEntityListProvider([]() -> QList<ccHObject*> {
            QList<ccHObject*> result;
            auto* mw = MainWindow::TheInstance();
            if (!mw) return result;
            ccHObject* dbRoot = mw->dbRootObject();
            if (!dbRoot) return result;
            ccHObject::Container clouds;
            dbRoot->filterChildren(clouds, true, CV_TYPES::POINT_CLOUD, true);
            for (auto* c : clouds) result.append(c);
            ccHObject::Container meshes;
            dbRoot->filterChildren(meshes, true, CV_TYPES::MESH, true);
            for (auto* m : meshes) result.append(m);
            return result;
        });
        auto& sel = MainWindow::TheInstance()->getSelectedEntities();
        if (!sel.empty()) {
            pyView->setEntity(sel.front());
        }

        QWidget* wrapped = pyView;
        if (m_frameFactory) {
            wrapped = m_frameFactory(pyView, pyView->title());
        }
        if (!wrapped) return;

        wrapped->setProperty("CELL_INDEX", location);
        m_cellFrames[location] = wrapped;
        makeActive(wrapped);
        reload();
    };

#ifdef USE_VTK_BACKEND
    auto createChartForCell = [this, cellOf](vtkChartView::ChartType type) {
        const int location = cellOf();
        auto* chartView = new vtkChartView(type, this);
        auto provider = type == vtkChartView::IMAGE_CHART
                                ? collectChartImages
                                : collectDisplayableEntities;
        chartView->setEntityListProvider(provider);

        ccHObject* initEntity = nullptr;
        const auto eligible = provider();
        for (auto* selected :
             MainWindow::TheInstance()->getSelectedEntities()) {
            if (eligible.contains(selected)) {
                initEntity = selected;
                break;
            }
        }
        if (!initEntity && !eligible.isEmpty()) initEntity = eligible.front();
        if (initEntity) {
            QTimer::singleShot(0, chartView, [chartView, initEntity]() {
                chartView->setEntity(initEntity);
            });
        }

        QWidget* wrapped = chartView;
        if (m_frameFactory) {
            wrapped = m_frameFactory(chartView, chartView->title());
        }
        if (!wrapped) return;

        wrapped->setProperty("CELL_INDEX", location);
        m_cellFrames[location] = wrapped;
        makeActive(wrapped);
        reload();
    };

    auto createEDLViewForCell = [this, cellOf]() {
        if (!m_viewFactory || !m_layout) return;
        const int location = cellOf();

        ecvGenericGLDisplay* siblingView = nullptr;
        int parentIdx = ecvViewLayoutProxy::parent(location);
        if (parentIdx >= 0) {
            int sibling =
                    (location == ecvViewLayoutProxy::firstChild(parentIdx))
                            ? ecvViewLayoutProxy::secondChild(parentIdx)
                            : ecvViewLayoutProxy::firstChild(parentIdx);
            siblingView = m_layout->getView(sibling);
        }
        if (!siblingView) {
            auto views = m_layout->getViews();
            for (auto* v : views) {
                if (v) {
                    siblingView = v;
                    break;
                }
            }
        }

        auto* view = m_viewFactory();
        if (!view) return;

        if (auto* glNew = dynamic_cast<vtkGLView*>(view)) {
            if (auto* glSibling = dynamic_cast<vtkGLView*>(siblingView)) {
                MainWindow::TheInstance()->copyPrimaryViewConfig(glNew,
                                                                 glSibling);
            } else {
                MainWindow::TheInstance()->copyPrimaryViewConfig(glNew);
            }
        }

        view->setViewXmlLabel(QStringLiteral("Eye Dome Lighting"));

        m_layout->assignView(location, view);
        if (siblingView) {
            copyRepresentationsOnSplit(siblingView, view);
        }
        ecvViewManager::instance().setActiveView(view);
        view->enableEDL(true);

        {
            auto* wrapped = m_cellFrames.value(location);
            if (wrapped) {
                auto* edlBar = new QWidget(wrapped);
                edlBar->setObjectName("EDLPropsBar");
                auto* edlLayout = new QHBoxLayout(edlBar);
                edlLayout->setContentsMargins(4, 2, 4, 2);
                edlLayout->setSpacing(6);

                edlLayout->addWidget(
                        new QLabel(QStringLiteral("<b>EDL</b>"), edlBar));

                auto* radiusLabel = new QLabel(tr("Low-res factor:"), edlBar);
                edlLayout->addWidget(radiusLabel);
                auto* radiusSpin = new QSpinBox(edlBar);
                radiusSpin->setRange(1, 16);
                radiusSpin->setValue(view->edlLowResFactor());
                radiusSpin->setToolTip(
                        tr("EDL low-resolution sampling factor (higher = wider "
                           "radius)"));
                radiusSpin->setFixedWidth(50);
                edlLayout->addWidget(radiusSpin);
                connect(radiusSpin, QOverload<int>::of(&QSpinBox::valueChanged),
                        view, &vtkGLView::setEDLLowResFactor);

                auto* fxaaCheck = new QCheckBox(tr("FXAA"), edlBar);
                fxaaCheck->setChecked(view->isEDLFXAAEnabled());
                fxaaCheck->setToolTip(
                        tr("Enable FXAA anti-aliasing on top of EDL"));
                edlLayout->addWidget(fxaaCheck);
                connect(fxaaCheck, &QCheckBox::toggled, view,
                        &vtkGLView::setEDLFXAAEnabled);

                edlLayout->addStretch(1);

                auto* frameLayout =
                        qobject_cast<QVBoxLayout*>(wrapped->layout());
                if (frameLayout) {
                    int insertIdx = 1;
                    for (int i = 0; i < frameLayout->count(); ++i) {
                        auto* item = frameLayout->itemAt(i);
                        if (item && item->widget() &&
                            item->widget()->objectName() ==
                                    QLatin1String("ViewTitleBar")) {
                            insertIdx = i + 1;
                            break;
                        }
                    }
                    frameLayout->insertWidget(insertIdx, edlBar);
                } else {
                    edlBar->raise();
                    edlBar->move(4, 26);
                    edlBar->adjustSize();
                    edlBar->show();
                }
            }
            auto* titleLabel = wrapped->findChild<QLabel*>("ViewTitleLabel");
            if (titleLabel) {
                const QString t = view->getTitle();
                titleLabel->setProperty("plainTitle", t);
                titleLabel->setText(t);
            }
        }
    };

    auto createSliceViewForCell = [this, cellOf]() {
        if (!m_viewFactory || !m_layout) return;
        const int location = cellOf();
        auto* view = m_viewFactory();
        if (!view) return;

        view->setViewXmlLabel(QStringLiteral("Slice View"));

        ecvGenericGLDisplay* siblingView =
                ecvViewManager::instance().getActiveView();
        if (!siblingView) {
            auto views = m_layout->getViews();
            for (auto* v : views) {
                if (v) {
                    siblingView = v;
                    break;
                }
            }
        }

        m_layout->assignView(location, view);

        if (siblingView && siblingView != view) {
            copyRepresentationsOnSplit(siblingView, view);
        }
        view->enableSliceMode(true);

        auto* sliceWrapper = new vtkSliceViewWidget(view, nullptr);

        if (view->getVisualizer3D()) {
            auto rens = view->getVisualizer3D()->getRendererCollection();
            if (rens) {
                rens->InitTraversal();
                auto* ren = rens->GetNextItem();
                if (ren) {
                    double bounds[6];
                    ren->ComputeVisiblePropBounds(bounds);
                    if (bounds[0] <= bounds[1]) {
                        sliceWrapper->setDataBounds(bounds);
                    }
                }
            }
        }

        QWidget* wrapped = sliceWrapper;
        if (m_frameFactory) {
            wrapped = m_frameFactory(sliceWrapper, view->getTitle());
        }
        if (!wrapped) return;

        wrapped->setProperty("CELL_INDEX", location);
        m_cellFrames[location] = wrapped;
        makeActive(wrapped);
        m_viewFrames[view] = wrapped;
        if (m_frameWiredCallback) {
            m_frameWiredCallback(wrapped, view);
        }
        reload();

        ecvViewManager::instance().setActiveView(view);
    };

    auto createComparativeForCell =
            [this, cellOf](vtkComparativeViewWidget::ComparativeType type) {
                const int location = cellOf();
                auto* sourceViewGL = dynamic_cast<vtkGLView*>(
                        ecvViewManager::instance().getActiveView());

                auto* compView = new vtkComparativeViewWidget(type, this);
                if (sourceViewGL) compView->setSourceView(sourceViewGL);

                auto* selCtrl2 = cvSelectionToolController::instance();
                if (selCtrl2 && selCtrl2->highlighter()) {
                    compView->connectExternalHighlighter(
                            selCtrl2->highlighter());
                }
                if (type == vtkComparativeViewWidget::RENDER && m_viewFactory) {
                    compView->setSubViewShutdownHook([](vtkGLView* subView) {
                        if (!subView) return;
                        QWidget* w = subView->asWidget();
                        if (!w) return;
                        if (auto* mw = MainWindow::TheInstance()) {
                            mw->removeEventFilter(w);
                        }
                    });
                    // ParaView mode: do not auto-copy representations; start
                    // empty.
                    compView->setSubViewInitCallback(
                            [](vtkGLView* /*subView*/) {
                                // User picks entities via the Showing combo
                                // box.
                            });
                    compView->setRenderViewFactory([this]() -> vtkGLView* {
                        return m_viewFactory ? m_viewFactory() : nullptr;
                    });
                    // EntityListProvider for RENDER layout type as well.
                    compView->setEntityListProvider(collectDisplayableEntities);
                } else {
                    compView->setEntityListProvider(collectDisplayableEntities);
                    ccHObject* initEntity = nullptr;
                    auto& sel2 =
                            MainWindow::TheInstance()->getSelectedEntities();
                    if (!sel2.empty()) {
                        initEntity = sel2.front();
                    } else {
                        auto entities = collectDisplayableEntities();
                        if (!entities.empty()) initEntity = entities.front();
                    }
                    if (initEntity) {
                        compView->setInitialEntity(initEntity);
                    }
                    compView->setupGrid();
                }

                QWidget* wrapped = compView;
                if (m_frameFactory) {
                    wrapped = m_frameFactory(compView, compView->title());
                }
                if (!wrapped) return;

                wrapped->setProperty("CELL_INDEX", location);
                m_cellFrames[location] = wrapped;
                makeActive(wrapped);

                connect(compView, &vtkComparativeViewWidget::clicked, this,
                        [this, wrapped]() { makeActive(wrapped); });

                connect(compView, &vtkComparativeViewWidget::requestToolRebind,
                        this, [this](vtkGLView* view) {
                            if (view) {
                                ecvViewManager::instance().setActiveView(view);
                                if (auto* mw = MainWindow::TheInstance()) {
                                    mw->rebindToolsToActiveView(view);
                                }
                            }
                        });
                reload();
            };

    auto createOrthoSliceForCell = [this, cellOf]() {
        const int location = cellOf();
        auto* orthoView = new vtkOrthoSliceViewWidget(this);
        orthoView->setEntityListProvider(collectDisplayableEntities);

        auto* selCtrl = cvSelectionToolController::instance();
        if (selCtrl && selCtrl->highlighter()) {
            orthoView->connectExternalHighlighter(selCtrl->highlighter());
        }

        auto* activeView = dynamic_cast<vtkGLView*>(
                ecvViewManager::instance().getActiveView());
        orthoView->populateFromView(activeView);

        QWidget* wrapped = orthoView;
        if (m_frameFactory) {
            wrapped = m_frameFactory(orthoView, orthoView->title());
        }
        if (!wrapped) return;

        wrapped->setProperty("CELL_INDEX", location);
        m_cellFrames[location] = wrapped;
        makeActive(wrapped);

        connect(orthoView, &vtkOrthoSliceViewWidget::clicked, this,
                [this, wrapped]() { makeActive(wrapped); });
        reload();
    };
#endif  // USE_VTK_BACKEND

    for (const auto& vt : viewTypes) {
        auto* btn = new QPushButton(vt.label, actionsFrame);
        btn->setProperty("VIEW_TYPE_ID", vt.canonicalName);
        btn->setCursor(Qt::PointingHandCursor);
        btn->setEnabled(vt.available);
        if (vt.available) {
            if (vt.canonicalName == QLatin1String("Render View")) {
                connect(btn, &QPushButton::clicked, this,
                        createRenderViewForCell);
            } else if (vt.canonicalName == QLatin1String("SpreadSheet View")) {
                connect(btn, &QPushButton::clicked, this,
                        createSpreadSheetForCell);
            } else if (vt.canonicalName == QLatin1String("Python View")) {
                connect(btn, &QPushButton::clicked, this,
                        createPythonViewForCell);
#ifdef USE_VTK_BACKEND
            } else if (vt.canonicalName ==
                       QLatin1String("Render View (Comparative)")) {
                connect(btn, &QPushButton::clicked, this,
                        [createComparativeForCell]() {
                            createComparativeForCell(
                                    vtkComparativeViewWidget::RENDER);
                        });
            } else if (vt.canonicalName == QLatin1String("Eye Dome Lighting")) {
                connect(btn, &QPushButton::clicked, this, createEDLViewForCell);
            } else if (vt.canonicalName == QLatin1String("Line Chart View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::LINE_CHART);
                        });
            } else if (vt.canonicalName ==
                       QLatin1String("Line Chart View (Comparative)")) {
                connect(btn, &QPushButton::clicked, this,
                        [createComparativeForCell]() {
                            createComparativeForCell(
                                    vtkComparativeViewWidget::LINE_CHART);
                        });
            } else if (vt.canonicalName == QLatin1String("Bar Chart View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::BAR_CHART);
                        });
            } else if (vt.canonicalName ==
                       QLatin1String("Bar Chart View (Comparative)")) {
                connect(btn, &QPushButton::clicked, this,
                        [createComparativeForCell]() {
                            createComparativeForCell(
                                    vtkComparativeViewWidget::BAR_CHART);
                        });
            } else if (vt.canonicalName == QLatin1String("Histogram View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::HISTOGRAM);
                        });
            } else if (vt.canonicalName == QLatin1String("Box Chart View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::BOX_CHART);
                        });
            } else if (vt.canonicalName == QLatin1String("Image Chart View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::IMAGE_CHART);
                        });
            } else if (vt.canonicalName == QLatin1String("Point Chart View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::POINT_CHART);
                        });
            } else if (vt.canonicalName ==
                       QLatin1String("Quartile Chart View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::QUARTILE_CHART);
                        });
            } else if (vt.canonicalName ==
                       QLatin1String("Parallel Coordinates View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(
                                    vtkChartView::PARALLEL_COORDINATES);
                        });
            } else if (vt.canonicalName == QLatin1String("Plot Matrix View")) {
                connect(btn, &QPushButton::clicked, this,
                        [createChartForCell]() {
                            createChartForCell(vtkChartView::PLOT_MATRIX);
                        });
            } else if (vt.canonicalName == QLatin1String("Slice View")) {
                connect(btn, &QPushButton::clicked, this,
                        createSliceViewForCell);
            } else if (vt.canonicalName ==
                       QLatin1String("Orthographic Slice View")) {
                connect(btn, &QPushButton::clicked, this,
                        createOrthoSliceForCell);
#endif  // USE_VTK_BACKEND
            } else {
                connect(btn, &QPushButton::clicked, this,
                        createRenderViewForCell);
            }
        }
        btnLayout->addWidget(btn);
    }

    gridLayout->addWidget(actionsFrame, 1, 1);

    scrollArea->setWidget(scrollContent);
    outerLayout->addWidget(scrollArea, 1);

    return frame;
}

// ============================================================================
// Activation (ParaView pqMultiViewWidget::makeActive pattern)
// ============================================================================

bool ecvMultiViewWidget::eventFilter(QObject* caller, QEvent* evt) {
    if (evt->type() == QEvent::MouseButtonPress) {
        auto* wdg = qobject_cast<QWidget*>(caller);
        bool isInScope = wdg && (isAncestorOf(wdg) || wdg == this);
        if (!isInScope && m_poppedOut && m_popoutWindow &&
            (m_popoutWindow->isAncestorOf(wdg) ||
             wdg == m_popoutWindow.data())) {
            isInScope = true;
        }
        if (isInScope) {
            for (auto it = m_cellFrames.begin(); it != m_cellFrames.end();
                 ++it) {
                QWidget* frame = it.value();
                if (frame && (frame == wdg || frame->isAncestorOf(wdg))) {
                    makeActive(frame);
                    break;
                }
            }
        }
    } else if (evt->type() == QEvent::MouseMove && m_contentContainer &&
               caller != m_contentContainer) {
        // The pointer moved onto a frame: drop the splitter resize cursor
        // (pqHierarchicalGridWidget does the same from an app-wide filter).
        m_contentContainer->restoreCursor();
    } else if (evt->type() == QEvent::Close &&
               caller == m_popoutWindow.data()) {
        togglePopout();
    }
    return QWidget::eventFilter(caller, evt);
}

void ecvMultiViewWidget::makeActive(QWidget* frame) {
    if (m_activeFrame == frame) return;
    m_activeFrame = frame;

    ecvGenericGLDisplay* view = nullptr;
    if (m_layout && frame) {
        int location = findLocationForFrame(frame);
        if (location >= 0) {
            view = m_layout->getView(location);
        }
    }

    if (view) {
        ecvViewManager::instance().setActiveView(view);
    } else {
#ifdef USE_VTK_BACKEND
        auto* compView =
                frame ? frame->findChild<vtkComparativeViewWidget*>() : nullptr;
        if (!compView && frame)
            compView = qobject_cast<vtkComparativeViewWidget*>(frame);
        if (compView) {
            if (vtkGLView* sub = compView->activeSubView()) {
                ecvViewManager::instance().setActiveView(sub);
            }
        } else
#endif
        {
            updateFrameHighlighting();
        }
    }

    emit frameActivated();
}

void ecvMultiViewWidget::makeFrameActive() {
    if (m_activeFrame) {
        // Tab switch: frame already selected, but ecvViewManager may still
        // point at a different tab's view.  Force-sync the active view.
        ecvGenericGLDisplay* view = nullptr;
        if (m_layout) {
            int location = findLocationForFrame(m_activeFrame);
            if (location >= 0) {
                view = m_layout->getView(location);
            }
        }
        if (view) {
            ecvViewManager::instance().setActiveView(view);
        }
        return;
    }

    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        if (it.value()) {
            makeActive(it.value());
            return;
        }
    }
}

void ecvMultiViewWidget::redrawAllViews() {
    QTimer::singleShot(0, this, [this]() {
        for (auto it = m_viewFrames.constBegin(); it != m_viewFrames.constEnd();
             ++it) {
            if (auto* display = it.key()) {
#ifdef USE_VTK_BACKEND
                auto* glView = dynamic_cast<vtkGLView*>(display);
                if (glView) {
                    glView->redraw(false, true);
                }
#endif
            }
        }
    });
}

void ecvMultiViewWidget::markActive(ecvGenericGLDisplay* view) {
    QWidget* frame = findFrameForView(view);
    if (frame) {
        m_activeFrame = frame;
    }
    updateFrameHighlighting();
}

void ecvMultiViewWidget::updateFrameHighlighting() {
    QColor activeColor = palette().link().color();
    QString activeSS = QString("QFrame#CentralWidgetFrame "
                               "{ border: 2px solid rgb(%1, %2, %3); }")
                               .arg(activeColor.red())
                               .arg(activeColor.green())
                               .arg(activeColor.blue());

    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        QWidget* f = it.value();
        if (!f) continue;
        auto* contentFrame = f->findChild<QFrame*>("CentralWidgetFrame");
        if (!contentFrame) continue;

        bool isActive = (f == m_activeFrame);
        contentFrame->setStyleSheet(isActive ? activeSS : QString());

        auto* titleLabel = f->findChild<QLabel*>("ViewTitleLabel");
        if (titleLabel) {
            QString plain = titleLabel->property("plainTitle").toString();
            if (plain.isEmpty()) plain = titleLabel->text();
            titleLabel->setText(
                    isActive ? QString("<b><u>%1</u></b>").arg(plain) : plain);
        }
    }
}

// ============================================================================
// Popout (ParaView pqMultiViewWidget::togglePopout pattern)
// ============================================================================

bool ecvMultiViewWidget::togglePopout() {
    m_poppedOut = !m_poppedOut;

    if (m_poppedOut) {
        if (!m_popoutWindow) {
            auto* win = new QWidget(this, Qt::Window | Qt::CustomizeWindowHint |
                                                  Qt::WindowTitleHint |
                                                  Qt::WindowMaximizeButtonHint |
                                                  Qt::WindowCloseButtonHint);
            win->setObjectName("PopoutWindow");
            auto* wl = new QVBoxLayout(win);
            wl->setContentsMargins(0, 0, 0, 0);
            win->resize(this->size());
            m_popoutWindow.reset(win);
        }

        QString title = m_layout ? m_layout->name() : tr("Layout");
        m_popoutWindow->setWindowTitle(title);

        layout()->removeWidget(m_contentContainer);
        layout()->addWidget(m_popoutPlaceholder.data());
        m_popoutPlaceholder->show();

        m_popoutWindow->layout()->addWidget(m_contentContainer);
        m_popoutWindow->show();
    } else {
        Q_ASSERT(m_popoutWindow);
        m_popoutWindow->hide();
        m_popoutWindow->layout()->removeWidget(m_contentContainer);

        m_popoutPlaceholder->hide();
        layout()->removeWidget(m_popoutPlaceholder.data());
        layout()->addWidget(m_contentContainer);
    }
    return m_poppedOut;
}

// ============================================================================
// Split / Close / Maximize
// ============================================================================

void ecvMultiViewWidget::splitImpl(QWidget* frame, int dir) {
    if (!m_layout) return;
    int location = findLocationForFrame(frame);
    if (location < 0) return;

    QWidget* cellFrame = m_cellFrames.value(location);
    bool isEmptyCell =
            cellFrame && cellFrame->property("IS_EMPTY_CELL").toBool();
    bool hasNonGLFrame = cellFrame && !isEmptyCell &&
                         (m_viewFrames.key(cellFrame, nullptr) == nullptr);
    ecvGenericGLDisplay* origView = m_layout->getView(location);

    disconnect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
               &ecvMultiViewWidget::reload);

    int child1 = m_layout->split(
            location, static_cast<ecvViewLayoutProxy::Direction>(dir));
    if (child1 < 0) {
        connect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
                &ecvMultiViewWidget::reload);
        return;
    }

    if (hasNonGLFrame) {
        QWidget* nonGLFrame = m_cellFrames.take(location);
        if (nonGLFrame) {
            m_cellFrames[child1] = nonGLFrame;
            nonGLFrame->setProperty("CELL_INDEX", child1);
        }
    }

    connect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
            &ecvMultiViewWidget::reload);
    reload();
}

void ecvMultiViewWidget::onSplitHorizontal(QWidget* frame) {
    splitImpl(frame, static_cast<int>(ecvViewLayoutProxy::HORIZONTAL));
}

void ecvMultiViewWidget::onSplitVertical(QWidget* frame) {
    splitImpl(frame, static_cast<int>(ecvViewLayoutProxy::VERTICAL));
}

void ecvMultiViewWidget::onCloseView(QWidget* frame) {
    if (!m_layout) return;
    int location = findLocationForFrame(frame);
    if (location < 0) return;

    auto* view = m_layout->getView(location);

    if (view) {
        emit viewClosing(view);
    }

    disconnect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
               &ecvMultiViewWidget::reload);

    m_layout->removeViewAt(location);

    int parentLocation = -1;
    if (location != 0) {
        parentLocation = ecvViewLayoutProxy::parent(location);
        int sibling =
                (location == ecvViewLayoutProxy::firstChild(parentLocation))
                        ? ecvViewLayoutProxy::secondChild(parentLocation)
                        : ecvViewLayoutProxy::firstChild(parentLocation);

        QWidget* sibFrame = m_cellFrames.value(sibling);
        bool sibIsEmptyCell =
                sibFrame && sibFrame->property("IS_EMPTY_CELL").toBool();
        if (sibFrame && !sibIsEmptyCell &&
            !m_cellFrames.contains(parentLocation)) {
            m_cellFrames.take(sibling);
            m_cellFrames[parentLocation] = sibFrame;
            sibFrame->setProperty("CELL_INDEX", parentLocation);
        }

        m_layout->collapse(location);
    }

    connect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
            &ecvMultiViewWidget::reload);

    if (view) {
#ifdef USE_VTK_BACKEND
        auto* glView = dynamic_cast<vtkGLView*>(view);
        if (glView) {
            glView->setSceneDB(nullptr);
            emit glView->aboutToClose(glView);
            glView->disconnect();
            // reload() below drops the frame of a view that left the layout;
            // the view follows right after.
            glView->deleteLater();
        }
#endif
    } else {
#ifdef USE_VTK_BACKEND
        auto* compView =
                frame ? frame->findChild<vtkComparativeViewWidget*>() : nullptr;
        if (!compView && frame)
            compView = qobject_cast<vtkComparativeViewWidget*>(frame);
        if (compView) {
#ifdef USE_VTK_BACKEND
            if (auto* selCtrl = cvSelectionToolController::instance()) {
                compView->disconnectExternalHighlighter();
                if (auto* hl = selCtrl->highlighter()) {
                    auto* activeVis = dynamic_cast<Visualization::VtkVis*>(
                            hl->getVisualizer());
                    for (auto* sv : compView->subViews()) {
                        if (sv && sv->getVisualizer3D() == activeVis) {
                            selCtrl->setVisualizer(nullptr);
                            break;
                        }
                    }
                }
            }
#endif
            compView->shutdown();
            compView->disconnect();
        }

        auto* orthoView =
                frame ? frame->findChild<vtkOrthoSliceViewWidget*>() : nullptr;
        if (!orthoView && frame)
            orthoView = qobject_cast<vtkOrthoSliceViewWidget*>(frame);
        if (orthoView) orthoView->disconnect();
#endif
        m_cellFrames.remove(location);
        if (frame) {
            frame->hide();
            frame->deleteLater();
        }
    }

    reload();
    makeFrameActive();
}

void ecvMultiViewWidget::onMaximize(QWidget* frame) {
    if (!m_layout) return;
    int location = findLocationForFrame(frame);
    if (location < 0) return;

    if (m_layout->maximizedCell() == location) {
        m_layout->restoreMaximizedState();
    } else {
        m_layout->maximizeCell(location);
    }
}

// ============================================================================
// Decoration visibility
// ============================================================================

void ecvMultiViewWidget::normalizeViewFrameLayout() {
    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        QWidget* f = it.value();
        if (!f) continue;
        auto* titleBar = f->findChild<QWidget*>("ViewTitleBar");
        auto* contentFrame = f->findChild<QFrame*>("CentralWidgetFrame");
        if (titleBar) {
            titleBar->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
            titleBar->setMinimumHeight(0);
            titleBar->setMaximumHeight(QWIDGETSIZE_MAX);
            titleBar->updateGeometry();
        }
        if (contentFrame) {
            contentFrame->setMinimumSize(0, 0);
            contentFrame->setMaximumSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX);
            contentFrame->setSizePolicy(QSizePolicy::Expanding,
                                        QSizePolicy::Expanding);
            if (auto* cl = qobject_cast<QVBoxLayout*>(contentFrame->layout())) {
                for (int i = 0; i < cl->count(); ++i) {
                    if (auto* w = cl->itemAt(i)->widget()) {
                        w->setMinimumSize(0, 0);
                        w->setMaximumSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX);
                        w->setSizePolicy(QSizePolicy::Expanding,
                                         QSizePolicy::Expanding);
                        cl->setStretch(i, 1);
                    }
                }
                cl->activate();
            }
        }
        if (auto* fl = qobject_cast<QVBoxLayout*>(f->layout())) {
            if (titleBar) {
                const int ti = fl->indexOf(titleBar);
                if (ti >= 0) fl->setStretch(ti, 0);
            }
            if (contentFrame) {
                const int ci = fl->indexOf(contentFrame);
                if (ci >= 0) fl->setStretch(ci, 1);
            }
            fl->activate();
        }
        f->updateGeometry();
    }
    updateGeometry();
}

void ecvMultiViewWidget::setDecorationsVisibility(bool visible) {
    if (m_decorationsVisible == visible) return;
    m_decorationsVisible = visible;

    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        QWidget* f = it.value();
        if (!f) continue;
        auto* titleBar = f->findChild<QWidget*>("ViewTitleBar");
        auto* contentFrame = f->findChild<QFrame*>("CentralWidgetFrame");
        if (titleBar) {
            titleBar->setVisible(visible);
        }
        if (contentFrame) {
            if (visible) {
                contentFrame->setFrameStyle(QFrame::Plain | QFrame::Box);
                contentFrame->setLineWidth(2);
            } else {
                contentFrame->setFrameShape(QFrame::NoFrame);
            }
            if (auto* cl = contentFrame->layout()) {
                const int m = visible ? 1 : 0;
                cl->setContentsMargins(m, m, m, m);
            }
        }
    }

    if (visible) {
        normalizeViewFrameLayout();
    }

    emit decorationsVisibilityChanged(visible);
}

void ecvMultiViewWidget::lockViewSize(const QSize& size) {
    QSize maxSz =
            size.isEmpty() ? QSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX) : size;

    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        QWidget* f = it.value();
        if (!f) continue;
        auto* contentFrame = f->findChild<QFrame*>("CentralWidgetFrame");
        if (contentFrame) contentFrame->setMaximumSize(maxSz);
    }
}

void ecvMultiViewWidget::reset() {
    if (m_layout) {
        destroyAllViews();
        m_layout->reset();
    }
}

QList<vtkGLView*> ecvMultiViewWidget::destroyAllViews() {
    QList<vtkGLView*> orphaned;
    if (!m_layout) return orphaned;

    if (m_layout) {
        disconnect(m_layout, &ecvViewLayoutProxy::layoutChanged, this,
                   &ecvMultiViewWidget::reload);
    }

    auto views = m_layout->getViews();
    for (auto* v : views) {
        emit viewClosing(v);
        m_layout->removeView(v);
#ifdef USE_VTK_BACKEND
        auto* glView = dynamic_cast<vtkGLView*>(v);
        if (glView) {
            emit glView->aboutToClose(glView);
            orphaned.append(glView);
        }
#endif
    }

    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        QWidget* frame = it.value();
        if (frame) {
#ifdef USE_VTK_BACKEND
            auto* compView = frame->findChild<vtkComparativeViewWidget*>();
            if (!compView)
                compView = qobject_cast<vtkComparativeViewWidget*>(frame);
            if (compView) compView->shutdown();
#endif
            frame->hide();
            frame->deleteLater();
        }
    }
    m_cellFrames.clear();
    m_viewFrames.clear();

    return orphaned;
}

// ============================================================================
// Convert Cell (ParaView "Convert To..." pattern)
// ============================================================================

void ecvMultiViewWidget::convertCell(int location,
                                     const QString& canonicalName) {
    if (!m_layout) return;

    auto findBtn = [this, location, &canonicalName]() -> QPushButton* {
        QWidget* emptyWidget = m_cellFrames.value(location);
        if (!emptyWidget) return nullptr;
        for (auto* btn : emptyWidget->findChildren<QPushButton*>()) {
            if (btn->property("VIEW_TYPE_ID").toString() == canonicalName)
                return btn;
        }
        return nullptr;
    };

    QTimer::singleShot(0, this, [this, location, canonicalName, findBtn]() {
        reload();
        QTimer::singleShot(50, this, [findBtn]() {
            auto* btn = findBtn();
            if (btn && btn->isEnabled()) {
                btn->click();
            }
        });
    });
}

// ============================================================================
// Helpers
// ============================================================================

QWidget* ecvMultiViewWidget::findFrameForView(ecvGenericGLDisplay* view) const {
    auto it = m_viewFrames.find(view);
    return (it != m_viewFrames.end()) ? it.value() : nullptr;
}

int ecvMultiViewWidget::findLocationForFrame(QWidget* frame) const {
    if (!frame) return -1;
    QVariant v = frame->property("CELL_INDEX");
    if (v.isValid()) return v.toInt();

    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        if (it.value() == frame) return it.key();
    }
    return -1;
}

void ecvMultiViewWidget::setViewCloseButtonsEnabled(bool enabled) {
    for (auto it = m_cellFrames.begin(); it != m_cellFrames.end(); ++it) {
        if (!it.value()) continue;
        auto* btn = it.value()->findChild<QToolButton*>(
                QStringLiteral("closeViewBtn"));
        if (btn) btn->setEnabled(enabled);
    }
}
