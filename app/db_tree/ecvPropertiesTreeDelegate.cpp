// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvPropertiesTreeDelegate.h"

// Local
#include "../MainWindow.h"
#include "CommonSettings.h"
#include "ecvAxesGridDialog.h"
#include "ecvColorScaleEditorDlg.h"
#include "ecvColorScaleSelector.h"
#include "ecvFileUtils.h"
#include "ecvOptions.h"
#include "ecvPersistentSettings.h"
#include "ecvSettingManager.h"
#include "ecvTextureFileSelector.h"
#include "matrixDisplayDlg.h"
#include "sfEditDlg.h"

// Note: PCL Selection Tools includes removed. Selection properties are now
// handled by cvFindDataDockWidget in a standalone dock, not integrated into
// the properties tree delegate.

// CV_DB_LIB
#include <CVLog.h>
#include <LineSet.h>
#include <ecv2DLabel.h>
#include <ecv2DViewportLabel.h>
#include <ecv2DViewportObject.h>
#include <ecvAdvancedTypes.h>
#include <ecvCameraSensor.h>
#include <ecvCircle.h>
#include <ecvColorScalesManager.h>
#include <ecvCone.h>
#include <ecvCoordinateSystem.h>
#include <ecvDisc.h>
#include <ecvDisplayTypes.h>
#include <ecvDrawContext.h>
#include <ecvFacet.h>
#include <ecvGBLSensor.h>
#include <ecvGenericGLDisplay.h>
#include <ecvGenericPrimitive.h>
#include <ecvGuiParameters.h>
#include <ecvHObject.h>
#include <ecvHObjectCaster.h>
#include <ecvImage.h>
#include <ecvIndexedTransformationBuffer.h>
#include <ecvKdTree.h>
#include <ecvMaterialSet.h>
#include <ecvMesh.h>
#include <ecvOctree.h>
#include <ecvOctreeProxy.h>
#include <ecvPlane.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvRepresentationManager.h>
#include <ecvScalarField.h>
#include <ecvSensor.h>
#include <ecvSphere.h>
#include <ecvSubMesh.h>
#include <ecvViewManager.h>
#include <ecvViewRepresentation.h>

// Qt
#include <QAbstractItemView>
#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFileInfo>
#include <QGraphicsPixmapItem>
#include <QGraphicsScene>
#include <QGraphicsView>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QIcon>
#include <QImage>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QPixmap>
#include <QPushButton>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSet>
#include <QSlider>
#include <QSpinBox>
#include <QStandardItemModel>
#include <QToolButton>
#include <QTreeView>
#include <QVBoxLayout>

// STL
#include <algorithm>
#include <exception>
#include <functional>
#include <utility>

// System
#include <assert.h>
#include <ecvRedrawScope.h>

#include <QTimer>
#include <cmath>

namespace {

/*! Zoomable viewer for metadata images with one-click / all export.
 *  Opens at a sensible default size (~2/3 of the available screen) and fits
 *  the image to the window once shown, so even a small 96x96 mask opens
 *  enlarged instead of thumbnail-sized. Zoom follows the mouse wheel;
 *  window resizes keep re-fitting only until the user zooms manually,
 *  after which their zoom level is preserved. Export buttons call back
 *  into the delegate, which forwards the request to the DB root. */
class MetadataImageViewer : public QDialog {
public:
    using ExportCallback = std::function<void()>;

    MetadataImageViewer(const QImage& image,
                        const QString& title,
                        ExportCallback onExportOne,
                        ExportCallback onExportAll,
                        QWidget* parent)
        : QDialog(parent),
          m_image(image),
          m_onExportOne(std::move(onExportOne)),
          m_onExportAll(std::move(onExportAll)) {
        setWindowTitle(title);
        setModal(true);

        m_scene = new QGraphicsScene(this);
        m_pixmapItem = m_scene->addPixmap(QPixmap::fromImage(m_image));
        m_pixmapItem->setTransformationMode(Qt::SmoothTransformation);

        m_view = new ZoomGraphicsView(this);
        m_view->setScene(m_scene);
        m_view->setRenderHint(QPainter::SmoothPixmapTransform);
        m_view->setDragMode(QGraphicsView::ScrollHandDrag);
        m_view->zoomChanged = [this]() {
            m_userZoomed = true;  // manual zoom stops the auto re-fit
            updateZoomLabel();
        };

        m_zoomLabel = new QLabel(this);
        m_zoomLabel->setMinimumWidth(56);

        auto* fitBtn = new QToolButton(this);
        fitBtn->setText(tr("Fit"));
        auto* oneBtn = new QToolButton(this);
        oneBtn->setText(tr("100%"));
        auto* exportBtn = new QToolButton(this);
        exportBtn->setText(tr("Export to DB"));
        auto* exportAllBtn = new QToolButton(this);
        exportAllBtn->setText(tr("Export all to DB"));

        auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
        connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
        connect(fitBtn, &QToolButton::clicked, this,
                &MetadataImageViewer::fitToWindow);
        connect(oneBtn, &QToolButton::clicked, this,
                &MetadataImageViewer::zoomTo100);
        connect(exportBtn, &QToolButton::clicked, this, [this]() {
            if (m_onExportOne) m_onExportOne();
        });
        connect(exportAllBtn, &QToolButton::clicked, this, [this]() {
            if (m_onExportAll) m_onExportAll();
        });

        auto* toolbar = new QHBoxLayout;
        toolbar->addWidget(fitBtn);
        toolbar->addWidget(oneBtn);
        toolbar->addWidget(m_zoomLabel);
        toolbar->addStretch(1);
        toolbar->addWidget(exportBtn);
        toolbar->addWidget(exportAllBtn);
        toolbar->addWidget(buttons);

        auto* layout = new QVBoxLayout(this);
        layout->addWidget(m_view, 1);
        layout->addLayout(toolbar);

        // Sensible default dialog size: ~2/3 of the available screen area
        // (bounded). Without this the dialog collapses to the layout's
        // sizeHint and a small mask opens in a thumbnail-sized window.
        const QRect available =
                QGuiApplication::primaryScreen()->availableGeometry();
        resize(qMin(1024, available.width() * 2 / 3),
               qMin(768, available.height() * 2 / 3));

        // Pre-show approximation only: the viewport has no real size yet, so
        // fitToWindow runs again in showEvent once the layout is done.
        fitToWindow();
    }

public slots:
    void fitToWindow() {
        if (!m_view || !m_pixmapItem) return;
        m_userZoomed = false;  // Fit re-enables the follow-window behavior
        m_view->fitInView(m_pixmapItem, Qt::KeepAspectRatio);
        updateZoomLabel();
    }

    void zoomTo100() {
        if (!m_view) return;
        m_userZoomed = true;
        m_view->resetTransform();
        updateZoomLabel();
    }

    void updateZoomLabel() {
        if (!m_view) return;
        const qreal scale = m_view->transform().m11();
        if (m_zoomLabel) {
            m_zoomLabel->setText(tr("Zoom: %1%").arg(qRound(scale * 100.0)));
        }
        if (m_pixmapItem) {
            // Enlarged binary masks stay crisp with nearest-neighbor
            // sampling; downscaled views look better filtered.
            m_pixmapItem->setTransformationMode(
                    scale >= 1.0 ? Qt::FastTransformation
                                 : Qt::SmoothTransformation);
        }
    }

protected:
    void showEvent(QShowEvent* event) override {
        QDialog::showEvent(event);
        // The constructor-time fit ran before layout: re-fit now that the
        // viewport has its real size so the image opens fit-to-window with
        // its aspect ratio preserved (small masks get enlarged).
        if (!m_userZoomed) fitToWindow();
    }

    void resizeEvent(QResizeEvent* event) override {
        QDialog::resizeEvent(event);
        // Follow window resizes until the user zooms manually (wheel or
        // 100%); afterwards their zoom level is preserved.
        if (!m_userZoomed) fitToWindow();
    }

private:
    /*! Graphics view with cursor-anchored wheel zooming. */
    class ZoomGraphicsView : public QGraphicsView {
    public:
        explicit ZoomGraphicsView(QWidget* parent = nullptr)
            : QGraphicsView(parent) {}
        std::function<void()> zoomChanged;

    protected:
        void wheelEvent(QWheelEvent* event) override {
            const double factor = (event->angleDelta().y() > 0) ? 1.25 : 0.8;
            // Clamp the zoom range (1% .. 4000%) so the transform and the
            // scene coordinates stay sane under repeated wheel events.
            const qreal current = transform().m11();
            if ((factor > 1.0 && current >= 40.0) ||
                (factor < 1.0 && current <= 0.01)) {
                event->accept();
                return;
            }
            // Zoom around the cursor position (mapToScene takes QPoint).
#if QT_VERSION >= QT_VERSION_CHECK(5, 14, 0)
            const QPointF anchor = mapToScene(event->position().toPoint());
#else
            const QPointF anchor = mapToScene(event->pos());
#endif
            scale(factor, factor);
            const QPointF delta = mapToScene(
#if QT_VERSION >= QT_VERSION_CHECK(5, 14, 0)
                                          event->position().toPoint()
#else
                                          event->pos()
#endif
                                                  ) -
                                  anchor;
            translate(delta.x(), delta.y());
            if (zoomChanged) zoomChanged();
            event->accept();
        }
    };

    QImage m_image;
    QGraphicsScene* m_scene = nullptr;
    QGraphicsPixmapItem* m_pixmapItem = nullptr;
    ZoomGraphicsView* m_view = nullptr;
    QLabel* m_zoomLabel = nullptr;
    ExportCallback m_onExportOne;
    ExportCallback m_onExportAll;
    bool m_userZoomed = false;  ///< manual zoom disables the auto re-fit
};

void refreshActiveDisplayLikeUpdateScreen() {
    if (QWidget* w = ecvViewManager::instance().activeWidget()) {
        w->update();
    }
    if (auto* view = ecvViewManager::instance().getEffectiveView()) {
        view->updateScene();
    }
    if (ecvViewManager::instance().viewCount() > 1) {
        ecvViewManager::instance().refreshAll();
    }
}

void refreshOpacityPreview(ecvGenericGLDisplay* preferredView = nullptr) {
    ecvGenericGLDisplay* view = preferredView;
    if (!view) {
        view = ecvViewManager::instance().getEffectiveView();
    }
    if (view) {
        view->renderScene();
    }
}

bool isOpacityFolder(const ccHObject* obj) { return obj && obj->isGroup(); }

bool isLineEntity(const ccHObject* obj) {
    return obj && (obj->isKindOf(CV_TYPES::POLY_LINE) ||
                   obj->isKindOf(CV_TYPES::LINESET));
}

bool isOpacityRenderable(const ccHObject* obj) {
    return obj && obj->isEnabled() &&
           (obj->isKindOf(CV_TYPES::POINT_CLOUD) ||
            obj->isKindOf(CV_TYPES::MESH) ||
            obj->isKindOf(CV_TYPES::PRIMITIVE) || isLineEntity(obj) ||
            obj->isKindOf(CV_TYPES::FACET) ||
            // Camera frustum lines: opacity applies to the line blocks /
            // dedicated line actor (NOT to the 0.2-alpha frustum side
            // planes, which keep their own fixed translucency).
            obj->isKindOf(CV_TYPES::SENSOR));
}

// A facet owns no actor under its own viewID: its renderable content is the
// contour polyline + polygon mesh children. Appearance edits (opacity / light)
// must therefore recurse into children exactly like a group folder, otherwise
// they address an actor-less ID (setMeshOpacity warns "not found", light stores
// an override no actor reads).
bool isOpacityComposite(const ccHObject* obj) {
    return isOpacityFolder(obj) || (obj && obj->isKindOf(CV_TYPES::FACET));
}

// Renderable AND owning a dedicated actor under its own viewID. Facets are
// renderable containers but their own ID has no actor, so the recursive apply
// skips the facet itself and descends into its children.
bool ownsAppearanceActor(const ccHObject* obj) {
    return isOpacityRenderable(obj) && !(obj && obj->isKindOf(CV_TYPES::FACET));
}

ENTITY_TYPE opacityEntityType(const ccHObject* obj) {
    if (!obj) {
        return ENTITY_TYPE::ECV_POINT_CLOUD;
    }
    if (obj->isKindOf(CV_TYPES::POINT_CLOUD)) {
        return ENTITY_TYPE::ECV_POINT_CLOUD;
    }
    if (obj->isKindOf(CV_TYPES::CAMERA_SENSOR)) {
        // Route through setMeshOpacity: it carries the composite branch
        // (per-BLOCK opacity for aggregated frustum leaves, no sibling
        // pollution) and resolves the dedicated line actor otherwise.
        return ENTITY_TYPE::ECV_MESH;
    }
    if (obj->isKindOf(CV_TYPES::MESH) || obj->isKindOf(CV_TYPES::PRIMITIVE) ||
        obj->isKindOf(CV_TYPES::FACET)) {
        return ENTITY_TYPE::ECV_MESH;
    }
    if (isLineEntity(obj)) {
        return ENTITY_TYPE::ECV_LINES_3D;
    }
    return ENTITY_TYPE::ECV_POINT_CLOUD;
}

ecvGenericGLDisplay* applyLightIntensityToObjects(ccHObject* obj,
                                                  double intensity,
                                                  ecvGenericGLDisplay* view,
                                                  bool triggerRender) {
    if (!obj || !view) {
        return nullptr;
    }

    // Composite fast path: a container owning a composite group carries one
    // shared material — apply the intensity at group level (O(1)) instead of
    // recursing per leaf. The per-leaf recursion used to evict ALL leaves
    // from the group (one [light] eviction each), destroying the aggregation
    // and blanking every mesh until the next full draw-tree rebuild.
    const QString containerId = obj->getViewId();
    if (!containerId.isEmpty() && view->hasCompositeGroup(containerId)) {
        view->setObjectLightIntensity(containerId, intensity, triggerRender);
        ecvGenericGLDisplay* previewView = view;
        for (unsigned i = 0; i < obj->getChildrenNumber(); ++i) {
            ccHObject* child = obj->getChild(i);
            const QString childId = child ? child->getViewId() : QString();
            if (!childId.isEmpty() && view->isCompositeLeafEntity(childId)) {
                continue;  // covered by the group material
            }
            if (auto* childView = applyLightIntensityToObjects(
                        child, intensity, view, triggerRender)) {
                previewView = childView;
            }
        }
        return previewView;
    }

    ecvGenericGLDisplay* previewView = nullptr;
    if (isOpacityRenderable(obj)) {
        const QString viewID = obj->getViewId();
        if (!viewID.isEmpty()) {
            view->setObjectLightIntensity(viewID, intensity, triggerRender);
            previewView = view;
        }
    }

    for (unsigned i = 0; i < obj->getChildrenNumber(); ++i) {
        if (auto* childView = applyLightIntensityToObjects(
                    obj->getChild(i), intensity, view, triggerRender)) {
            previewView = childView;
        }
    }
    return previewView;
}

ecvGenericGLDisplay* applyOpacityToVtkOnly(ccHObject* obj,
                                           float opacity,
                                           ecvGenericGLDisplay* defaultView) {
    if (!obj) {
        return nullptr;
    }

    ecvGenericGLDisplay* previewView = nullptr;
    if (ownsAppearanceActor(obj)) {
        PROPERTY_PARAM param(obj, static_cast<double>(opacity));
        param.entityType = opacityEntityType(obj);
        param.viewId = obj->getViewId();
        param.viewport = 0;

        ecvGenericGLDisplay* targetView =
                const_cast<ecvGenericGLDisplay*>(obj->getDisplay());
        if (!targetView) {
            targetView = defaultView;
        }
        if (targetView) {
            targetView->changeEntityProperties(param);
            previewView = targetView;
        }
    }

    for (unsigned i = 0; i < obj->getChildrenNumber(); ++i) {
        if (auto* childView = applyOpacityToVtkOnly(obj->getChild(i), opacity,
                                                    defaultView)) {
            previewView = childView;
        }
    }
    return previewView;
}

void fillDrawContextFromEffectiveView(CC_DRAW_CONTEXT& context) {
    if (auto* v = ecvViewManager::instance().getEffectiveView()) {
        v->getContext(context);
    }
}

}  // namespace

// Default 'None' string
const char* ccPropertiesTreeDelegate::s_noneString = QT_TR_NOOP("None");

// Default color sources string
const char* ccPropertiesTreeDelegate::s_rgbColor = "RGB";
const char* ccPropertiesTreeDelegate::s_sfColor = QT_TR_NOOP("Scalar field");

// Other strings
const char* ccPropertiesTreeDelegate::s_defaultPointSizeString =
        QT_TR_NOOP("Default");
const char* ccPropertiesTreeDelegate::s_defaultPolyWidthSizeString =
        QT_TR_NOOP("Default Width");

// Section separators follow the active palette; fixed darkGray/white was
// unreadable in the light Custom theme and inconsistent with Native mode.
constexpr const char* SEPARATOR_STYLESHEET(
        "QLabel { background-color: palette(alternate-base); "
        "color: palette(text); font-weight: bold; }");

// Shortcut to create a delegate item
QStandardItem* ITEM(QString name,
                    Qt::ItemFlag additionalFlags = Qt::NoItemFlags,
                    ccPropertiesTreeDelegate::CC_PROPERTY_ROLE role =
                            ccPropertiesTreeDelegate::OBJECT_NO_PROPERTY) {
    QStandardItem* item = new QStandardItem(name);
    // flags
    item->setFlags(Qt::ItemIsEnabled | additionalFlags);
    // role (if any)
    if (role != ccPropertiesTreeDelegate::OBJECT_NO_PROPERTY)
        item->setData(role);

    return item;
}

// Shortcut to create a checkable delegate item
QStandardItem* CHECKABLE_ITEM(bool checkState,
                              ccPropertiesTreeDelegate::CC_PROPERTY_ROLE role) {
    QStandardItem* item = ITEM("", Qt::ItemIsUserCheckable, role);
    // check state
    item->setCheckState(checkState ? Qt::Checked : Qt::Unchecked);

    return item;
}

// Shortcut to create a persistent editor item
QStandardItem* PERSISTENT_EDITOR(
        ccPropertiesTreeDelegate::CC_PROPERTY_ROLE role) {
    return ITEM(QString(), Qt::ItemIsEditable, role);
}

ccPropertiesTreeDelegate::ccPropertiesTreeDelegate(QStandardItemModel* model,
                                                   QAbstractItemView* view,
                                                   QObject* parent)
    : QStyledItemDelegate(parent),
      m_currentObject(nullptr),
      m_model(model),
      m_view(view),
      m_viewer(nullptr),
      m_lastFocusItemRole(OBJECT_NO_PROPERTY),
      m_pendingOpacityValue(-1),
      m_pendingLightIntensity(-1.0),
      m_lastPreviewView(nullptr) {
    // Note: Selection properties are now handled by cvFindDataDockWidget,
    // a standalone dock widget that is decoupled from the properties tree.
    assert(m_model && m_view);

    // ParaView pqView::render() coalesces StillRender requests with a 1 ms
    // timer.
    m_viewPropertyRenderTimer.setSingleShot(true);
    m_viewPropertyRenderTimer.setInterval(1);
    connect(&m_viewPropertyRenderTimer, &QTimer::timeout, this,
            [this]() { refreshOpacityPreview(m_lastPreviewView); });

    // Click-to-view for metadata image thumbnails (rows carrying
    // METADATA_IMAGE_ROLE are set up by fillWithMetaData).
    if (m_view) {
        connect(m_view, &QAbstractItemView::clicked, this,
                &ccPropertiesTreeDelegate::onMetadataImageClicked);
    }
}

ccPropertiesTreeDelegate::~ccPropertiesTreeDelegate() { unbind(); }

QSize ccPropertiesTreeDelegate::sizeHint(const QStyleOptionViewItem& option,
                                         const QModelIndex& index) const {
    assert(m_model);

    QStandardItem* item = m_model->itemFromIndex(index);

    // Persistent editors own the cell, rather than the text sub-rectangle
    // returned by a style. Their actual polished controls may be taller than
    // legacy 24px rows (and matrix/tab editors have a composite size hint).
    if (m_view) {
        if (QWidget* editor = m_view->indexWidget(index)) {
            editor->ensurePolished();
            return editor->sizeHint()
                    .expandedTo(editor->minimumSizeHint())
                    .expandedTo(editor->minimumSize());
        }
    }

    if (item && item->data().isValid()) {
        switch (item->data().toInt()) {
            case OBJECT_CURRENT_DISPLAY:
            case OBJECT_CURRENT_SCALAR_FIELD:
            case OBJECT_OCTREE_TYPE:
            case OBJECT_COLOR_RAMP_STEPS:
            case OBJECT_CLOUD_POINT_SIZE:
            case OBJECT_CLOUD_POINT_GAUSSIAN_RADIUS:
            case OBJECT_CLOUD_POINT_GAUSSIAN_PRESET:
            case OBJECT_OPACITY:
                return QSize(50, 24);
            case OBJECT_COLOR_SOURCE:
            case OBJECT_POLYLINE_WIDTH:
            case OBJECT_MESH_TEXTUREFILE:
            case OBJECT_CURRENT_COLOR_RAMP:
                return QSize(70, 24);
            case OBJECT_CLOUD_SF_EDITOR:
                return QSize(250, 200);
            case OBJECT_SENSOR_MATRIX_EDITOR:
            case OBJECT_HISTORY_MATRIX_EDITOR:
            case OBJECT_GLTRANS_MATRIX_EDITOR:
                return QSize(250, 140);
                // Note: OBJECT_SELECTION_PROPERTIES case removed - selection
                // properties are now in standalone cvFindDataDockWidget
        }
    }

    QSize hint = QStyledItemDelegate::sizeHint(option, index);
    QString text = index.data(Qt::DisplayRole).toString();
    text.replace(QChar(0x2028), QLatin1Char('\n'));
    if (text.contains(QLatin1Char('\n'))) {
        // Bounding-box values are explicit multiline data, not a word-wrapped
        // one-line label. Some styles return their generic item height even
        // though QStyledItemDelegate supplied a text layout with three lines.
        hint.setHeight(std::max(
                hint.height(), int(option.fontMetrics.lineSpacing() *
                                           (text.count(QLatin1Char('\n')) + 1) +
                                   4)));
    }
    return hint;
}

void ccPropertiesTreeDelegate::unbind() {
    if (m_model) m_model->disconnect(this);
    // Clear texture path maps when unbinding
    // This ensures we don't keep stale references to removed objects
    m_meshTexturePathMaps.clear();
}

ccHObject* ccPropertiesTreeDelegate::getCurrentObject() {
    return m_currentObject;
}

void ccPropertiesTreeDelegate::fillModel(ccHObject* hObject) {
    if (!hObject) {
        CVLog::Print(
                "[ccPropertiesTreeDelegate::fillModel] Called with nullptr, "
                "clearing");
        unbind();
        if (m_model) {
            m_model->removeRows(0, m_model->rowCount());
        }
        m_currentObject = nullptr;
        return;
    }

    unbind();

    m_currentObject = hObject;

    // Metadata image entries are re-collected by fillWithMetaData below.
    m_metadataImages.clear();

    // save current scroll position
    int scrollPos = (m_view && m_view->verticalScrollBar()
                             ? m_view->verticalScrollBar()->value()
                             : 0);

    if (m_model) {
        m_model->removeRows(0, m_model->rowCount());
        m_model->setColumnCount(2);
        m_model->setHeaderData(0, Qt::Horizontal, tr("Property"));
        m_model->setHeaderData(1, Qt::Horizontal, tr("State/Value"));
    }

    // Ensure header is visible when displaying normal properties
    // (it may have been hidden when showing only selection properties)
    if (m_view) {
        QTreeView* treeView = qobject_cast<QTreeView*>(m_view);
        if (treeView && treeView->header()) {
            treeView->header()->show();
        }
    }

    // Note: Selection properties are no longer shown in the properties tree.
    // They are now displayed in the standalone cvFindDataDockWidget.

    if (m_currentObject->isHierarchy())
        if (!m_currentObject->isA(
                    CV_TYPES::VIEWPORT_2D_LABEL))  // don't need to display this
                                                   // kind of info for viewport
                                                   // labels!
            fillWithHObject(m_currentObject);

    // Per-view representation overrides
    fillWithPerViewProperties();

    // View properties (ParaView-style) - added right after CV Object section.
    // ccImage is a pure 2D overlay with its own Alpha control;
    // Light/Opacity/AxesGrid do not apply (matching CloudCompare).
    if (m_currentObject->getViewId().length() > 0 &&
        !m_currentObject->isA(CV_TYPES::IMAGE)) {
        fillWithViewProperties();
    }

    if (m_currentObject->isA(CV_TYPES::COORDINATESYSTEM)) {
        fillWithCoordinateSystem(
                ccHObjectCaster::ToCoordinateSystem(m_currentObject));
    } else if (m_currentObject->isKindOf(CV_TYPES::POINT_CLOUD)) {
        fillWithPointCloud(
                ccHObjectCaster::ToGenericPointCloud(m_currentObject));
    } else if (m_currentObject->isKindOf(CV_TYPES::MESH)) {
        fillWithMesh(ccHObjectCaster::ToGenericMesh(m_currentObject));

        if (m_currentObject->isKindOf(CV_TYPES::PRIMITIVE)) {
            fillWithPrimitive(ccHObjectCaster::ToPrimitive(m_currentObject));
        }
    } else if (m_currentObject->isA(CV_TYPES::FACET)) {
        fillWithFacet(ccHObjectCaster::ToFacet(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::POLY_LINE)) {
        fillWithPolyline(ccHObjectCaster::ToPolyline(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::LINESET)) {
        fillWithLineSet(ccHObjectCaster::ToLineSet(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::POINT_OCTREE)) {
        fillWithPointOctree(ccHObjectCaster::ToOctree(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::POINT_KDTREE)) {
        fillWithPointKdTree(ccHObjectCaster::ToKdTree(m_currentObject));
    } else if (m_currentObject->isKindOf(CV_TYPES::IMAGE)) {
        fillWithImage(ccHObjectCaster::ToImage(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::LABEL_2D)) {
        fillWithLabel(ccHObjectCaster::To2DLabel(m_currentObject));
    } else if (m_currentObject->isKindOf(CV_TYPES::VIEWPORT_2D_OBJECT)) {
        fillWithViewportObject(
                ccHObjectCaster::To2DViewportObject(m_currentObject));
    } else if (m_currentObject->isKindOf(CV_TYPES::GBL_SENSOR)) {
        fillWithGBLSensor(ccHObjectCaster::ToGBLSensor(m_currentObject));
    } else if (m_currentObject->isKindOf(CV_TYPES::CAMERA_SENSOR)) {
        fillWithCameraSensor(ccHObjectCaster::ToCameraSensor(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::MATERIAL_SET)) {
        fillWithMaterialSet(static_cast<ccMaterialSet*>(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::NORMAL_INDEXES_ARRAY)) {
        fillWithCCArray(static_cast<NormsIndexesTableType*>(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::TEX_COORDS_ARRAY)) {
        fillWithCCArray(static_cast<TextureCoordsContainer*>(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::NORMALS_ARRAY)) {
        fillWithCCArray(static_cast<NormsTableType*>(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::RGB_COLOR_ARRAY)) {
        fillWithCCArray(static_cast<ColorsTableType*>(m_currentObject));
    } else if (m_currentObject->isA(CV_TYPES::TRANS_BUFFER)) {
        fillWithTransBuffer(
                static_cast<ccIndexedTransformationBuffer*>(m_currentObject));
    }

    // transformation history
    if (m_currentObject->isKindOf(CV_TYPES::POINT_CLOUD) ||
        m_currentObject->isKindOf(CV_TYPES::MESH) ||
        m_currentObject->isKindOf(CV_TYPES::FACET) ||
        isLineEntity(m_currentObject) ||
        m_currentObject->isKindOf(CV_TYPES::SENSOR)) {
        addSeparator(tr("Transformation history"));
        appendWideRow(PERSISTENT_EDITOR(OBJECT_HISTORY_MATRIX_EDITOR));

        if (m_currentObject->isGLTransEnabled()) {
            addSeparator(tr("Display transformation"));
            appendWideRow(PERSISTENT_EDITOR(OBJECT_GLTRANS_MATRIX_EDITOR));
        }
    }

    // meta-data
    fillWithMetaData(m_currentObject);

    // go back to original position
    if (scrollPos > 0)
        m_view->verticalScrollBar()->setSliderPosition(scrollPos);

    if (m_model) {
        connect(m_model, &QStandardItemModel::itemChanged, this,
                &ccPropertiesTreeDelegate::updateItem);
    }
}

void ccPropertiesTreeDelegate::appendRow(QStandardItem* leftItem,
                                         QStandardItem* rightItem,
                                         bool openPersistentEditor /*=false*/) {
    assert(leftItem && rightItem);
    assert(m_model);

    if (m_model) {
        // append row
        QList<QStandardItem*> rowItems;
        {
            rowItems.push_back(leftItem);
            rowItems.push_back(rightItem);
        }
        m_model->appendRow(rowItems);

        // the persistent editor (if any) is always the right one!
        if (openPersistentEditor)
            m_view->openPersistentEditor(
                    m_model->index(m_model->rowCount() - 1, 1));
    }
}

void ccPropertiesTreeDelegate::appendWideRow(
        QStandardItem* item, bool openPersistentEditor /*=true*/) {
    assert(item);
    assert(m_model);

    if (m_model) {
        m_model->appendRow(item);
        if (openPersistentEditor && m_view) {
            QModelIndex index = m_model->index(m_model->rowCount() - 1, 0);
            if (index.isValid()) {
                m_view->openPersistentEditor(index);
            } else {
                CVLog::Warning(
                        "[ccPropertiesTreeDelegate] Invalid index for "
                        "persistent editor");
            }
        }
    }
}

void ccPropertiesTreeDelegate::addSeparator(QString title) {
    if (m_model) {
        // DGM: we can't use the 'text' of the item as it will be displayed
        // under the associated editor (label)! So we simply use the 'accessible
        // description' field
        QStandardItem* leftItem = new QStandardItem(/*title*/);
        leftItem->setData(TREE_VIEW_HEADER);
        leftItem->setAccessibleDescription(title);
        m_model->appendRow(leftItem);
        m_view->openPersistentEditor(
                m_model->index(m_model->rowCount() - 1, 0));
    }
}

void ccPropertiesTreeDelegate::fillWithMetaData(ccObject* _obj) {
    assert(_obj && m_model);

    const QVariantMap& metaData = _obj->metaData();
    if (metaData.size() == 0) return;

    addSeparator(tr("Meta data"));

    for (QVariantMap::ConstIterator it = metaData.constBegin();
         it != metaData.constEnd(); ++it) {
        QVariant var = it.value();
        QString value;

        // Binary values (embedded images, blobs) must never be decoded as
        // text: UTF-8-decoding arbitrary bytes yields replacement glyphs
        // and control characters that look like corrupted data.
#if QT_VERSION >= QT_VERSION_CHECK(6, 0, 0)
        const bool isByteArray = (var.metaType().id() == QMetaType::QByteArray);
#else
        const bool isByteArray = (var.type() == QVariant::ByteArray);
#endif
        if (isByteArray) {
            const QByteArray bytes = var.toByteArray();
            const QImage image = QImage::fromData(bytes);
            if (!image.isNull()) {
                // Decodable image: show a thumbnail and let the user click to
                // view the full image (see onMetadataImageClicked). Also
                // collect it for one-click export from the viewer.
                m_metadataImages.append({it.key(), image});
                auto* valueItem =
                        new QStandardItem(tr("Image %1x%2 (click to view)")
                                                  .arg(image.width())
                                                  .arg(image.height()));
                valueItem->setIcon(QIcon(QPixmap::fromImage(
                        image.scaled(24, 24, Qt::KeepAspectRatio,
                                     Qt::SmoothTransformation))));
                valueItem->setData(image, METADATA_IMAGE_ROLE);
                appendRow(ITEM(it.key()), valueItem);
                continue;
            }
            value = tr("<binary data: %1 bytes>").arg(bytes.size());
        } else
#if QT_VERSION >= QT_VERSION_CHECK(6, 0, 0)
                if (var.canConvert<QString>()) {
            value = var.toString();
        } else {
            value = QString(var.metaType().name());
        }
#else
                if (var.canConvert(QVariant::String)) {
            var.convert(QVariant::String);
            value = var.toString();
        } else {
            value = QString(QVariant::typeToName(static_cast<int>(var.type())));
        }
#endif

        appendRow(ITEM(it.key()), ITEM(value));
    }
}

void ccPropertiesTreeDelegate::onMetadataImageClicked(
        const QModelIndex& index) {
    QStandardItem* item = m_model ? m_model->itemFromIndex(index) : nullptr;
    if (!item) {
        return;
    }
    const QVariant imageVar = item->data(METADATA_IMAGE_ROLE);
    if (!imageVar.canConvert<QImage>()) {
        return;
    }
    const QImage image = imageVar.value<QImage>();
    if (image.isNull()) {
        return;
    }
    // The metadata key lives in the left column of the same row.
    QString key;
    if (QStandardItem* keyItem = m_model->item(index.row(), 0)) {
        key = keyItem->text();
    }
    MetadataImageViewer viewer(
            image, key,
            [this, image, key]() {
                emit exportMetadataImageRequested(image, key);
            },
            [this]() {
                emit exportAllMetadataImagesRequested(m_metadataImages);
            },
            m_view ? m_view->window() : nullptr);
    viewer.exec();
}

void ccPropertiesTreeDelegate::fillWithViewProperties() {
    assert(m_model);

    // ParaView-style view properties section
    addSeparator(tr("View (Render View)"));

    // 1. Light Intensity - ParaView-style direct control (no checkbox)
    // ParaView uses LightIntensity property (0.0-2.0 range)
    appendRow(ITEM(tr("Light Intensity")),
              PERSISTENT_EDITOR(OBJECT_VIEW_LIGHT_KIT_INTENSITY), true);

    // 2. Opacity - moved from CV Object section (ParaView has this in View
    // properties) Show for renderable objects and folders (to control all
    // children)
    if (m_currentObject) {
        bool isRenderable = (m_currentObject->isKindOf(CV_TYPES::POINT_CLOUD) ||
                             m_currentObject->isKindOf(CV_TYPES::MESH) ||
                             m_currentObject->isKindOf(CV_TYPES::PRIMITIVE) ||
                             isLineEntity(m_currentObject) ||
                             m_currentObject->isKindOf(CV_TYPES::FACET));
        bool isFolder = isOpacityFolder(m_currentObject);

        if (isRenderable || isFolder) {
            appendRow(ITEM(tr("Opacity")), PERSISTENT_EDITOR(OBJECT_OPACITY),
                      true);
        }
    }

    // 3. Data Axes Grid - ParaView-style: checkbox with integrated Edit button
    // This shows the coordinate axes for the data bounds of the current object
    // CRITICAL: Only show axes grid for objects that have valid 3D bounding
    // boxes Objects without valid bbox: 2D labels, viewport objects, arrays,
    // material sets
    if (m_currentObject) {
        // Check if object has a valid 3D bounding box
        bool hasValidBBox = false;

        // First, check object types that definitely don't have 3D bbox
        bool is2DObject = (m_currentObject->isA(CV_TYPES::LABEL_2D) ||
                           m_currentObject->isA(CV_TYPES::VIEWPORT_2D_OBJECT) ||
                           m_currentObject->isA(CV_TYPES::VIEWPORT_2D_LABEL));
        bool isImage = m_currentObject->isKindOf(CV_TYPES::IMAGE);
        bool isLineLike = isLineEntity(m_currentObject);
        bool isArray = (m_currentObject->isA(CV_TYPES::NORMAL_INDEXES_ARRAY) ||
                        m_currentObject->isA(CV_TYPES::TEX_COORDS_ARRAY) ||
                        m_currentObject->isA(CV_TYPES::NORMALS_ARRAY) ||
                        m_currentObject->isA(CV_TYPES::RGB_COLOR_ARRAY));
        bool isMaterialSet = m_currentObject->isA(CV_TYPES::MATERIAL_SET);

        if (!is2DObject && !isImage && !isArray && !isMaterialSet) {
            // For other objects, check if they have a valid recursive bounding
            // box
            ccBBox bbox = m_currentObject->getBB_recursive();
            hasValidBBox = bbox.isValid();
        }

        if (isLineLike) {
            if (m_currentObject->isKindOf(CV_TYPES::POLY_LINE)) {
                ccPolyline* polyline =
                        ccHObjectCaster::ToPolyline(m_currentObject);
                if (polyline &&
                    (polyline->size() <= 1 || polyline->is2DMode())) {
                    hasValidBBox = false;
                }
            } else if (m_currentObject->isKindOf(CV_TYPES::LINESET)) {
                cloudViewer::geometry::LineSet* lineSet =
                        ccHObjectCaster::ToLineSet(m_currentObject);
                if (lineSet && (!lineSet->HasLines() || lineSet->is2DMode())) {
                    hasValidBBox = false;
                }
            } else {
                hasValidBBox = false;
            }
        }

        if (hasValidBBox) {
            // Get current visibility from backend
            QString viewID = m_currentObject->getViewId();
            AxesGridProperties props;
            if (auto* view = ecvViewManager::instance().getEffectiveView()) {
                view->getDataAxesGridProperties(viewID, props);
            }

            // ParaView-style: Checkbox and Edit button in same row (like
            // Opacity's slider+spinbox) We create a custom editor that combines
            // checkbox + button using PERSISTENT_EDITOR
            appendRow(ITEM(tr("Show Axes Grid")),
                      PERSISTENT_EDITOR(OBJECT_VIEW_DATA_AXES_GRID_VISIBLE),
                      true);
        }
    }
}

void ccPropertiesTreeDelegate::fillWithPerViewProperties() {
    // ParaView UX: no separate "per-view override" section.
    // The main property controls (opacity, normals, etc.) implicitly
    // read/write the active view's ecvViewRepresentation. This method
    // is kept as a no-op for backward compatibility.
}

// Note: fillWithSelectionProperties, setSelectionToolsActive, and
// showSelectionPropertiesOnly have been removed. Selection properties are now
// displayed in the standalone cvFindDataDockWidget, which is decoupled from
// the properties tree and selection tool state (following ParaView design).

void ccPropertiesTreeDelegate::clearModel() {
    if (!m_model) return;

    unbind();
    m_model->removeRows(0, m_model->rowCount());
    m_currentObject = nullptr;
}

void ccPropertiesTreeDelegate::fillWithHObject(ccHObject* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("CV Object"));

    // name
    appendRow(ITEM(tr("Name")),
              ITEM(_obj->getName(), Qt::ItemIsEditable, OBJECT_NAME));

    // visibility
    if (!_obj->isVisibilityLocked())
        appendRow(ITEM(tr("Visible")),
                  CHECKABLE_ITEM(_obj->isVisible(), OBJECT_VISIBILITY));

    // normals — per-view: read from active view's representation if present
    if (_obj->hasNormals()) {
        bool normShown = _obj->normalsShown();
        auto* nView = ecvViewManager::instance().getEffectiveView();
        if (nView) {
            auto* nRep = ecvRepresentationManager::instance().getRepresentation(
                    _obj, nView);
            if (nRep && nRep->properties().showNormals.has_value()) {
                normShown = nRep->effectiveShowNormals();
            }
        }
        appendRow(ITEM(tr("Normals")),
                  CHECKABLE_ITEM(normShown, OBJECT_NORMALS_SHOWN));
    }

    // name in 3D — not applicable to IMAGE (pure 2D overlay, matching
    // CloudCompare which does not expose this property for ccImage)
    if (!_obj->isA(CV_TYPES::IMAGE)) {
        appendRow(ITEM(tr("Show name (in 3D)")),
                  CHECKABLE_ITEM(_obj->nameShownIn3D(), OBJECT_NAME_IN_3D));
    }

    // color source
    if (_obj->hasColors() || _obj->hasScalarFields())
        appendRow(ITEM(tr("Colors")), PERSISTENT_EDITOR(OBJECT_COLOR_SOURCE),
                  true);

    // Bounding-box
    {
        ccBBox box;
        bool fitBBox = false;
        if (_obj->getSelectionBehavior() == ccHObject::SELECTION_FIT_BBOX) {
            ccGLMatrix trans;
            box = _obj->getOwnFitBB(trans);
            box += trans.getTranslationAsVec3D();
            fitBBox = true;
        } else {
            box = _obj->getBB_recursive();
        }

        if (box.isValid()) {
            // Box dimensions
            CCVector3 bboxDiag = box.getDiagVec();
            appendRow(ITEM(fitBBox ? tr("Local box dimensions")
                                   : tr("Box dimensions")),
                      ITEM(QString("X: %0\nY: %1\nZ: %2")
                                   .arg(bboxDiag.x)
                                   .arg(bboxDiag.y)
                                   .arg(bboxDiag.z)));

            // Box center
            CCVector3 bboxCenter = box.getCenter();

            ccShiftedObject* shiftedObj = ccHObjectCaster::ToShifted(_obj);

            // local bounding box center
            appendRow(ITEM(shiftedObj ? tr("Shifted box center")
                                      : tr("Box center")),
                      ITEM(QStringLiteral("X: %0\nY: %1\nZ: %2")
                                   .arg(bboxCenter.x)
                                   .arg(bboxCenter.y)
                                   .arg(bboxCenter.z)));

            if (shiftedObj) {
                CCVector3d globalBBoxCenter =
                        shiftedObj->toGlobal3d(bboxCenter);

                // global bounding box center
                appendRow(ITEM(tr("Global box center")),
                          ITEM(QStringLiteral("X: %0\nY: %1\nZ: %2")
                                       .arg(globalBBoxCenter.x, 0, 'f')
                                       .arg(globalBBoxCenter.y, 0, 'f')
                                       .arg(globalBBoxCenter.z, 0, 'f')));
            }
        }
    }

    // infos (unique ID, children) //DGM: on the same line so as to gain space
    appendRow(ITEM(tr("Info")), ITEM(tr("Object ID: %1 - Children: %2")
                                             .arg(_obj->getUniqueID())
                                             .arg(_obj->getChildrenNumber())));

    // Note: Opacity has been moved to View (Render View) section
    // following ParaView's property panel layout

    // display window
    if (!_obj->isLocked())
        appendRow(ITEM(tr("Current Display")),
                  PERSISTENT_EDITOR(OBJECT_CURRENT_DISPLAY), true);
}

void ccPropertiesTreeDelegate::fillWithShifted(ccShiftedObject* _obj) {
    assert(_obj && m_model);

    // global shift & scale
    const CCVector3d& shift = _obj->getGlobalShift();
    appendRow(ITEM(tr("Global shift")), ITEM(QString("(%1;%2;%3)")
                                                     .arg(shift.x, 0, 'f', 2)
                                                     .arg(shift.y, 0, 'f', 2)
                                                     .arg(shift.z, 0, 'f', 2)));

    double scale = _obj->getGlobalScale();
    appendRow(ITEM(tr("Global scale")),
              ITEM(QString("%1").arg(scale, 0, 'f', 6)));
}

void ccPropertiesTreeDelegate::fillWithCoordinateSystem(
        const ccCoordinateSystem* _obj) {
    assert(_obj && m_model);
    if (!_obj || !m_model) {
        return;
    }

    CCVector3 origin = _obj->getOrigin();
    addSeparator(tr("Coordinate System"));
    appendRow(ITEM(tr("Origin")), ITEM(QStringLiteral("X: %0\nY: %1\nZ: %2")
                                               .arg(origin.x)
                                               .arg(origin.y)
                                               .arg(origin.z)));
    appendRow(ITEM(tr("Planes Visible")),
              CHECKABLE_ITEM(_obj->axisPlanesAreShown(),
                             OBJECT_COORDINATE_SYSTEM_DISP_PLANES));
    appendRow(
            ITEM(tr("Planes Stippled")),
            CHECKABLE_ITEM(static_cast<const ccMesh*>(_obj)->stipplingEnabled(),
                           OBJECT_MESH_STIPPLING));
    appendRow(ITEM(tr("Axis Lines Visible")),
              CHECKABLE_ITEM(_obj->axisLinesAreShown(),
                             OBJECT_COORDINATE_SYSTEM_DISP_AXES));
    appendRow(ITEM(tr("Axis width")),
              PERSISTENT_EDITOR(OBJECT_COORDINATE_SYSTEM_AXES_WIDTH), true);
    appendRow(ITEM(tr("Display scale")),
              PERSISTENT_EDITOR(OBJECT_COORDINATE_SYSTEM_DISP_SCALE), true);
}

void ccPropertiesTreeDelegate::fillWithPointCloud(ccGenericPointCloud* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Cloud"));

    // number of points
    appendRow(ITEM(tr("Points")),
              ITEM(QLocale(QLocale::English).toString(_obj->size())));

    // global shift & scale
    fillWithShifted(_obj);

    // custom point size
    appendRow(ITEM(tr("Point size")),
              PERSISTENT_EDITOR(OBJECT_CLOUD_POINT_SIZE), true);

    // Point Gaussian (splat) rendering
    appendRow(ITEM(tr("Point Gaussian")),
              CHECKABLE_ITEM(_obj->pointGaussianEnabled(),
                             OBJECT_CLOUD_POINT_GAUSSIAN));
    appendRow(ITEM(tr("  Shader Preset")),
              PERSISTENT_EDITOR(OBJECT_CLOUD_POINT_GAUSSIAN_PRESET), true);
    appendRow(ITEM(tr("  Gaussian Radius")),
              PERSISTENT_EDITOR(OBJECT_CLOUD_POINT_GAUSSIAN_RADIUS), true);
    appendRow(ITEM(tr("  Emissive")),
              CHECKABLE_ITEM(_obj->pointGaussianEmissive(),
                             OBJECT_CLOUD_POINT_GAUSSIAN_EMISSIVE));
    setPointGaussianSubPropsEnabled(_obj->pointGaussianEnabled());

    // scalar field
    // Selection-chain probe: the scalar-field section (histogram over all
    // scalar values) is the dominant suspect of the fillModel cost on
    // massive clouds.
    QElapsedTimer sfSectionTimer;
    sfSectionTimer.start();
    fillSFWithPointCloud(_obj);
    if (sfSectionTimer.elapsed() > 20) {
        CVLog::Print(
                "[selection] fillSFWithPointCloud took %lld ms (%llu values)",
                static_cast<long long>(sfSectionTimer.elapsed()),
                static_cast<unsigned long long>(_obj->size()));
    }

    // scan grid structure(s), waveform, etc.
    if (_obj->isA(CV_TYPES::POINT_CLOUD)) {
        ccPointCloud* cloud = static_cast<ccPointCloud*>(_obj);

        // scan grid(s)
        size_t gridCount = cloud->gridCount();
        if (gridCount != 0) {
            if (gridCount != 1)
                addSeparator(tr("Scan grids"));
            else
                addSeparator(tr("Scan grid"));

            for (size_t i = 0; i < gridCount; ++i) {
                // grid size + valid point count
                ccPointCloud::Grid::Shared grid = cloud->grid(i);
                appendRow(
                        ITEM(tr("Scan #%1").arg(i + 1)),
                        ITEM(tr("%1 x %2 (%3 points)")
                                     .arg(grid->w)
                                     .arg(grid->h)
                                     .arg(QLocale(QLocale::English)
                                                  .toString(
                                                          grid->validCount))));
            }
        }

        // waveform
        if (cloud->hasFWF()) {
            addSeparator(tr("Waveform"));
            appendRow(ITEM(tr("Waves")),
                      ITEM(QString::number(
                              cloud->waveforms()
                                      .size())));  // DGM: in fact some of them
                                                   // might be null/invalid!
            appendRow(ITEM(tr("Descriptors")),
                      ITEM(QString::number(cloud->fwfDescriptors().size())));

            double dataSize_mb =
                    (cloud->fwfData() ? cloud->fwfData()->size() : 0) /
                    static_cast<double>(1 << 20);
            appendRow(ITEM(tr("Data size")),
                      ITEM(QString("%1 Mb").arg(dataSize_mb, 0, 'f', 2)));
        }
    }
}

void ccPropertiesTreeDelegate::fillSFWithPointCloud(ccGenericPointCloud* _obj) {
    assert(m_model);

    // for "real" point clouds only
    ccPointCloud* cloud = ccHObjectCaster::ToPointCloud(_obj);
    if (!cloud) return;

    // Scalar fields
    unsigned sfCount = cloud->getNumberOfScalarFields();
    if (sfCount != 0) {
        addSeparator(sfCount > 1 ? tr("Scalar Fields") : tr("Scalar Field"));

        // fields number
        appendRow(ITEM(tr("Count")), ITEM(QString::number(sfCount)));

        // fields list combo
        appendRow(ITEM(tr("Active")),
                  PERSISTENT_EDITOR(OBJECT_CURRENT_SCALAR_FIELD), true);

        // no need to go any further if no SF is currently active
        cloudViewer::ScalarField* sf = cloud->getCurrentDisplayedScalarField();
        if (sf) {
            addSeparator(tr("Color Scale"));

            // color scale selection combo box
            appendRow(ITEM(tr("Current")),
                      PERSISTENT_EDITOR(OBJECT_CURRENT_COLOR_RAMP), true);

            // color scale steps
            appendRow(ITEM(tr("Steps")),
                      PERSISTENT_EDITOR(OBJECT_COLOR_RAMP_STEPS), true);

            // scale visible?
            appendRow(ITEM(tr("Visible")),
                      CHECKABLE_ITEM(cloud->sfColorScaleShown(),
                                     OBJECT_SF_SHOW_SCALE));

            addSeparator(tr("SF display params"));

            // SF edit dialog (warning: 2 columns)
            appendWideRow(PERSISTENT_EDITOR(OBJECT_CLOUD_SF_EDITOR));
        }
    }
}

void ccPropertiesTreeDelegate::fillWithPrimitive(ccGenericPrimitive* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Primitive"));

    // type
    appendRow(ITEM(tr("Type")), ITEM(_obj->getTypeName()));

    // drawing steps
    if (_obj->hasDrawingPrecision()) {
        appendRow(ITEM(tr("Drawing precision")),
                  PERSISTENT_EDITOR(OBJECT_PRIMITIVE_PRECISION), true);
    }

    if (_obj->isA(CV_TYPES::SPHERE)) {
        appendRow(ITEM(tr("Radius")), PERSISTENT_EDITOR(OBJECT_SPHERE_RADIUS),
                  true);
    } else if (_obj->isKindOf(CV_TYPES::CONE))  // cylinders are also cones!
    {
        appendRow(ITEM(tr("Height")), PERSISTENT_EDITOR(OBJECT_CONE_HEIGHT),
                  true);
        if (_obj->isA(CV_TYPES::CYLINDER)) {
            appendRow(ITEM(tr("Radius")),
                      PERSISTENT_EDITOR(OBJECT_CONE_BOTTOM_RADIUS), true);
        } else {
            appendRow(ITEM(tr("Bottom radius")),
                      PERSISTENT_EDITOR(OBJECT_CONE_BOTTOM_RADIUS), true);
            appendRow(ITEM(tr("Top radius")),
                      PERSISTENT_EDITOR(OBJECT_CONE_TOP_RADIUS), true);
        }
    } else if (_obj->isKindOf(CV_TYPES::PLANE)) {
        // planar entity commons
        fillWithPlanarEntity(static_cast<ccPlane*>(_obj));
    } else if (_obj->isA(CV_TYPES::DISC)) {
        appendRow(ITEM(tr("Radius")), PERSISTENT_EDITOR(OBJECT_DISC_RADIUS),
                  true);
    }
}

void ccPropertiesTreeDelegate::fillWithFacet(ccFacet* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Facet"));

    // planar entity commons
    fillWithPlanarEntity(_obj);

    // surface
    appendRow(ITEM(tr("Surface")),
              ITEM(QLocale(QLocale::English).toString(_obj->getSurface())));

    // RMS
    appendRow(ITEM(tr("RMS")),
              ITEM(QLocale(QLocale::English).toString(_obj->getRMS())));

    // center
    appendRow(ITEM(tr("Center")), ITEM(QString("(%1 ; %2 ; %3)")
                                               .arg(_obj->getCenter().x)
                                               .arg(_obj->getCenter().y)
                                               .arg(_obj->getCenter().z)));

    // contour visibility
    if (_obj->getContour())
        appendRow(ITEM(tr("Show contour")),
                  CHECKABLE_ITEM(_obj->getContour()->isVisible(),
                                 OBJECT_FACET_CONTOUR));

    // polygon visibility
    if (_obj->getPolygon())
        appendRow(ITEM(tr("Show polygon")),
                  CHECKABLE_ITEM(_obj->getPolygon()->isVisible(),
                                 OBJECT_FACET_MESH));
}

void ccPropertiesTreeDelegate::fillWithPlanarEntity(
        ccPlanarEntityInterface* _obj) {
    // normal
    CCVector3 N = _obj->getNormal();
    appendRow(ITEM(tr("Normal")),
              ITEM(QString("(%1 ; %2 ; %3)").arg(N.x).arg(N.y).arg(N.z)));

    // Dip & Dip direction (in degrees)
    PointCoordinateType dip_deg, dipDir_deg;
    ccNormalVectors::ConvertNormalToDipAndDipDir(N, dip_deg, dipDir_deg);
    appendRow(ITEM(tr("Dip / Dip dir.")),
              ITEM(QString("(%1 ; %2) deg.")
                           .arg(static_cast<int>(dip_deg))
                           .arg(static_cast<int>(dipDir_deg))));

    // normal vector visibility
    appendRow(ITEM(tr("Show normal vector")),
              CHECKABLE_ITEM(_obj->normalVectorIsShown(),
                             OBJECT_PLANE_NORMAL_VECTOR));
}

void ccPropertiesTreeDelegate::fillWithMesh(ccGenericMesh* _obj) {
    assert(_obj && m_model);

    bool isSubMesh = _obj->isA(CV_TYPES::SUB_MESH);

    // Display-state probe (ACV_DIAGNOSTICS=1): settles which consumer
    // owns each mesh appearance state (wire/points/normals/stipple/gaussian)
    // after load and edits. Off by default — fillModel runs per selection.
    if (CVLog::diagnosticsEnabled()) {
        CVLog::Print(
                "[mesh-state] '%s' wire=%d points=%d hasNormals=%d "
                "normalsShown=%d "
                "stipple=%d gaussian=%d materials=%d tex=%d",
                _obj->getName().toLatin1().constData(),
                _obj->isShownAsWire() ? 1 : 0, _obj->isShownAsPoints() ? 1 : 0,
                _obj->hasNormals() ? 1 : 0, _obj->normalsShown() ? 1 : 0,
                _obj->stipplingEnabled() ? 1 : 0,
                _obj->pointGaussianEnabled() ? 1 : 0,
                _obj->hasMaterials() && _obj->materialsShown() ? 1 : 0,
                _obj->hasTextures() && _obj->materialsShown() ? 1 : 0);
    }

    addSeparator(isSubMesh ? tr("Sub-mesh") : tr("Mesh"));

    // number of facets
    appendRow(ITEM(tr("Faces")),
              ITEM(QLocale(QLocale::English).toString(_obj->size())));

    // wireframe
    appendRow(ITEM(tr("Wireframe")),
              CHECKABLE_ITEM(_obj->isShownAsWire(), OBJECT_MESH_WIRE));

    // Pointsframe
    appendRow(ITEM(tr("Pointsframe")),
              CHECKABLE_ITEM(_obj->isShownAsPoints(), OBJECT_MESH_POINTS));

    // stippling (ccMesh only)
    // if (_obj->isA(CV_TYPES::MESH)) //DGM: can't remember why?
    appendRow(ITEM(tr("Stippling")),
              CHECKABLE_ITEM(static_cast<ccMesh*>(_obj)->stipplingEnabled(),
                             OBJECT_MESH_STIPPLING));

    // Point Gaussian (splat) rendering
    appendRow(ITEM(tr("Point Gaussian")),
              CHECKABLE_ITEM(_obj->pointGaussianEnabled(),
                             OBJECT_CLOUD_POINT_GAUSSIAN));
    appendRow(ITEM(tr("  Shader Preset")),
              PERSISTENT_EDITOR(OBJECT_CLOUD_POINT_GAUSSIAN_PRESET), true);
    appendRow(ITEM(tr("  Gaussian Radius")),
              PERSISTENT_EDITOR(OBJECT_CLOUD_POINT_GAUSSIAN_RADIUS), true);
    appendRow(ITEM(tr("  Emissive")),
              CHECKABLE_ITEM(_obj->pointGaussianEmissive(),
                             OBJECT_CLOUD_POINT_GAUSSIAN_EMISSIVE));
    setPointGaussianSubPropsEnabled(_obj->pointGaussianEnabled());

    // material/texture
    if (_obj->hasMaterials()) {
        appendRow(ITEM(tr("Materials/textures")),
                  CHECKABLE_ITEM(_obj->materialsShown(), OBJECT_MATERIALS));
        // texture file selection combo box
        appendRow(ITEM(tr("Texturefile")),
                  PERSISTENT_EDITOR(OBJECT_MESH_TEXTUREFILE), true);
    }

    // we also integrate vertices SF into mesh properties
    ccGenericPointCloud* vertices = _obj->getAssociatedCloud();
    if (vertices && (!vertices->isLocked() || _obj->isAncestorOf(vertices)))
        fillSFWithPointCloud(vertices);

    // global shift & scale
    fillWithShifted(_obj);
}

void ccPropertiesTreeDelegate::fillWithPolyline(ccPolyline* _obj) {
    assert(_obj && m_model);
    if (!_obj || !m_model) {
        return;
    }

    if (_obj->isA(CV_TYPES::CIRCLE)) {
        addSeparator(tr("Circle"));

        appendRow(ITEM(tr("Drawing precision")),
                  PERSISTENT_EDITOR(OBJECT_CIRCLE_RESOLUTION), true);

        appendRow(ITEM(tr("Radius")), PERSISTENT_EDITOR(OBJECT_CIRCLE_RADIUS),
                  true);
    }

    addSeparator(tr("Polyline"));

    // number of vertices
    appendRow(ITEM(tr("Vertices")),
              ITEM(QLocale(QLocale::English).toString(_obj->size())));

    // polyline length
    appendRow(ITEM(tr("Length")),
              ITEM(QLocale(QLocale::English).toString(_obj->computeLength())));

    // custom line width
    appendRow(ITEM(tr("Line width")), PERSISTENT_EDITOR(OBJECT_POLYLINE_WIDTH),
              true);

    // global shift & scale
    fillWithShifted(_obj);
}

void ccPropertiesTreeDelegate::fillWithLineSet(
        cloudViewer::geometry::LineSet* _obj) {
    assert(_obj && m_model);
    if (!_obj || !m_model) {
        return;
    }

    addSeparator(tr("Line set"));

    appendRow(ITEM(tr("Points")),
              ITEM(QLocale(QLocale::English)
                           .toString(static_cast<qulonglong>(
                                   _obj->points_.size()))));

    appendRow(ITEM(tr("Segments")),
              ITEM(QLocale(QLocale::English).toString(_obj->segmentCount())));

    appendRow(ITEM(tr("Length")),
              ITEM(QLocale(QLocale::English).toString(_obj->computeLength())));

    appendRow(ITEM(tr("Line width")), PERSISTENT_EDITOR(OBJECT_POLYLINE_WIDTH),
              true);

    fillWithShifted(_obj);
}

void ccPropertiesTreeDelegate::fillWithPointOctree(ccOctree* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Octree"));

    // display mode
    appendRow(ITEM(tr("Display mode")), PERSISTENT_EDITOR(OBJECT_OCTREE_TYPE),
              true);

    // level
    appendRow(ITEM(tr("Display level")), PERSISTENT_EDITOR(OBJECT_OCTREE_LEVEL),
              true);

    addSeparator(tr("Current level"));

    // current display level
    int level = _obj->getDisplayedLevel();
    assert(level > 0 && level <= ccOctree::MAX_OCTREE_LEVEL);

    // cell size
    PointCoordinateType cellSize =
            _obj->getCellSize(static_cast<unsigned char>(level));
    appendRow(ITEM(tr("Cell size")), ITEM(QString::number(cellSize)));

    // cell count
    unsigned cellCount = _obj->getCellNumber(static_cast<unsigned char>(level));
    appendRow(ITEM(tr("Cell count")),
              ITEM(QLocale(QLocale::English).toString(cellCount)));

    // total volume of filled cells
    appendRow(ITEM(tr("Filled volume")),
              ITEM(QString::number((double)cellCount *
                                   pow((double)cellSize, 3.0))));
}

void ccPropertiesTreeDelegate::fillWithPointKdTree(ccKdTree* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Kd-tree"));

    // max error
    appendRow(ITEM(tr("Max Error")),
              ITEM(QString::number(_obj->getMaxError())));
    // max error measure
    {
        QString errorMeasure;
        switch (_obj->getMaxErrorType()) {
            case cloudViewer::DistanceComputationTools::RMS:
                errorMeasure = tr("RMS");
                break;
            case cloudViewer::DistanceComputationTools::MAX_DIST_68_PERCENT:
                errorMeasure = tr("Max dist @ 68%");
                break;
            case cloudViewer::DistanceComputationTools::MAX_DIST_95_PERCENT:
                errorMeasure = tr("Max dist @ 95%");
                break;
            case cloudViewer::DistanceComputationTools::MAX_DIST_99_PERCENT:
                errorMeasure = tr("Max dist @ 99%");
                break;
            case cloudViewer::DistanceComputationTools::MAX_DIST:
                errorMeasure = tr("Max distance");
                break;
            default:
                assert(false);
                errorMeasure = tr("unknown");
                break;
        }
        appendRow(ITEM(tr("Error measure")), ITEM(errorMeasure));
    }
}

void ccPropertiesTreeDelegate::fillWithImage(ccImage* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Image"));

    // image width
    appendRow(ITEM(tr("Width")), ITEM(QString::number(_obj->getW())));

    // image height
    appendRow(ITEM(tr("Height")), ITEM(QString::number(_obj->getH())));

    // transparency
    appendRow(ITEM(tr("Alpha")), PERSISTENT_EDITOR(OBJECT_IMAGE_ALPHA), true);

    if (_obj->getAssociatedSensor()) {
        addSeparator(tr("Sensor"));
        //"Set Viewport" button (shortcut to associated sensor)
        appendRow(ITEM(tr("Apply Viewport")),
                  PERSISTENT_EDITOR(OBJECT_APPLY_IMAGE_VIEWPORT), true);
    }
}

void ccPropertiesTreeDelegate::fillWithLabel(cc2DLabel* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Label"));

    // Body
    QStringList body =
            _obj->getLabelContent(ecvGui::Parameters().displayedNumPrecision);
    appendRow(ITEM(tr("Body")), ITEM(body.join("\n")));

    // Show label in 2D
    appendRow(ITEM(tr("Show 2D label")),
              CHECKABLE_ITEM(_obj->isDisplayedIn2D(), OBJECT_LABEL_DISP_2D));

    // Show label in 3D
    appendRow(ITEM(tr("Show legend(s)")),
              CHECKABLE_ITEM(_obj->isPointLegendDisplayed(),
                             OBJECT_LABEL_POINT_LEGEND));
}

void ccPropertiesTreeDelegate::fillWithViewportObject(
        cc2DViewportObject* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Viewport"));

    // Name
    appendRow(ITEM(tr("Name")),
              ITEM(_obj->getName().isEmpty() ? tr("undefined")
                                             : _obj->getName()));

    //"Apply Viewport" button
    appendRow(ITEM(tr("Apply viewport")),
              PERSISTENT_EDITOR(OBJECT_APPLY_LABEL_VIEWPORT), true);

    //"Update Viewport" button
    appendRow(ITEM(tr("Update viewport")),
              PERSISTENT_EDITOR(OBJECT_UPDATE_LABEL_VIEWPORT), true);
}

void ccPropertiesTreeDelegate::fillWithTransBuffer(
        ccIndexedTransformationBuffer* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Trans. buffer"));

    // Associated positions
    appendRow(ITEM(tr("Count")), ITEM(QString::number(_obj->size())));

    // Show path as polyline
    appendRow(ITEM(tr("Show path")),
              CHECKABLE_ITEM(_obj->isPathShonwAsPolyline(),
                             OBJECT_SHOW_TRANS_BUFFER_PATH));

    // Show trihedrons
    appendRow(ITEM(tr("Show trihedrons")),
              CHECKABLE_ITEM(_obj->triherdonsShown(),
                             OBJECT_SHOW_TRANS_BUFFER_TRIHDERONS));

    // Trihedrons scale
    appendRow(ITEM(tr("Scale")),
              PERSISTENT_EDITOR(OBJECT_TRANS_BUFFER_TRIHDERONS_SCALE), true);
}

void ccPropertiesTreeDelegate::fillWithSensor(ccSensor* _obj) {
    assert(_obj && m_model);

    // Sensor drawing scale
    appendRow(ITEM(tr("Drawing scale")),
              PERSISTENT_EDITOR(OBJECT_SENSOR_DISPLAY_SCALE), true);

    //"Apply Viewport" button
    appendRow(ITEM(tr("Apply Viewport")),
              PERSISTENT_EDITOR(OBJECT_APPLY_SENSOR_VIEWPORT), true);

    // sensor aboslute orientation
    addSeparator(tr("Position/Orientation"));
    appendWideRow(PERSISTENT_EDITOR(OBJECT_SENSOR_MATRIX_EDITOR));

    // Associated positions
    addSeparator(tr("Associated positions"));

    // number of positions
    appendRow(
            ITEM(tr("Count")),
            ITEM(QString::number(
                    _obj->getPositions() ? _obj->getPositions()->size() : 0)));

    double minIndex, maxIndex;
    _obj->getIndexBounds(minIndex, maxIndex);
    if (minIndex != maxIndex) {
        // Index span
        appendRow(ITEM(tr("Indexes")),
                  ITEM(QString("%1 - %2").arg(minIndex).arg(maxIndex)));

        // Current index
        appendRow(ITEM(tr("Active index")),
                  PERSISTENT_EDITOR(OBJECT_SENSOR_INDEX), true);
    }
}

void ccPropertiesTreeDelegate::fillWithGBLSensor(ccGBLSensor* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("TLS/GBL Sensor"));

    // Uncertainty
    appendRow(ITEM(tr("Uncertainty")),
              PERSISTENT_EDITOR(OBJECT_SENSOR_UNCERTAINTY), true);

    // angles
    addSeparator(tr("Angular viewport (degrees)"));
    {
        // Angular range (yaw)
        PointCoordinateType yawMin = _obj->getMinYaw();
        PointCoordinateType yawMax = _obj->getMaxYaw();
        appendRow(ITEM(tr("Yaw span")),
                  ITEM(QString("[%1 ; %2]")
                               .arg(cloudViewer::RadiansToDegrees(yawMin), 0,
                                    'f', 2)
                               .arg(cloudViewer::RadiansToDegrees(yawMax), 0,
                                    'f', 2)));

        // Angular steps (yaw)
        PointCoordinateType yawStep = _obj->getYawStep();
        appendRow(ITEM(tr("Yaw step")),
                  ITEM(QString("%1").arg(cloudViewer::RadiansToDegrees(yawStep),
                                         0, 'f', 4)));

        // Angular range (pitch)
        PointCoordinateType pitchMin = _obj->getMinPitch();
        PointCoordinateType pitchMax = _obj->getMaxPitch();
        appendRow(ITEM(tr("Pitch span")),
                  ITEM(QString("[%1 ; %2]")
                               .arg(cloudViewer::RadiansToDegrees(pitchMin), 0,
                                    'f', 2)
                               .arg(cloudViewer::RadiansToDegrees(pitchMax), 0,
                                    'f', 2)));

        // Angular steps (pitch)
        PointCoordinateType pitchStep = _obj->getPitchStep();
        appendRow(
                ITEM(tr("Pitch step")),
                ITEM(QString("%1").arg(cloudViewer::RadiansToDegrees(pitchStep),
                                       0, 'f', 4)));
    }

    // Positions
    fillWithSensor(_obj);
}

void ccPropertiesTreeDelegate::fillWithCameraSensor(ccCameraSensor* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Camera Sensor"));

    const ccCameraSensor::IntrinsicParameters& params =
            _obj->getIntrinsicParameters();

    // Focal
    appendRow(ITEM(tr("Vert. focal")),
              ITEM(QString::number(params.vertFocal_pix) + tr(" pix.")));

    // Array size
    appendRow(ITEM(tr("Array size")), ITEM(QString("%1 x %2")
                                                   .arg(params.arrayWidth)
                                                   .arg(params.arrayHeight)));

    // Principal point
    appendRow(ITEM(tr("Principal point")),
              ITEM(QString("(%1 ; %2)")
                           .arg(params.principal_point[0])
                           .arg(params.principal_point[1])));

    // Pixel size
    if (params.pixelSize_mm[0] != 0 || params.pixelSize_mm[1] != 0) {
        appendRow(ITEM(tr("Pixel size")),
                  ITEM(QString("%1 x %2")
                               .arg(params.pixelSize_mm[0])
                               .arg(params.pixelSize_mm[1])));
    }

    // Field of view
    appendRow(ITEM(tr("Field of view")),
              ITEM(QString::number(
                           cloudViewer::RadiansToDegrees(params.vFOV_rad)) +
                   tr(" deg.")));

    // Skewness
    appendRow(ITEM(tr("Skew")), ITEM(QString::number(params.skew)));

    addSeparator(tr("Frustum display"));

    // Draw frustum
    appendRow(
            ITEM(tr("Show lines")),
            CHECKABLE_ITEM(_obj->frustumIsDrawn(), OBJECT_SENSOR_DRAW_FRUSTUM));
    appendRow(ITEM(tr("Show side planes")),
              CHECKABLE_ITEM(_obj->frustumPlanesAreDrawn(),
                             OBJECT_SENSOR_DRAW_FRUSTUM_PLANES));

    // Positions
    fillWithSensor(_obj);
}

void ccPropertiesTreeDelegate::fillWithMaterialSet(ccMaterialSet* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Material set"));

    // Count
    appendRow(ITEM(tr("Count")), ITEM(QString::number(_obj->size())));

    // ccMaterialSet objects are 'shareable'
    fillWithShareable(_obj);
}

void ccPropertiesTreeDelegate::fillWithShareable(CCShareable* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Array"));

    // Link count
    unsigned linkCount =
            _obj->getLinkCount();  // if we display it, it means it is a member
                                   // of the DB --> i.e. link is already >1
    appendRow(
            ITEM(tr("Shared")),
            ITEM(linkCount < 3 ? tr("No") : tr("Yes (%1)").arg(linkCount - 1)));
}

template <class Type, int N, class ComponentType>
void ccPropertiesTreeDelegate::fillWithCCArray(
        ccArray<Type, N, ComponentType>* _obj) {
    assert(_obj && m_model);

    addSeparator(tr("Array"));

    // Name
    appendRow(ITEM(tr("Name")),
              ITEM(_obj->getName().isEmpty() ? tr("undefined")
                                             : _obj->getName()));

    // Count
    appendRow(ITEM(tr("Elements")),
              ITEM(QLocale(QLocale::English)
                           .toString(static_cast<qulonglong>(_obj->size()))));

    // Capacity
    appendRow(
            ITEM(tr("Capacity")),
            ITEM(QLocale(QLocale::English)
                         .toString(static_cast<qulonglong>(_obj->capacity()))));

    // Memory
    appendRow(
            ITEM(tr("Memory")),
            ITEM(QString("%1 Mb").arg(
                    (_obj->capacity() * sizeof(Type)) / 1048576.0, 0, 'f', 2)));

    // ccArray objects are 'Shareable'
    fillWithShareable(_obj);
}

bool ccPropertiesTreeDelegate::isWideEditor(int itemData) const {
    switch (itemData) {
        case OBJECT_CLOUD_SF_EDITOR:
        case OBJECT_SENSOR_MATRIX_EDITOR:
        case OBJECT_HISTORY_MATRIX_EDITOR:
        case OBJECT_GLTRANS_MATRIX_EDITOR:
        // Note: OBJECT_SELECTION_PROPERTIES removed - selection properties
        // are now in standalone cvFindDataDockWidget
        case TREE_VIEW_HEADER:
            return true;
        default:
            break;
    }

    return false;
}

QWidget* ccPropertiesTreeDelegate::createEditor(
        QWidget* parent,
        const QStyleOptionViewItem& option,
        const QModelIndex& index) const {
    if (!m_model) return nullptr;

    QStandardItem* item = m_model->itemFromIndex(index);

    if (!item || !item->data().isValid()) return nullptr;

    int itemData = item->data().toInt();

    // All editors require a current object
    if (!m_currentObject) {
        return nullptr;
    }
    if (item->column() == 0 && !isWideEditor(itemData)) {
        // on the first column, only editors spanning on 2 columns are allowed
        return nullptr;
    }

    QWidget* outputWidget = nullptr;

    switch (itemData) {
        case OBJECT_CURRENT_DISPLAY: {
            QComboBox* comboBox = new QComboBox(parent);
            comboBox->addItem(tr("None"), -1);
            const auto& views = ecvViewManager::instance().getAllViews();
            for (auto* view : views) {
                if (view && !view->isComparativeSubView()) {
                    comboBox->addItem(view->getTitle(), view->getUniqueID());
                }
            }
            connect(comboBox,
                    QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                    &ccPropertiesTreeDelegate::objectDisplayIndexChanged);
            outputWidget = comboBox;
        } break;
        case OBJECT_CURRENT_SCALAR_FIELD: {
            ccPointCloud* cloud =
                    ccHObjectCaster::ToPointCloud(m_currentObject);
            assert(cloud);

            QComboBox* comboBox = new QComboBox(parent);

            comboBox->addItem(tr("None"));
            int nsf = static_cast<int>(cloud->getNumberOfScalarFields());
            for (int i = 0; i < nsf; ++i)
                comboBox->addItem(QString(cloud->getScalarFieldName(i)));

            connect(comboBox,
                    static_cast<void (QComboBox::*)(int)>(
                            &QComboBox::activated),
                    this, &ccPropertiesTreeDelegate::scalarFieldChanged);

            outputWidget = comboBox;
        } break;
        case OBJECT_MESH_TEXTUREFILE: {
            ecvTextureFileSelector* selector = new ecvTextureFileSelector(
                    parent,
                    QString::fromUtf8(
                            ":/Resources/images/svg/misc/propertyEditor.svg"));
            // Initialize with empty map - will be populated in setEditorData
            // based on current mesh object
            QMap<QString, QString> emptyMap;
            selector->init(emptyMap);

            connect(selector, &ecvTextureFileSelector::textureFileSelected,
                    this, &ccPropertiesTreeDelegate::textureFileChanged);
            connect(selector,
                    &ecvTextureFileSelector::textureFileEditorSummoned, this,
                    &ccPropertiesTreeDelegate::spawnTextureFileEditor);

            outputWidget = selector;
        } break;
        case OBJECT_CURRENT_COLOR_RAMP: {
            ccColorScaleSelector* selector = new ccColorScaleSelector(
                    ccColorScalesManager::GetUniqueInstance(), parent,
                    QString::fromUtf8(
                            ":/Resources/images/svg/misc/propertyEditor.svg"));
            // fill combobox box with Color Scales Manager
            selector->init();
            connect(selector, &ccColorScaleSelector::colorScaleSelected, this,
                    &ccPropertiesTreeDelegate::colorScaleChanged);
            connect(selector, &ccColorScaleSelector::colorScaleEditorSummoned,
                    this, &ccPropertiesTreeDelegate::spawnColorRampEditor);

            outputWidget = selector;
        } break;
        case OBJECT_COLOR_RAMP_STEPS: {
            QSpinBox* spinBox = new QSpinBox(parent);
            spinBox->setRange(ccColorScale::MIN_STEPS, ccColorScale::MAX_STEPS);
            spinBox->setSingleStep(4);

            connect(spinBox,
                    static_cast<void (QSpinBox::*)(int)>(
                            &QSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::colorRampStepsChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CLOUD_SF_EDITOR: {
            sfEditDlg* sfd = new sfEditDlg(parent);

            // DGM: why does this widget can't follow its 'policy' ?!
            // QSizePolicy pol = sfd->sizePolicy();
            // QSizePolicy::Policy hpol = pol.horizontalPolicy();
            // sfd->setSizePolicy(QSizePolicy::Minimum,QSizePolicy::Maximum);
            // parent->setSizePolicy(QSizePolicy::Minimum,QSizePolicy::Maximum);

            connect(sfd, &sfEditDlg::entitySFHasChanged, this,
                    &ccPropertiesTreeDelegate::updateDisplay);

            outputWidget = sfd;
        } break;
        case OBJECT_HISTORY_MATRIX_EDITOR:
        case OBJECT_GLTRANS_MATRIX_EDITOR:
        case OBJECT_SENSOR_MATRIX_EDITOR: {
            MatrixDisplayDlg* mdd = new MatrixDisplayDlg(parent);

            // no signal connection, it's a display-only widget

            outputWidget = mdd;
        } break;
        case TREE_VIEW_HEADER: {
            QLabel* headerLabel = new QLabel(parent);
            headerLabel->setStyleSheet(SEPARATOR_STYLESHEET);

            // no signal connection, it's a display-only widget

            outputWidget = headerLabel;
        } break;
        case OBJECT_OCTREE_TYPE: {
            QComboBox* comboBox = new QComboBox(parent);

            comboBox->addItem(tr("Wire"), QVariant(ccOctree::WIRE));
            comboBox->addItem(tr("Points"), QVariant(ccOctree::MEAN_POINTS));
            comboBox->addItem(tr("Plain cubes"),
                              QVariant(ccOctree::MEAN_CUBES));

            connect(comboBox,
                    static_cast<void (QComboBox::*)(int)>(
                            &QComboBox::activated),
                    this, &ccPropertiesTreeDelegate::octreeDisplayModeChanged);

            outputWidget = comboBox;
        } break;
        case OBJECT_OCTREE_LEVEL: {
            QSpinBox* spinBox = new QSpinBox(parent);
            spinBox->setRange(1, cloudViewer::DgmOctree::MAX_OCTREE_LEVEL);

            connect(spinBox,
                    static_cast<void (QSpinBox::*)(int)>(
                            &QSpinBox::valueChanged),
                    this,
                    &ccPropertiesTreeDelegate::octreeDisplayedLevelChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_PRIMITIVE_PRECISION: {
            QSpinBox* spinBox = new QSpinBox(parent);
            spinBox->setRange(4, 360);
            spinBox->setSingleStep(4);

            connect(spinBox,
                    static_cast<void (QSpinBox::*)(int)>(
                            &QSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::primitivePrecisionChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CIRCLE_RESOLUTION: {
            QSpinBox* spinBox = new QSpinBox(parent);
            spinBox->setRange(4, 1024);
            spinBox->setSingleStep(4);

            connect(spinBox,
                    static_cast<void (QSpinBox::*)(int)>(
                            &QSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::circleResolutionChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_SPHERE_RADIUS: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setDecimals(6);
            spinBox->setRange(0, 1.0e6);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::sphereRadiusChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CIRCLE_RADIUS: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setDecimals(7);
            spinBox->setRange(1.0e-6, 1.0e6);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::circleRadiusChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_DISC_RADIUS: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setDecimals(7);
            spinBox->setRange(1.0e-6, 1.0e6);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::discRadiusChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CONE_HEIGHT: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setDecimals(6);
            spinBox->setRange(0, 1.0e6);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::coneHeightChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CONE_BOTTOM_RADIUS: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setDecimals(6);
            spinBox->setRange(0, 1.0e6);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::coneBottomRadiusChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CONE_TOP_RADIUS: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setDecimals(6);
            spinBox->setRange(0, 1.0e6);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::coneTopRadiusChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_IMAGE_ALPHA: {
            QSlider* slider = new QSlider(Qt::Horizontal, parent);
            slider->setRange(0, 255);
            slider->setSingleStep(1);
            slider->setPageStep(16);
            slider->setTickPosition(QSlider::NoTicks);
            connect(slider, &QAbstractSlider::valueChanged, this,
                    &ccPropertiesTreeDelegate::imageAlphaChanged);

            outputWidget = slider;
        } break;
        case OBJECT_VIEW_LIGHT_KIT_INTENSITY: {
            // ParaView-style light intensity control: Slider + SpinBox
            // (0.0-1.0)
            QWidget* container = new QWidget(parent);
            QHBoxLayout* layout = new QHBoxLayout(container);
            layout->setContentsMargins(0, 0, 0, 0);
            layout->setSpacing(4);

            // Slider for quick adjustment (0-100 representing 0.0-1.0)
            QSlider* slider = new QSlider(Qt::Horizontal, container);
            slider->setRange(0, 100);  // 0% to 100% intensity
            slider->setSingleStep(1);
            slider->setPageStep(10);
            slider->setTickPosition(QSlider::NoTicks);

            // SpinBox for precise numeric input
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(container);
            spinBox->setRange(0.0, 1.0);
            spinBox->setSingleStep(0.01);
            spinBox->setDecimals(2);
            spinBox->setMinimumWidth(60);

            // Synchronize slider and spinbox (visual sync only)
            connect(slider, &QSlider::valueChanged, this, [spinBox](int value) {
                spinBox->blockSignals(true);
                spinBox->setValue(value / 100.0);
                spinBox->blockSignals(false);
            });
            connect(spinBox,
                    QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                    [slider](double value) {
                        slider->blockSignals(true);
                        slider->setValue(static_cast<int>(value * 100.0));
                        slider->blockSignals(false);
                    });

            // Connect BOTH slider and spinbox to light intensity handler (like
            // Opacity does) Slider: convert int [0, 100] to double [0.0, 1.0]
            // for handler
            ccPropertiesTreeDelegate* self =
                    const_cast<ccPropertiesTreeDelegate*>(this);
            connect(slider, &QAbstractSlider::valueChanged, self,
                    [self](int value) {
                        self->lightIntensityChanged(value / 100.0);
                    });
            // SpinBox: direct connection (already in [0.0, 1.0] range)
            connect(spinBox,
                    QOverload<double>::of(&QDoubleSpinBox::valueChanged), self,
                    [self](double value) {
                        self->lightIntensityChanged(value);
                    });
            connect(slider, &QSlider::sliderReleased, self,
                    &ccPropertiesTreeDelegate::lightIntensityCommit);
            connect(spinBox, &QDoubleSpinBox::editingFinished, self,
                    &ccPropertiesTreeDelegate::lightIntensityCommit);

            layout->addWidget(slider, 1);
            layout->addWidget(spinBox, 0);

            outputWidget = container;
        } break;
        case OBJECT_OPACITY: {
            // ParaView-style opacity control: Slider + SpinBox combination
            // Creates a horizontal layout with slider and numeric input
            QWidget* container = new QWidget(parent);
            QHBoxLayout* layout = new QHBoxLayout(container);
            layout->setContentsMargins(0, 0, 0, 0);
            layout->setSpacing(4);

            // Slider for quick adjustment
            QSlider* slider = new QSlider(Qt::Horizontal, container);
            slider->setRange(0, 100);  // 0% to 100% opacity
            slider->setSingleStep(1);
            slider->setPageStep(10);
            slider->setTickPosition(QSlider::NoTicks);

            // SpinBox for precise numeric input (ParaView style: shows
            // 0.00-1.00)
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(container);
            spinBox->setRange(0.0, 1.0);
            spinBox->setDecimals(2);
            spinBox->setSingleStep(0.01);
            // Keep enough numeric space for the active style's text and
            // spin-button geometry; the slider takes the remaining stretch.
            spinBox->setMinimumWidth(60);

            // Synchronize slider and spinbox (visual sync only, no opacity
            // update)
            connect(slider, &QSlider::valueChanged, this, [spinBox](int value) {
                spinBox->blockSignals(true);
                spinBox->setValue(value / 100.0);
                spinBox->blockSignals(false);
            });
            connect(spinBox,
                    QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                    [slider](double value) {
                        slider->blockSignals(true);
                        slider->setValue(static_cast<int>(value * 100));
                        slider->blockSignals(false);
                    });

            // Connect BOTH slider and spinbox to opacity change handler
            // Slider: direct connection
            connect(slider, &QAbstractSlider::valueChanged, this,
                    &ccPropertiesTreeDelegate::opacityChanged);
            // SpinBox: convert double [0.0, 1.0] to int [0, 100] for handler
            // Use const_cast because createEditor is const but opacityChanged
            // is not
            ccPropertiesTreeDelegate* self =
                    const_cast<ccPropertiesTreeDelegate*>(this);
            connect(spinBox,
                    QOverload<double>::of(&QDoubleSpinBox::valueChanged), self,
                    [self](double value) {
                        self->opacityChanged(static_cast<int>(value * 100));
                    });
            connect(slider, &QSlider::sliderReleased, self,
                    &ccPropertiesTreeDelegate::opacityCommit);
            connect(spinBox, &QDoubleSpinBox::editingFinished, self,
                    &ccPropertiesTreeDelegate::opacityCommit);

            layout->addWidget(slider, 1);   // Stretch factor 1
            layout->addWidget(spinBox, 0);  // Fixed size

            outputWidget = container;
        } break;
        case OBJECT_SENSOR_INDEX: {
            ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
            assert(sensor);

            double minIndex, maxIndex;
            sensor->getIndexBounds(minIndex, maxIndex);

            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setRange(minIndex, maxIndex);
            spinBox->setSingleStep((maxIndex - minIndex) / 1000.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::sensorIndexChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_TRANS_BUFFER_TRIHDERONS_SCALE: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setRange(1.0e-3, 1.0e6);
            spinBox->setDecimals(3);
            spinBox->setSingleStep(1.0);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::trihedronsScaleChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_APPLY_SENSOR_VIEWPORT: {
            QPushButton* button = new QPushButton(tr("Apply"), parent);
            connect(button, &QAbstractButton::clicked, this,
                    &ccPropertiesTreeDelegate::applySensorViewport);

            button->setMinimumHeight(30);

            outputWidget = button;
        } break;
        case OBJECT_APPLY_LABEL_VIEWPORT: {
            QPushButton* button = new QPushButton(tr("Apply"), parent);
            connect(button, &QAbstractButton::clicked, this,
                    &ccPropertiesTreeDelegate::applyLabelViewport);

            button->setMinimumHeight(30);
            outputWidget = button;
        } break;
        case OBJECT_UPDATE_LABEL_VIEWPORT: {
            QPushButton* button = new QPushButton(tr("Update"), parent);
            connect(button, &QAbstractButton::clicked, this,
                    &ccPropertiesTreeDelegate::updateLabelViewport);

            button->setMinimumHeight(30);
            outputWidget = button;
        } break;
        case OBJECT_SENSOR_UNCERTAINTY: {
            QLineEdit* lineEdit = new QLineEdit(parent);
            lineEdit->setValidator(
                    new QDoubleValidator(1.0e-8, 1.0, 8, lineEdit));
            connect(lineEdit, &QLineEdit::editingFinished, this,
                    &ccPropertiesTreeDelegate::sensorUncertaintyChanged);

            outputWidget = lineEdit;
        } break;
        case OBJECT_SENSOR_DISPLAY_SCALE: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setRange(1.0e-3, 1.0e6);
            spinBox->setDecimals(3);
            spinBox->setSingleStep(1.0e-1);

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this, &ccPropertiesTreeDelegate::sensorScaleChanged);

            outputWidget = spinBox;
        } break;
        case OBJECT_CLOUD_POINT_SIZE: {
            QComboBox* comboBox = new QComboBox(parent);

            comboBox->addItem(s_defaultPointSizeString);  // size = 0
            for (int i = static_cast<int>(MIN_POINT_SIZE_F);
                 i <= static_cast<int>(MAX_POINT_SIZE_F); ++i)
                comboBox->addItem(QString::number(i));

            connect(comboBox,
                    static_cast<void (QComboBox::*)(int)>(
                            &QComboBox::currentIndexChanged),
                    this, &ccPropertiesTreeDelegate::cloudPointSizeChanged);

            outputWidget = comboBox;
        } break;
        case OBJECT_CLOUD_POINT_GAUSSIAN_PRESET: {
            QComboBox* comboBox = new QComboBox(parent);
            comboBox->addItem(tr("Gaussian Blur"));
            comboBox->addItem(tr("Sphere"));
            comboBox->addItem(tr("Black-edged Circle"));
            comboBox->addItem(tr("Plain Circle"));
            comboBox->addItem(tr("Triangle"));
            comboBox->addItem(tr("Square Outline"));

            connect(comboBox,
                    static_cast<void (QComboBox::*)(int)>(
                            &QComboBox::currentIndexChanged),
                    this,
                    &ccPropertiesTreeDelegate::cloudPointGaussianPresetChanged);

            outputWidget = comboBox;
        } break;
        case OBJECT_CLOUD_POINT_GAUSSIAN_RADIUS: {
            QWidget* container = new QWidget(parent);
            QHBoxLayout* layout = new QHBoxLayout(container);
            layout->setContentsMargins(0, 0, 0, 0);
            layout->setSpacing(4);

            QSlider* slider = new QSlider(Qt::Horizontal, container);
            slider->setRange(1, 10000);
            slider->setSingleStep(5);
            slider->setPageStep(100);
            slider->setTickPosition(QSlider::NoTicks);

            QDoubleSpinBox* spinBox = new QDoubleSpinBox(container);
            spinBox->setRange(0.001, 10.0);
            spinBox->setSingleStep(0.005);
            spinBox->setDecimals(3);
            spinBox->setMinimumWidth(60);

            connect(slider, &QSlider::valueChanged, this, [spinBox](int value) {
                spinBox->blockSignals(true);
                spinBox->setValue(value / 1000.0);
                spinBox->blockSignals(false);
            });
            connect(spinBox,
                    QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                    [slider](double value) {
                        slider->blockSignals(true);
                        slider->setValue(static_cast<int>(value * 1000.0));
                        slider->blockSignals(false);
                    });

            ccPropertiesTreeDelegate* self =
                    const_cast<ccPropertiesTreeDelegate*>(this);
            connect(slider, &QAbstractSlider::valueChanged, self,
                    [self](int value) {
                        self->cloudPointGaussianRadiusChanged(value / 1000.0);
                    });
            connect(spinBox,
                    QOverload<double>::of(&QDoubleSpinBox::valueChanged), self,
                    &ccPropertiesTreeDelegate::cloudPointGaussianRadiusChanged);

            layout->addWidget(slider, 1);
            layout->addWidget(spinBox, 0);

            outputWidget = container;
        } break;
        case OBJECT_POLYLINE_WIDTH: {
            QComboBox* comboBox = new QComboBox(parent);

            comboBox->addItem(s_defaultPolyWidthSizeString);  // size = 0
            for (int i = static_cast<int>(MIN_LINE_WIDTH_F);
                 i <= static_cast<int>(MAX_LINE_WIDTH_F); ++i)
                comboBox->addItem(QString::number(i));

            connect(comboBox,
                    static_cast<void (QComboBox::*)(int)>(
                            &QComboBox::currentIndexChanged),
                    this, &ccPropertiesTreeDelegate::polyineWidthChanged);

            outputWidget = comboBox;
        } break;
        case OBJECT_COLOR_SOURCE: {
            QComboBox* comboBox = new QComboBox(parent);

            comboBox->addItem(s_noneString);
            if (m_currentObject) {
                if (m_currentObject->hasColors()) {
                    comboBox->addItem(s_rgbColor);
                    comboBox->setItemIcon(
                            comboBox->count() - 1,
                            QIcon(QString::fromUtf8(":/Resources/images/svg/"
                                                    "type/typeRgbCcolor.svg")));
                }
                if (m_currentObject->hasScalarFields()) {
                    comboBox->addItem(s_sfColor);
                    comboBox->setItemIcon(
                            comboBox->count() - 1,
                            QIcon(QString::fromUtf8(
                                    ":/Resources/images/svg/type/typeSF.svg")));
                }
                connect(comboBox,
                        static_cast<void (QComboBox::*)(const QString&)>(
                                &QComboBox::currentTextChanged),
                        this, &ccPropertiesTreeDelegate::colorSourceChanged);
            }

            outputWidget = comboBox;
        } break;
        case OBJECT_COORDINATE_SYSTEM_AXES_WIDTH: {
            QComboBox* comboBox = new QComboBox(parent);

            comboBox->addItem(tr(s_defaultPolyWidthSizeString));  // size = 0

            for (int i = static_cast<int>(ccCoordinateSystem::MIN_AXIS_WIDTH_F);
                 i <= static_cast<int>(ccCoordinateSystem::MAX_AXIS_WIDTH_F);
                 ++i) {
                comboBox->addItem(QString::number(i));
            }
            ccCoordinateSystem* cs =
                    ccHObjectCaster::ToCoordinateSystem(m_currentObject);
            if (cs) {
                comboBox->setCurrentIndex(static_cast<int>(cs->getAxisWidth()));
            }
            connect(comboBox,
                    static_cast<void (QComboBox::*)(int)>(
                            &QComboBox::currentIndexChanged),
                    this,
                    &ccPropertiesTreeDelegate::
                            coordinateSystemAxisWidthChanged);

            outputWidget = comboBox;
        } break;
        case OBJECT_COORDINATE_SYSTEM_DISP_SCALE: {
            QDoubleSpinBox* spinBox = new QDoubleSpinBox(parent);
            spinBox->setRange(1.0e-3, 1.0e6);
            spinBox->setDecimals(3);
            spinBox->setSingleStep(1.0e-1);
            ccCoordinateSystem* cs =
                    ccHObjectCaster::ToCoordinateSystem(m_currentObject);
            if (cs) {
                spinBox->setValue(cs->getDisplayScale());
            }

            connect(spinBox,
                    static_cast<void (QDoubleSpinBox::*)(double)>(
                            &QDoubleSpinBox::valueChanged),
                    this,
                    &ccPropertiesTreeDelegate::
                            coordinateSystemDisplayScaleChanged);

            outputWidget = spinBox;
        } break;
        // ParaView-style Data Axes Grid: Checkbox + Edit button in same row
        case OBJECT_VIEW_DATA_AXES_GRID_VISIBLE: {
            // Create container widget with horizontal layout (like Opacity)
            QWidget* container = new QWidget(parent);
            QHBoxLayout* layout = new QHBoxLayout(container);
            layout->setContentsMargins(0, 0, 0, 0);
            layout->setSpacing(4);

            // Checkbox for visibility
            QCheckBox* checkbox = new QCheckBox(container);

            // Edit button (compact style)
            QPushButton* editButton = new QPushButton(tr("Edit..."), container);
            editButton->setMinimumHeight(22);
            connect(editButton, &QPushButton::clicked, this,
                    &ccPropertiesTreeDelegate::dataAxesGridEditRequested);

            // Add to layout: checkbox (stretch) + button (fixed)
            layout->addWidget(checkbox, 1);
            layout->addWidget(editButton, 0);

            outputWidget = container;
        } break;
        // Note: OBJECT_VIEW_DATA_AXES_GRID_EDIT is now integrated into VISIBLE
        // case above
        case OBJECT_VIEW_DATA_AXES_GRID_EDIT: {
            // This case is no longer used - keeping for compatibility
            QPushButton* button = new QPushButton(tr("Edit..."), parent);
            connect(button, &QAbstractButton::clicked, this,
                    &ccPropertiesTreeDelegate::dataAxesGridEditRequested);
            button->setMinimumHeight(22);
            outputWidget = button;
        } break;
        case OBJECT_PERVIEW_OPACITY: {
            QSlider* slider = new QSlider(Qt::Horizontal, parent);
            slider->setRange(0, 100);
            slider->setSingleStep(1);
            connect(slider, &QAbstractSlider::valueChanged, this,
                    &ccPropertiesTreeDelegate::perViewOpacityChanged);
            outputWidget = slider;
        } break;
        case OBJECT_PERVIEW_POINT_SIZE: {
            QSpinBox* spinBox = new QSpinBox(parent);
            spinBox->setRange(1, 16);
            spinBox->setSingleStep(1);
            connect(spinBox, QOverload<int>::of(&QSpinBox::valueChanged), this,
                    &ccPropertiesTreeDelegate::perViewPointSizeChanged);
            outputWidget = spinBox;
        } break;
        // Note: OBJECT_SELECTION_PROPERTIES case removed - selection
        // properties are now in standalone cvFindDataDockWidget
        default:
            return QStyledItemDelegate::createEditor(parent, option, index);
    }

    if (outputWidget) {
        // Qt doc: << The returned editor widget should have Qt::StrongFocus >>
        outputWidget->setFocusPolicy(Qt::StrongFocus);
    } else {
        // shouldn't happen
        assert(false);
    }

    return outputWidget;
}

void ccPropertiesTreeDelegate::updateEditorGeometry(
        QWidget* editor,
        const QStyleOptionViewItem& option,
        const QModelIndex& index) const {
    if (!m_model || !editor) return;

    // These property widgets are persistent cell editors, including empty-text
    // headers and matrix tabs. SE_ItemViewItemText may legitimately be empty
    // for such indexes; using it moves every editor to (0,0), overlapping Name.
    editor->setGeometry(option.rect);

    QStandardItem* item = m_model->itemFromIndex(index);

    if (item && item->data().isValid() && item->column() == 0) {
        if (isWideEditor(item->data().toInt())) {
            QWidget* widget = qobject_cast<QWidget*>(editor);
            if (!widget) return;
            // we must resize the SF edit widget so that it spans on both
            // columns!
            QRect rect = m_view->visualRect(
                    m_model->index(item->row(), 1));  // second column width
            widget->resize(option.rect.width() + rect.width(),
                           widget->height());
        }
    }
}

void SetDoubleSpinBoxValue(QWidget* editor,
                           double value,
                           bool keyboardTracking = false) {
    QDoubleSpinBox* spinBox = qobject_cast<QDoubleSpinBox*>(editor);
    if (!spinBox) {
        assert(false);
        return;
    }
    spinBox->setKeyboardTracking(keyboardTracking);
    spinBox->setValue(value);
}

void SetSpinBoxValue(QWidget* editor,
                     int value,
                     bool keyboardTracking = false) {
    QSpinBox* spinBox = qobject_cast<QSpinBox*>(editor);
    if (!spinBox) {
        assert(false);
        return;
    }
    spinBox->setKeyboardTracking(keyboardTracking);
    spinBox->setValue(value);
}

void SetComboBoxIndex(QWidget* editor, int index) {
    QComboBox* comboBox = qobject_cast<QComboBox*>(editor);
    if (!comboBox) {
        assert(false);
        return;
    }
    assert(index < 0 || index < comboBox->maxCount());
    comboBox->setCurrentIndex(index);
}

void ccPropertiesTreeDelegate::setEditorData(QWidget* editor,
                                             const QModelIndex& index) const {
    if (!m_model) return;

    QStandardItem* item = m_model->itemFromIndex(index);
    if (!item || !item->data().isValid()) return;

    int itemData = item->data().toInt();

    // All properties require a current object
    if (!m_currentObject) return;

    if (item->column() == 0 && !isWideEditor(itemData)) return;

    switch (itemData) {
        case OBJECT_CURRENT_DISPLAY: {
            QComboBox* comboBox = qobject_cast<QComboBox*>(editor);
            if (!comboBox) {
                assert(false);
                return;
            }
            auto* display = m_currentObject->getDisplay();
            int pos = 0;
            if (display) {
                pos = comboBox->findData(display->getUniqueID());
                if (pos < 0) pos = 0;
            }
            comboBox->setCurrentIndex(pos);
            break;
        }
        case OBJECT_CURRENT_SCALAR_FIELD: {
            ccPointCloud* cloud =
                    ccHObjectCaster::ToPointCloud(m_currentObject);
            assert(cloud);

            int pos = cloud->getCurrentDisplayedScalarFieldIndex();
            SetComboBoxIndex(editor, pos + 1);
            break;
        }
        case OBJECT_MESH_TEXTUREFILE: {
            QFrame* selectorFrame = qobject_cast<QFrame*>(editor);
            if (!selectorFrame) return;
            ecvTextureFileSelector* selector =
                    static_cast<ecvTextureFileSelector*>(selectorFrame);

            // get current material
            ccGenericMesh* mesh =
                    ccHObjectCaster::ToGenericMesh(m_currentObject);
            assert(mesh);

            // Get or create texture path map for current mesh
            QMap<QString, QString>& texturePathMap =
                    m_meshTexturePathMaps[m_currentObject];

            const ccMaterialSet* materialSet =
                    mesh ? mesh->getMaterialSet() : nullptr;
            if (materialSet) {
                if (!materialSet->empty()) {
                    // Always clear and repopulate selector when switching mesh
                    // objects This ensures we only show textures for the
                    // current mesh Clear the combo box by reinitializing with
                    // empty map
                    QMap<QString, QString> emptyMap;
                    selector->init(emptyMap);
                    texturePathMap.clear();

                    // Collect ALL DIFFUSE (map_Kd) textures from all materials
                    // Include all occurrences from the file, even if the same
                    // path appears multiple times
                    for (std::size_t i = 0; i < materialSet->size(); ++i) {
                        const ccMaterial::CShared& material =
                                materialSet->at(i);
                        if (!material) continue;

                        // Get ALL DIFFUSE textures for this material using the
                        // new method This returns all map_Kd textures,
                        // including duplicates
                        std::vector<QString> diffuseTextures =
                                material->getTextureFilenames(
                                        ccMaterial::TextureMapType::DIFFUSE);

                        // Add ALL DIFFUSE textures (map_Kd) - include all
                        // occurrences
                        for (const QString& texPath : diffuseTextures) {
                            if (!texPath.isEmpty()) {
                                QString texName = QFileInfo(texPath).fileName();
                                if (texName.isEmpty()) {
                                    texName = material->getName();
                                }
                                // Add all textures to show all map_Kd from the
                                // file
                                selector->addItem(texName, texPath);
                                texturePathMap[texName] = texPath;
                            }
                        }
                    }

                    // Don't auto-select - let user choose from all available
                    // textures The selector will show the first item but user
                    // can change it
                } else {
                    selector->setSelectedTexturefile(QString());
                }
            }
            break;
        }
        case OBJECT_CURRENT_COLOR_RAMP: {
            QFrame* selectorFrame = qobject_cast<QFrame*>(editor);
            if (!selectorFrame) return;
            ccColorScaleSelector* selector =
                    static_cast<ccColorScaleSelector*>(selectorFrame);

            ccPointCloud* cloud =
                    ccHObjectCaster::ToPointCloud(m_currentObject);
            assert(cloud);

            ccScalarField* sf = cloud->getCurrentDisplayedScalarField();
            if (sf) {
                if (sf->getColorScale())
                    selector->setSelectedScale(sf->getColorScale()->getUuid());
                else
                    selector->setSelectedScale(QString());
            }
            break;
        }
        case OBJECT_COLOR_RAMP_STEPS: {
            ccPointCloud* cloud =
                    ccHObjectCaster::ToPointCloud(m_currentObject);
            assert(cloud);
            ccScalarField* sf =
                    cloud ? cloud->getCurrentDisplayedScalarField() : nullptr;
            if (sf)
                SetSpinBoxValue(editor,
                                static_cast<int>(sf->getColorRampSteps()),
                                true);
            break;
        }
        case OBJECT_CLOUD_SF_EDITOR: {
            sfEditDlg* sfd = qobject_cast<sfEditDlg*>(editor);
            if (!sfd) return;

            ccPointCloud* cloud =
                    ccHObjectCaster::ToPointCloud(m_currentObject);
            assert(cloud);

            ccScalarField* sf = cloud->getCurrentDisplayedScalarField();
            if (sf) sfd->fillDialogWith(sf);
            break;
        }
        case OBJECT_HISTORY_MATRIX_EDITOR: {
            MatrixDisplayDlg* mdd = qobject_cast<MatrixDisplayDlg*>(editor);
            if (!mdd) return;

            mdd->fillDialogWith(m_currentObject->getGLTransformationHistory());
            break;
        }
        case OBJECT_GLTRANS_MATRIX_EDITOR: {
            MatrixDisplayDlg* mdd = qobject_cast<MatrixDisplayDlg*>(editor);
            if (!mdd) return;

            mdd->fillDialogWith(m_currentObject->getGLTransformation());
            break;
        }
        case OBJECT_SENSOR_MATRIX_EDITOR: {
            MatrixDisplayDlg* mdd = qobject_cast<MatrixDisplayDlg*>(editor);
            if (!mdd) return;

            ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
            assert(sensor);

            ccIndexedTransformation trans;
            if (sensor->getActiveAbsoluteTransformation(trans)) {
                mdd->fillDialogWith(trans);
            } else {
                mdd->clear();
                mdd->setEnabled(false);
            }
            break;
        }
        case TREE_VIEW_HEADER: {
            QLabel* label = qobject_cast<QLabel*>(editor);
            if (label) label->setText(item->accessibleDescription());
            break;
        }
        case OBJECT_OCTREE_TYPE: {
            ccOctree* octree = ccHObjectCaster::ToOctree(m_currentObject);
            assert(octree);
            SetComboBoxIndex(editor,
                             static_cast<int>(octree->getDisplayMode()));
            break;
        }
        case OBJECT_OCTREE_LEVEL: {
            ccOctree* octree = ccHObjectCaster::ToOctree(m_currentObject);
            assert(octree);
            SetSpinBoxValue(editor, octree ? octree->getDisplayedLevel() : 0);
            break;
        }
        case OBJECT_PRIMITIVE_PRECISION: {
            ccGenericPrimitive* primitive =
                    ccHObjectCaster::ToPrimitive(m_currentObject);
            assert(primitive);
            SetSpinBoxValue(
                    editor,
                    primitive
                            ? static_cast<int>(primitive->getDrawingPrecision())
                            : 0);
            break;
        }
        case OBJECT_CIRCLE_RESOLUTION: {
            ccCircle* circle = ccHObjectCaster::ToCircle(m_currentObject);
            assert(circle);
            SetSpinBoxValue(editor, circle ? circle->getResolution() : 0);
            break;
        }
        case OBJECT_SPHERE_RADIUS: {
            ccSphere* sphere = ccHObjectCaster::ToSphere(m_currentObject);
            assert(sphere);
            SetDoubleSpinBoxValue(
                    editor,
                    sphere ? static_cast<double>(sphere->getRadius()) : 0.0);
            break;
        }
        case OBJECT_CIRCLE_RADIUS: {
            ccCircle* circle = ccHObjectCaster::ToCircle(m_currentObject);
            assert(circle);
            SetDoubleSpinBoxValue(editor, circle ? circle->getRadius() : 0.0);
            break;
        }
        case OBJECT_DISC_RADIUS: {
            ccDisc* disc = ccHObjectCaster::ToDisc(m_currentObject);
            assert(disc);
            SetDoubleSpinBoxValue(
                    editor,
                    disc ? static_cast<double>(disc->getRadius()) : 0.0);
            break;
        }
        case OBJECT_CONE_HEIGHT: {
            ccCone* cone = ccHObjectCaster::ToCone(m_currentObject);
            assert(cone);
            SetDoubleSpinBoxValue(
                    editor,
                    cone ? static_cast<double>(cone->getHeight()) : 0.0);
            break;
        }
        case OBJECT_CONE_BOTTOM_RADIUS: {
            ccCone* cone = ccHObjectCaster::ToCone(m_currentObject);
            assert(cone);
            SetDoubleSpinBoxValue(
                    editor,
                    cone ? static_cast<double>(cone->getBottomRadius()) : 0.0);
            break;
        }
        case OBJECT_CONE_TOP_RADIUS: {
            ccCone* cone = ccHObjectCaster::ToCone(m_currentObject);
            assert(cone);
            SetDoubleSpinBoxValue(
                    editor,
                    cone ? static_cast<double>(cone->getTopRadius()) : 0.0);
            break;
        }
        case OBJECT_IMAGE_ALPHA: {
            QSlider* slider = qobject_cast<QSlider*>(editor);
            if (!slider) return;

            ccImage* image = ccHObjectCaster::ToImage(m_currentObject);
            assert(image);
            slider->setValue(static_cast<int>(image->getAlpha() * 255.0f));
            // slider->setTickPosition(QSlider::NoTicks);
            break;
        }
        case OBJECT_VIEW_LIGHT_KIT_INTENSITY: {
            // ParaView-style: editor is a container with slider + spinbox
            QWidget* container = qobject_cast<QWidget*>(editor);
            if (!container) return;

            // Find the slider and spinbox in the container
            QSlider* slider = container->findChild<QSlider*>();
            QDoubleSpinBox* spinBox = container->findChild<QDoubleSpinBox*>();

            // Get per-object light intensity (falls back to global default)
            double intensity = 1.0;
            if (auto* view = ecvViewManager::instance().getEffectiveView()) {
                if (m_currentObject) {
                    if (isOpacityComposite(m_currentObject)) {
                        double totalIntensity = 0.0;
                        int renderableCount = 0;

                        std::function<void(ccHObject*)> collectIntensity =
                                [&collectIntensity, &totalIntensity,
                                 &renderableCount, view](ccHObject* obj) {
                                    if (!obj || !obj->isEnabled()) return;

                                    if (isOpacityRenderable(obj)) {
                                        const QString viewID = obj->getViewId();
                                        if (!viewID.isEmpty()) {
                                            totalIntensity +=
                                                    view->getObjectLightIntensity(
                                                            viewID);
                                            renderableCount++;
                                        }
                                    }

                                    for (unsigned i = 0;
                                         i < obj->getChildrenNumber(); ++i) {
                                        collectIntensity(obj->getChild(i));
                                    }
                                };

                        collectIntensity(m_currentObject);
                        if (renderableCount > 0) {
                            intensity = totalIntensity / renderableCount;
                        }
                    } else {
                        QString viewID = m_currentObject->getViewId();
                        if (!viewID.isEmpty()) {
                            intensity = view->getObjectLightIntensity(viewID);
                        } else {
                            intensity = view->getLightIntensity();
                        }
                    }
                }
            }

            // Set both controls. Programmatic init must NOT emit
            // valueChanged: the slider/spinbox are wired to
            // lightIntensityChanged, whose handler mutates the render
            // pipeline. On massive GLB imports that init emission evicted the
            // picked leaf from its composite group (and folder selections
            // evicted every leaf — a 19.5s UI freeze per selection).
            if (slider) {
                QSignalBlocker sliderBlocker(slider);
                slider->setValue(static_cast<int>(intensity * 100.0));
            }
            if (spinBox) {
                QSignalBlocker spinBlocker(spinBox);
                spinBox->setValue(intensity);
            }
        } break;
        case OBJECT_OPACITY: {
            // ParaView-style: editor is a container with slider + spinbox
            QWidget* container = qobject_cast<QWidget*>(editor);
            if (!container) return;

            QSlider* slider = container->findChild<QSlider*>();
            QDoubleSpinBox* spinBox = container->findChild<QDoubleSpinBox*>();

            // Per-view: use effective opacity from the active view's
            // representation if one exists, otherwise fall back to global.
            float opacity = m_currentObject->getOpacity();
            auto* activeView = ecvViewManager::instance().getEffectiveView();
            if (activeView) {
                auto* rep =
                        ecvRepresentationManager::instance().getRepresentation(
                                m_currentObject, activeView);
                if (rep) {
                    opacity = rep->effectiveOpacity();
                }
            }

            if (isOpacityComposite(m_currentObject)) {
                // Folder/group: average opacity from renderable descendants
                float totalOpacity = 0.0f;
                int renderableCount = 0;

                std::function<void(ccHObject*)> collectOpacity =
                        [&collectOpacity, &totalOpacity,
                         &renderableCount](ccHObject* obj) {
                            if (!obj || !obj->isEnabled()) return;

                            // Check if this is a renderable object
                            if (obj->isKindOf(CV_TYPES::POINT_CLOUD) ||
                                obj->isKindOf(CV_TYPES::MESH) ||
                                obj->isKindOf(CV_TYPES::PRIMITIVE) ||
                                isLineEntity(obj) ||
                                obj->isKindOf(CV_TYPES::FACET)) {
                                totalOpacity += obj->getOpacity();
                                renderableCount++;
                            }

                            // Recursively process children
                            for (unsigned i = 0; i < obj->getChildrenNumber();
                                 ++i) {
                                collectOpacity(obj->getChild(i));
                            }
                        };

                collectOpacity(m_currentObject);

                if (renderableCount > 0) {
                    opacity = totalOpacity / renderableCount;
                }
            }

            // Set both controls. Same init-emit guard as the light intensity
            // editor: opacityChanged applies the value to the render pipeline,
            // so programmatic initialization must stay silent (user drags
            // still emit normally).
            if (slider) {
                QSignalBlocker sliderBlocker(slider);
                slider->setValue(static_cast<int>(opacity * 100.0f));
            }
            if (spinBox) {
                QSignalBlocker spinBlocker(spinBox);
                spinBox->setValue(static_cast<double>(opacity));
            }
            break;
        }
        case OBJECT_VIEW_DATA_AXES_GRID_VISIBLE: {
            // ParaView-style: editor is a container with checkbox + edit button
            QWidget* container = qobject_cast<QWidget*>(editor);
            if (!container || !m_currentObject) return;

            // Find the checkbox in the container
            QCheckBox* checkbox = container->findChild<QCheckBox*>();
            if (!checkbox) return;

            // Get current visibility from backend
            QString viewID = m_currentObject->getViewId();
            AxesGridProperties props;
            if (auto* view = ecvViewManager::instance().getEffectiveView()) {
                view->getDataAxesGridProperties(viewID, props);
            }

            // Set checkbox state
            checkbox->setChecked(props.visible);

            // Connect checkbox signal to update handler (disconnect first to
            // avoid duplicates)
            disconnect(checkbox, nullptr, this, nullptr);
            connect(checkbox, &QCheckBox::toggled, this,
                    [this, viewID, obj = m_currentObject](bool checked) {
                        auto* view =
                                ecvViewManager::instance().getEffectiveView();
                        if (!view) return;

                        // Get current properties using struct-based interface
                        AxesGridProperties props;
                        view->getDataAxesGridProperties(viewID, props);

                        props.visible = checked;

                        // Bounds will be automatically recalculated in
                        // SetDataAxesGridProperties if useCustomBounds is false
                        // For parent nodes/folders, bounds will be calculated
                        // from getDisplayBB_recursive(false) which includes all
                        // children
                        view->setDataAxesGridProperties(viewID, props);

                        // Immediately update bbox visibility for all selected
                        // objects that use this viewID
                        if (MainWindow::TheInstance()) {
                            const ccHObject::Container& selectedEntities =
                                    MainWindow::TheInstance()
                                            ->getSelectedEntities();
                            const ecvGui::ParamStruct& params =
                                    ecvGui::Parameters();

                            for (ccHObject* entity : selectedEntities) {
                                if (entity && entity->getViewId() == viewID) {
                                    CC_DRAW_CONTEXT context;
                                    context.viewID = viewID;

                                    // If axes grid is now visible, immediately
                                    // hide bbox
                                    if (checked) {
                                        entity->hideBB(context);
                                    } else {
                                        // If axes grid is hidden, check if bbox
                                        // should be shown
                                        if (params.showBBOnSelected) {
                                            entity->showBB(context);
                                        } else {
                                            entity->hideBB(context);
                                        }
                                    }
                                }
                            }
                        }

                        if (obj) {
                            {
                                ecvRedrawScope rs({obj});
                            }
                        } else {
                            refreshActiveDisplayLikeUpdateScreen();
                        }
                    });
            break;
        }
        case OBJECT_PERVIEW_OPACITY: {
            QSlider* slider = qobject_cast<QSlider*>(editor);
            if (!slider || !m_currentObject) return;
            auto* activeView = ecvViewManager::instance().getEffectiveView();
            if (!activeView) return;
            auto* rep = ecvRepresentationManager::instance().getRepresentation(
                    m_currentObject, activeView);
            if (rep) {
                slider->setValue(
                        static_cast<int>(rep->effectiveOpacity() * 100.0f));
            }
            break;
        }
        case OBJECT_PERVIEW_POINT_SIZE: {
            QSpinBox* spinBox = qobject_cast<QSpinBox*>(editor);
            if (!spinBox || !m_currentObject) return;
            auto* activeView = ecvViewManager::instance().getEffectiveView();
            if (!activeView) return;
            auto* rep = ecvRepresentationManager::instance().getRepresentation(
                    m_currentObject, activeView);
            if (rep) {
                spinBox->setValue(static_cast<int>(rep->effectivePointSize()));
            }
            break;
        }
        case OBJECT_SENSOR_INDEX: {
            ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
            assert(sensor);
            SetDoubleSpinBoxValue(editor,
                                  sensor ? sensor->getActiveIndex() : 0.0);
            break;
        }
        case OBJECT_SENSOR_UNCERTAINTY: {
            QLineEdit* lineEdit = qobject_cast<QLineEdit*>(editor);
            if (!lineEdit) return;

            ccGBLSensor* sensor = ccHObjectCaster::ToGBLSensor(m_currentObject);
            assert(sensor);
            lineEdit->setText(QString::number(
                    sensor ? static_cast<double>(sensor->getUncertainty()) : 0,
                    'g', 8));
            break;
        }
        case OBJECT_SENSOR_DISPLAY_SCALE: {
            ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
            assert(sensor);
            SetDoubleSpinBoxValue(
                    editor,
                    sensor ? static_cast<double>(sensor->getGraphicScale())
                           : 0.0);
            break;
        }
        case OBJECT_TRANS_BUFFER_TRIHDERONS_SCALE: {
            ccIndexedTransformationBuffer* buffer =
                    ccHObjectCaster::ToTransBuffer(m_currentObject);
            assert(buffer);
            SetDoubleSpinBoxValue(
                    editor, buffer ? static_cast<double>(
                                             buffer->triherdonsDisplayScale())
                                   : 0.0);
            break;
        }
        case OBJECT_CLOUD_POINT_SIZE: {
            ccGenericPointCloud* cloud =
                    ccHObjectCaster::ToGenericPointCloud(m_currentObject);
            assert(cloud);
            SetComboBoxIndex(editor, static_cast<int>(cloud->getPointSize()));
            break;
        }
        case OBJECT_CLOUD_POINT_GAUSSIAN_PRESET: {
            SetComboBoxIndex(editor,
                             m_currentObject->pointGaussianShaderPreset());
            break;
        }
        case OBJECT_CLOUD_POINT_GAUSSIAN_RADIUS: {
            QWidget* container = qobject_cast<QWidget*>(editor);
            if (!container) break;
            QSlider* slider = container->findChild<QSlider*>();
            QDoubleSpinBox* spinBox = container->findChild<QDoubleSpinBox*>();
            double radius = m_currentObject->pointGaussianRadius();
            if (slider) {
                slider->setValue(static_cast<int>(radius * 1000.0));
            }
            if (spinBox) {
                spinBox->setValue(radius);
            }
            break;
        }
        case OBJECT_POLYLINE_WIDTH: {
            ccPolyline* poly = ccHObjectCaster::ToPolyline(m_currentObject);
            cloudViewer::geometry::LineSet* lineSet =
                    poly ? nullptr
                         : ccHObjectCaster::ToLineSet(m_currentObject);
            assert(poly || lineSet);
            if (poly) {
                SetComboBoxIndex(editor, static_cast<int>(poly->getWidth()));
            } else if (lineSet) {
                SetComboBoxIndex(editor, static_cast<int>(lineSet->getWidth()));
            }
            break;
        }
        case OBJECT_COLOR_SOURCE: {
            int currentIndex = 0;  // no color
            int lastIndex = currentIndex;
            if (m_currentObject->hasColors()) {
                ++lastIndex;
                if (m_currentObject->colorsShown()) currentIndex = lastIndex;
            }
            if (m_currentObject->hasScalarFields()) {
                ++lastIndex;
                if (m_currentObject->sfShown()) currentIndex = lastIndex;
            }
            SetComboBoxIndex(editor, currentIndex);
            break;
        }
        // Note: OBJECT_SELECTION_PROPERTIES case removed - selection
        // properties are now in standalone cvFindDataDockWidget
        default:
            QStyledItemDelegate::setEditorData(editor, index);
            break;
    }
}

void ccPropertiesTreeDelegate::updateItem(QStandardItem* item) {
    if (!m_currentObject || item->column() == 0 || !item->data().isValid())
        return;

    bool redraw = false;
    switch (item->data().toInt()) {
        case OBJECT_NAME: {
            m_currentObject->setName(item->text());
            emit ccObjectPropertiesChanged(m_currentObject);
        } break;
        case OBJECT_VISIBILITY: {
            bool objectWasDisplayed = m_currentObject->isDisplayed();
            if (m_currentObject->isA(CV_TYPES::LABEL_2D)) {
                cc2DLabel* label = ccHObjectCaster::To2DLabel(m_currentObject);
                if (label) {
                    label->setVisible(item->checkState() == Qt::Checked);
                    label->updateLabel();
                    refreshActiveDisplayLikeUpdateScreen();
                    redraw = true;
                    break;
                }
            } else if (m_currentObject->isA(CV_TYPES::VIEWPORT_2D_LABEL)) {
                cc2DViewportLabel* label =
                        ccHObjectCaster::To2DViewportLabel(m_currentObject);
                if (label) {
                    label->setVisible(item->checkState() == Qt::Checked);
                    label->updateLabel();
                    refreshActiveDisplayLikeUpdateScreen();
                    redraw = true;
                    break;
                }
            } else if (m_currentObject->isKindOf(CV_TYPES::FACET)) {
                ccPlanarEntityInterface* plane =
                        ccHObjectCaster::ToPlanarEntity(m_currentObject);
                assert(plane);
                if (plane) {
                    plane->showNormalVector(item->checkState() == Qt::Checked);
                    { ecvRedrawScope rs({m_currentObject}); }
                    break;
                }
            } else if (m_currentObject->isKindOf(CV_TYPES::SENSOR)) {
                ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
                if (sensor) {
                    sensor->setVisible(item->checkState() == Qt::Checked);
                    CC_DRAW_CONTEXT context;
                    context.visible =
                            sensor->isVisible() && sensor->isEnabled();
                    context.display = const_cast<ecvGenericGLDisplay*>(
                            sensor->getDisplay());
                    if (!context.display)
                        context.display =
                                ecvViewManager::instance().getEffectiveView();
                    context.hideShowEntityType = ENTITY_TYPE::ECV_SENSOR;
                    sensor->hideShowDrawings(context);
                    // for bbox
                    context.viewID = sensor->getViewId();
                    if (sensor->isSelected() && sensor->isEnabled()) {
                        // Check if Axes Grid is visible - if so, hide
                        // BoundingBox
                        bool shouldShowBB = true;
                        if (auto* view = ecvViewManager::instance()
                                                 .getEffectiveView()) {
                            AxesGridProperties axesGridProps;
                            view->getDataAxesGridProperties(context.viewID,
                                                            axesGridProps);
                            if (axesGridProps.visible) {
                                shouldShowBB = false;
                            }
                        }
                        if (shouldShowBB) {
                            sensor->showBB(context);
                        } else {
                            sensor->hideBB(context);
                        }
                    } else {
                        sensor->hideBB(context);
                    }
                    { ecvRedrawScope rs({sensor}); }
                    break;
                }
            } else if (m_currentObject->isKindOf(CV_TYPES::PRIMITIVE)) {
                ccGenericPrimitive* prim =
                        ccHObjectCaster::ToPrimitive(m_currentObject);
                if (prim) {
                    prim->setVisible(item->checkState() == Qt::Checked);
                    CC_DRAW_CONTEXT context;
                    context.visible = prim->isVisible() && prim->isEnabled();
                    prim->hideShowDrawings(context);
                    // for bbox
                    context.viewID = prim->getViewId();
                    if (prim->isSelected() && prim->isEnabled()) {
                        bool shouldShowBB = true;
                        if (auto* view = ecvViewManager::instance()
                                                 .getEffectiveView()) {
                            AxesGridProperties axesGridProps;
                            view->getDataAxesGridProperties(context.viewID,
                                                            axesGridProps);
                            if (axesGridProps.visible) {
                                shouldShowBB = false;
                            }
                        }
                        if (shouldShowBB) {
                            prim->showBB(context);
                        } else {
                            prim->hideBB(context);
                        }
                    } else {
                        prim->hideBB(context);
                    }
                    { ecvRedrawScope rs({prim}); }
                    break;
                }
            } else {
                m_currentObject->setVisible(item->checkState() == Qt::Checked);
            }

            m_currentObject->setRedrawFlagRecursive(true);

            bool objectIsDisplayed = m_currentObject->isDisplayed();
            if (objectWasDisplayed != objectIsDisplayed) {
                if (m_currentObject->isGroup())
                    emit ccObjectAndChildrenAppearanceChanged(m_currentObject,
                                                              false);
                else
                    emit ccObjectAppearanceChanged(m_currentObject, false);
            }
        } break;
        case OBJECT_NORMALS_SHOWN: {
            bool showNorms = (item->checkState() == Qt::Checked);
            m_currentObject->showNormals(showNorms);
            m_currentObject->setRedrawFlagRecursive(true);
            // Per-view: also update active view's representation
            auto* nActiveView = ecvViewManager::instance().getEffectiveView();
            if (nActiveView) {
                auto* nRep = ecvRepresentationManager::instance()
                                     .ensureRepresentation(m_currentObject,
                                                           nActiveView);
                if (nRep) {
                    auto nProps = nRep->properties();
                    nProps.showNormals = showNorms;
                    nRep->setProperties(nProps);
                }
            }
        }
            redraw = true;
            break;
        case OBJECT_MATERIALS: {
            ccGenericMesh* mesh =
                    ccHObjectCaster::ToGenericMesh(m_currentObject);
            assert(mesh);
            mesh->showMaterials(item->checkState() == Qt::Checked);
            mesh->setRedrawFlagRecursive(true);
        }
            redraw = true;
            break;
        case OBJECT_SF_SHOW_SCALE: {
            ccPointCloud* cloud =
                    ccHObjectCaster::ToPointCloud(m_currentObject);
            assert(cloud);
            cloud->showSFColorsScale(item->checkState() == Qt::Checked);
            { ecvRedrawScope rs({cloud}, true); }
        }
            redraw = false;
            break;
        case OBJECT_COORDINATE_SYSTEM_DISP_AXES: {
            ccCoordinateSystem* cs =
                    ccHObjectCaster::ToCoordinateSystem(m_currentObject);
            if (cs) {
                cs->ShowAxisLines(item->checkState() == Qt::Checked);
                CC_DRAW_CONTEXT context;
                context.visible = cs->isVisible();
                cs->hideShowDrawings(context);
                { ecvRedrawScope rs({cs}); }
            }
        }
            redraw = false;
            break;
        case OBJECT_COORDINATE_SYSTEM_DISP_PLANES: {
            ccCoordinateSystem* cs =
                    ccHObjectCaster::ToCoordinateSystem(m_currentObject);
            if (cs) {
                cs->ShowAxisPlanes(item->checkState() == Qt::Checked);
                cs->setRedrawFlagRecursive(true);
            }
        }
            redraw = true;
            break;
        case OBJECT_FACET_CONTOUR: {
            ccFacet* facet = ccHObjectCaster::ToFacet(m_currentObject);
            assert(facet);
            if (facet && facet->getContour()) {
                facet->getContour()->setVisible(item->checkState() ==
                                                Qt::Checked);
            }
        }
            redraw = true;
            break;
        case OBJECT_FACET_MESH: {
            ccFacet* facet = ccHObjectCaster::ToFacet(m_currentObject);
            assert(facet);
            if (facet && facet->getPolygon()) {
                facet->getPolygon()->setVisible(item->checkState() ==
                                                Qt::Checked);
            }
        }
            redraw = true;
            break;
        case OBJECT_PLANE_NORMAL_VECTOR: {
            ccPlanarEntityInterface* plane =
                    ccHObjectCaster::ToPlanarEntity(m_currentObject);
            assert(plane);
            if (plane) {
                plane->showNormalVector(item->checkState() == Qt::Checked);
                m_currentObject->setRedrawFlagRecursive(true);
            }
        }
            redraw = true;
            break;
        case OBJECT_MESH_WIRE: {
            ccGenericMesh* mesh =
                    ccHObjectCaster::ToGenericMesh(m_currentObject);
            assert(mesh);
            mesh->showWired(item->checkState() == Qt::Checked);

            // VTK-backend bridge: the representation lives in the per-view
            // viewRep (context.meshRenderingMode) — the classic-OpenGL state
            // alone is invisible to VTK meshes. drawMesh's aggregation gate
            // routes non-surface leaves to dedicated actors, so this works
            // for aggregated and standalone meshes alike.
            {
                const auto mode =
                        mesh->isShownAsWire()
                                ? ecvViewRepresentation::RenderMode::Wireframe
                                : ecvViewRepresentation::RenderMode::Surface;
                if (auto* v = ecvViewManager::instance().getEffectiveView()) {
                    auto* rep =
                            ecvRepresentationManager::instance()
                                    .ensureRepresentation(m_currentObject, v);
                    if (rep) {
                        auto props = rep->properties();
                        props.renderMode = mode;
                        rep->setProperties(props);
                    }
                }
            }

            // unchecked points frame mode
            if (mesh->isShownAsWire()) {
                QStandardItem* item =
                        ITEM(tr("Pointsframe"), Qt::ItemIsUserCheckable,
                             OBJECT_MESH_POINTS);
                item->setCheckable(true);
                item->setCheckState(Qt::Unchecked);
            }
        }
            redraw = true;
            break;

        case OBJECT_MESH_POINTS: {
            ccGenericMesh* mesh =
                    ccHObjectCaster::ToGenericMesh(m_currentObject);
            assert(mesh);
            mesh->showPoints(item->checkState() == Qt::Checked);

            // VTK-backend bridge (same as OBJECT_MESH_WIRE).
            {
                const auto mode =
                        mesh->isShownAsPoints()
                                ? ecvViewRepresentation::RenderMode::Points
                                : ecvViewRepresentation::RenderMode::Surface;
                if (auto* v = ecvViewManager::instance().getEffectiveView()) {
                    auto* rep =
                            ecvRepresentationManager::instance()
                                    .ensureRepresentation(m_currentObject, v);
                    if (rep) {
                        auto props = rep->properties();
                        props.renderMode = mode;
                        rep->setProperties(props);
                    }
                }
            }

            // unchecked wired frame mode
            if (mesh->isShownAsPoints()) {
                QStandardItem* item =
                        ITEM(tr("Wireframe"), Qt::ItemIsUserCheckable,
                             OBJECT_MESH_WIRE);
                item->setCheckable(true);
                item->setCheckState(Qt::Unchecked);
            }
        }
            redraw = true;
            break;
        case OBJECT_MESH_STIPPLING: {
            ccGenericMesh* mesh =
                    ccHObjectCaster::ToGenericMesh(m_currentObject);
            assert(mesh);
            mesh->enableStippling(item->checkState() == Qt::Checked);
        }
            redraw = true;
            break;
        case OBJECT_CLOUD_POINT_GAUSSIAN: {
            bool pgEnabled = item->checkState() == Qt::Checked;
            m_currentObject->setPointGaussianEnabled(pgEnabled);
            setPointGaussianSubPropsEnabled(pgEnabled);
        }
            redraw = true;
            break;
        case OBJECT_CLOUD_POINT_GAUSSIAN_EMISSIVE: {
            m_currentObject->setPointGaussianEmissive(item->checkState() ==
                                                      Qt::Checked);
        }
            redraw = true;
            break;
        case OBJECT_LABEL_DISP_2D: {
            cc2DLabel* label = ccHObjectCaster::To2DLabel(m_currentObject);
            assert(label);
            label->setDisplayedIn2D(item->checkState() == Qt::Checked);
            CC_DRAW_CONTEXT context;
            fillDrawContextFromEffectiveView(context);
            label->update2DLabelView(context);
            label->setRedraw(true);
            refreshActiveDisplayLikeUpdateScreen();
        }
            redraw = true;
            break;
        case OBJECT_LABEL_POINT_LEGEND: {
            cc2DLabel* label = ccHObjectCaster::To2DLabel(m_currentObject);
            assert(label);
            label->displayPointLegend(item->checkState() == Qt::Checked);
            CC_DRAW_CONTEXT context;
            fillDrawContextFromEffectiveView(context);
            label->update2DLabelView(context);
            label->setRedraw(true);
            refreshActiveDisplayLikeUpdateScreen();
        }
            redraw = true;
            break;
        case OBJECT_NAME_IN_3D: {
            m_currentObject->showNameIn3D(item->checkState() == Qt::Checked);
            m_currentObject->setRedrawFlagRecursive(true);
            if (item->checkState() != Qt::Checked) {
                WIDGETS_PARAMETER wpTxt(WIDGETS_TYPE::WIDGET_T2D,
                                        m_currentObject->getViewId());
                ecvGenericGLDisplay* view = const_cast<ecvGenericGLDisplay*>(
                        m_currentObject->getDisplay());
                if (!view) {
                    view = ecvViewManager::instance().getEffectiveView();
                }
                if (view) {
                    wpTxt.context.display = view;
                    view->removeWidgets(wpTxt);
                }
            }
        }
            redraw = true;
            break;
        case OBJECT_SHOW_TRANS_BUFFER_PATH: {
            ccIndexedTransformationBuffer* buffer =
                    ccHObjectCaster::ToTransBuffer(m_currentObject);
            assert(buffer);
            buffer->showPathAsPolyline(item->checkState() == Qt::Checked);
        }
            redraw = true;
            break;
        case OBJECT_SHOW_TRANS_BUFFER_TRIHDERONS: {
            ccIndexedTransformationBuffer* buffer =
                    ccHObjectCaster::ToTransBuffer(m_currentObject);
            assert(buffer);
            buffer->showTriherdons(item->checkState() == Qt::Checked);
        }
            redraw = true;
            break;
        case OBJECT_SENSOR_DRAW_FRUSTUM: {
            ccCameraSensor* sensor =
                    ccHObjectCaster::ToCameraSensor(m_currentObject);
            sensor->drawFrustum(item->checkState() == Qt::Checked);
            { ecvRedrawScope rs({sensor}); }
        }
            redraw = false;
            break;
        case OBJECT_SENSOR_DRAW_FRUSTUM_PLANES: {
            ccCameraSensor* sensor =
                    ccHObjectCaster::ToCameraSensor(m_currentObject);
            sensor->drawFrustumPlanes(item->checkState() == Qt::Checked);
            { ecvRedrawScope rs({sensor}); }
        }
            redraw = false;
            break;
        // ParaView-style View Properties handlers
        case OBJECT_VIEW_CAMERA_ORIENTATION_WIDGET: {
            bool visible = (item->checkState() == Qt::Checked);
            if (auto* view = ecvViewManager::instance().getEffectiveView()) {
                view->toggleCameraOrientationWidget(visible);
            }
            CVLog::Print(
                    QString("[View Properties] Camera Orientation Widget: %1")
                            .arg(visible ? "ON" : "OFF"));
        }
            redraw = false;
            break;
        case OBJECT_VIEW_LIGHT_KIT_INTENSITY: {
            // Light intensity is handled by editor's signal connection
            // The slider/spinbox valueChanged signal triggers the update
            // No action needed here in updateItem
        }
            redraw = false;
            break;
        case OBJECT_VIEW_DATA_AXES_GRID_VISIBLE: {
            // ParaView-style: handled in setEditorData (persistent editor)
            // No action needed here in updateItem
        }
            redraw = false;
            break;
        case OBJECT_PERVIEW_VISIBILITY: {
            if (!m_currentObject) break;
            auto* activeView = ecvViewManager::instance().getEffectiveView();
            if (!activeView) break;
            auto* rep = ecvRepresentationManager::instance().getRepresentation(
                    m_currentObject, activeView);
            if (rep) {
                bool visible = (item->checkState() == Qt::Checked);
                rep->setVisible(visible);
            }
        } break;
        case OBJECT_PERVIEW_OPACITY:
        case OBJECT_PERVIEW_POINT_SIZE:
            // Handled by slot connections
            redraw = false;
            break;
    }

    if (redraw) {
        updateDisplay();
    }
}

void ccPropertiesTreeDelegate::updateDisplay() {
    ccHObject* object = m_currentObject;
    if (!object) return;

    bool objectIsDisplayed = object->isDisplayed();
    if (!objectIsDisplayed) {
        // DGM: point clouds may be mesh vertices of meshes which may depend on
        // several of their parameters
        if (object->isKindOf(CV_TYPES::POINT_CLOUD)) {
            ccHObject* parent = object->getParent();
            if (parent && parent->isKindOf(CV_TYPES::MESH) &&
                parent->isDisplayed())  // specific case: vertices
            {
                object = parent;
                objectIsDisplayed = true;
            }
        }
        // Allows show name toggle on normally non-visible objects to update the
        // screen
        else if (object->isKindOf(CV_TYPES::HIERARCHY_OBJECT)) {
            objectIsDisplayed = true;
        }
        // Octree/KdTree proxies start with setVisible(false) but are drawn
        // when enabled.  Property changes (display level, mode) must still
        // trigger a redraw.
        else if (object->isKindOf(CV_TYPES::POINT_OCTREE) ||
                 object->isKindOf(CV_TYPES::POINT_KDTREE)) {
            if (object->isEnabled()) {
                objectIsDisplayed = true;
            }
        }
        // 2D labels use QPainter overlay in paintGL(); property changes
        // (show 2D panel, show legend) must trigger a VTK widget repaint.
        else if (object->isKindOf(CV_TYPES::LABEL_2D)) {
            if (object->isEnabled()) {
                objectIsDisplayed = true;
            }
        }
        // ccImage renders through VTK 2D overlay; property changes (alpha)
        // must trigger a redraw.
        else if (object->isA(CV_TYPES::IMAGE)) {
            if (object->isEnabled()) {
                objectIsDisplayed = true;
            }
        }
    }

    if (objectIsDisplayed) {
        if (object->isGroup())
            emit ccObjectAndChildrenAppearanceChanged(m_currentObject);
        else
            emit ccObjectAppearanceChanged(m_currentObject);
    }
}

void ccPropertiesTreeDelegate::updateModel() {
    // simply re-fill model!
    fillModel(m_currentObject);
}

// Note: updateSelectionProperties has been removed. Selection properties
// updates are now handled directly by cvFindDataDockWidget.

QMap<QString, QString> ccPropertiesTreeDelegate::getCurrentMeshTexturePathMap()
        const {
    if (!m_currentObject) {
        return QMap<QString, QString>();
    }
    return m_meshTexturePathMaps.value(m_currentObject,
                                       QMap<QString, QString>());
}

void ccPropertiesTreeDelegate::clearMeshTexturePathMap(ccHObject* mesh) {
    if (mesh) {
        m_meshTexturePathMaps.remove(mesh);
    }
}

void ccPropertiesTreeDelegate::scalarFieldChanged(int pos) {
    if (!m_currentObject) return;

    ccPointCloud* cloud = ccHObjectCaster::ToPointCloud(m_currentObject);
    if (cloud && cloud->getCurrentDisplayedScalarFieldIndex() + 1 != pos) {
        cloud->setCurrentDisplayedScalarField(pos - 1);
        cloud->showSF(pos > 0);

        updateCurrentEntity(pos > 0);

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::spawnTextureFileEditor() {
    if (!m_currentObject) return;

    ecvTextureFileSelector* selector =
            dynamic_cast<ecvTextureFileSelector*>(QObject::sender());
    if (!selector) return;

    // get current material
    ccGenericMesh* mesh = ccHObjectCaster::ToGenericMesh(m_currentObject);
    assert(mesh);
    const ccMaterialSet* materialSet = mesh ? mesh->getMaterialSet() : nullptr;
    if (materialSet) {
        // persistent settings
        QString currentPath =
                ecvSettingManager::getValue(ecvPS::LoadFile(),
                                            ecvPS::TextureFilePath(),
                                            ecvFileUtils::defaultDocPath())
                        .toString();
        QString currentOpenDlgFilter =
                ecvSettingManager::getValue(ecvPS::LoadFile(),
                                            ecvPS::SelectedImageInputFilter(),
                                            "*.png")
                        .toString();

        QStringList fileFilters;
        // we grab the list of supported image file formats (reading)
        QList<QByteArray> formats = QImageReader::supportedImageFormats();
        if (formats.empty()) {
            fileFilters << "*.bmp"
                        << "*.png"
                        << "*.jpg"
                        << "Image file (*.*)";
        } else {
            // we convert this list into a proper "filters" string
            for (int i = 0; i < formats.size(); ++i) {
                QString filter = QString("*.%1").arg(formats[i].data());
                fileFilters.append(filter);
            }
            fileFilters.append("Image file (*.*)");
        }

        // dialog options
        QFileDialog::Options dialogOptions = QFileDialog::Options();
        if (!ecvOptions::Instance().useNativeDialogs) {
            dialogOptions |= QFileDialog::DontUseNativeDialog;
        }

        // file choosing dialog
        QString selectedFiles = QFileDialog::getOpenFileName(
                MainWindow::TheInstance(), tr("Open Texture file(s)"),
                currentPath, fileFilters.join(";;"), &currentOpenDlgFilter,
                dialogOptions);

        if (selectedFiles.isEmpty()) return;

        // persistent save last loading parameters
        currentPath = QFileInfo(selectedFiles).absolutePath();
        ecvSettingManager::setValue(ecvPS::LoadFile(), ecvPS::TextureFilePath(),
                                    currentPath);
        ecvSettingManager::setValue(ecvPS::LoadFile(),
                                    ecvPS::SelectedImageInputFilter(),
                                    currentOpenDlgFilter);

        if (QFileInfo(selectedFiles).exists() && mesh) {
            // Add to current mesh's texture path map
            QMap<QString, QString>& texturePathMap =
                    m_meshTexturePathMaps[m_currentObject];
            QString fileName = QFileInfo(selectedFiles).fileName();
            texturePathMap[fileName] = selectedFiles;
            selector->addItem(fileName, selectedFiles);
            selector->setSelectedTexturefile(selectedFiles);
        }

        updateModel();
    }
}

void ccPropertiesTreeDelegate::spawnColorRampEditor() {
    if (!m_currentObject) return;

    ccPointCloud* cloud = ccHObjectCaster::ToPointCloud(m_currentObject);
    assert(cloud);
    ccScalarField* sf =
            (cloud ? static_cast<ccScalarField*>(
                             cloud->getCurrentDisplayedScalarField())
                   : nullptr);
    if (sf) {
        ccColorScaleEditorDialog* editorDialog = new ccColorScaleEditorDialog(
                ccColorScalesManager::GetUniqueInstance(),
                MainWindow::TheInstance(), sf->getColorScale(),
                MainWindow::TheInstance());
        editorDialog->setAssociatedScalarField(sf);
        if (editorDialog->exec()) {
            if (editorDialog->getActiveScale()) {
                sf->setColorScale(editorDialog->getActiveScale());
                updateCurrentEntity();
            }

            // save current scale manager state to persistent settings
            ccColorScalesManager::GetUniqueInstance()->toPersistentSettings();

            updateModel();
        }
    }
}

void ccPropertiesTreeDelegate::textureFileChanged(int pos) {
    if (!m_currentObject) return;

    if (pos < 0) {
        assert(false);
        return;
    }

    ecvTextureFileSelector* selector =
            dynamic_cast<ecvTextureFileSelector*>(QObject::sender());
    if (!selector) return;

    QString textureFilepath = selector->getTexturefilePath(pos);
    if (textureFilepath.isEmpty()) {
        return;
    }

    if (!QFileInfo(textureFilepath).exists()) {
        CVLog::Error(
                tr("Internal error: texture file : %1 doesn't exist anymore!")
                        .arg(textureFilepath));
        return;
    }

    // get current material
    ccGenericMesh* mesh = ccHObjectCaster::ToGenericMesh(m_currentObject);
    assert(mesh);
    const ccMaterialSet* materialSet = mesh ? mesh->getMaterialSet() : nullptr;
    if (materialSet && materialSet->findMaterialByName(
                               QFileInfo(textureFilepath).fileName()) < 0) {
        if (!mesh->updateTextures(CVTools::FromQString(textureFilepath))) {
            CVLog::Warning(
                    "Update Textures failed, please toggle shown material "
                    "first!");
        } else {
            { ecvRedrawScope rs({m_currentObject}); }
        }

        updateModel();
    }
}

void ccPropertiesTreeDelegate::colorScaleChanged(int pos) {
    if (!m_currentObject) return;

    if (pos < 0) {
        assert(false);
        return;
    }

    ccColorScaleSelector* selector =
            dynamic_cast<ccColorScaleSelector*>(QObject::sender());
    if (!selector) return;

    ccColorScale::Shared colorScale = selector->getScale(pos);
    if (!colorScale) {
        CVLog::Error(tr(
                "Internal error: color scale doesn't seem to exist anymore!"));
        return;
    }

    // get current SF
    ccPointCloud* cloud = ccHObjectCaster::ToPointCloud(m_currentObject);
    assert(cloud);
    ccScalarField* sf = cloud ? static_cast<ccScalarField*>(
                                        cloud->getCurrentDisplayedScalarField())
                              : nullptr;
    if (sf && sf->getColorScale() != colorScale) {
        sf->setColorScale(colorScale);

        updateCurrentEntity();
        updateModel();
    }
}

void ccPropertiesTreeDelegate::colorRampStepsChanged(int pos) {
    if (!m_currentObject) return;

    ccPointCloud* cloud = ccHObjectCaster::ToPointCloud(m_currentObject);
    assert(cloud);
    ccScalarField* sf = static_cast<ccScalarField*>(
            cloud->getCurrentDisplayedScalarField());
    if (sf && sf->getColorRampSteps() != static_cast<unsigned>(pos)) {
        sf->setColorRampSteps(static_cast<unsigned>(pos));
        updateCurrentEntity();
    }
}

void ccPropertiesTreeDelegate::octreeDisplayModeChanged(int pos) {
    if (!m_currentObject) return;
    QComboBox* comboBox = dynamic_cast<QComboBox*>(QObject::sender());
    if (!comboBox) return;

    ccOctree* octree = ccHObjectCaster::ToOctree(m_currentObject);
    assert(octree);

    int mode = comboBox->itemData(pos, Qt::UserRole).toInt();
    if (octree->getDisplayMode() != mode) {
        octree->setDisplayMode(static_cast<ccOctree::DisplayMode>(mode));

        ccOctreeProxy* octreeProxy =
                ccHObjectCaster::ToOctreeProxy(m_currentObject);
        if (octreeProxy) {
            octreeProxy->setForceRedrawRecursive(true);
        }

        updateDisplay();
        // Property edits (opacity/color/visibility) are carried by actor /
        // composite block attributes — no geometry rebuild needed. Forcing a
        // redraw here re-converted all aggregated leaves on every property
        // change (multi-second stalls on massive imports).
        MainWindow::TheInstance()->refreshObject(m_currentObject, false, false);
        updateModel();
    }
}

void ccPropertiesTreeDelegate::octreeDisplayedLevelChanged(int val) {
    if (!m_currentObject) return;

    ccOctree* octree = ccHObjectCaster::ToOctree(m_currentObject);
    assert(octree);

    if (octree->getDisplayedLevel() != val)  // to avoid infinite loops!
    {
        octree->setDisplayedLevel(val);

        ccOctreeProxy* octreeProxy =
                ccHObjectCaster::ToOctreeProxy(m_currentObject);
        if (octreeProxy) {
            octreeProxy->setForceRedrawRecursive(true);
        }

        updateDisplay();
        // Property edits (opacity/color/visibility) are carried by actor /
        // composite block attributes — no geometry rebuild needed. Forcing a
        // redraw here re-converted all aggregated leaves on every property
        // change (multi-second stalls on massive imports).
        MainWindow::TheInstance()->refreshObject(m_currentObject, false, false);

        // record item role to force the scroll focus (see 'createEditor').
        m_lastFocusItemRole = OBJECT_OCTREE_LEVEL;

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::circleResolutionChanged(int val) {
    if (!m_currentObject) {
        return;
    }

    ccCircle* circle = ccHObjectCaster::ToCircle(m_currentObject);
    assert(circle);
    if (!circle) return;

    if (circle->getResolution() != static_cast<unsigned int>(val)) {
        bool wasVisible = circle->isVisible();
        circle->setResolution(val);
        circle->setVisible(wasVisible);

        updateCurrentEntity();

        // record item role to force the scroll focus (see 'createEditor').
        m_lastFocusItemRole = OBJECT_CIRCLE_RESOLUTION;

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::circleRadiusChanged(double val) {
    if (!m_currentObject) return;

    ccCircle* circle = ccHObjectCaster::ToCircle(m_currentObject);
    assert(circle);
    if (!circle) return;

    if (circle->getRadius() != val) {
        bool wasVisible = circle->isVisible();
        circle->setRadius(val);
        circle->setVisible(wasVisible);

        updateCurrentEntity();

        // record item role to force the scroll focus (see 'createEditor').
        m_lastFocusItemRole = OBJECT_CIRCLE_RADIUS;

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::discRadiusChanged(double val) {
    if (!m_currentObject) return;

    ccDisc* disc = ccHObjectCaster::ToDisc(m_currentObject);
    assert(disc);
    if (!disc) return;

    PointCoordinateType radius = static_cast<PointCoordinateType>(val);
    if (disc->getRadius() != radius) {
        disc->setRadius(radius);

        updateCurrentEntity();

        // record item role to force the scroll focus (see 'createEditor').
        m_lastFocusItemRole = OBJECT_DISC_RADIUS;
        updateModel();
    }
}

void ccPropertiesTreeDelegate::primitivePrecisionChanged(int val) {
    if (!m_currentObject) return;

    ccGenericPrimitive* primitive =
            ccHObjectCaster::ToPrimitive(m_currentObject);
    assert(primitive);

    if (primitive->getDrawingPrecision() != static_cast<unsigned int>(val)) {
        bool wasVisible = primitive->isVisible();
        primitive->setDrawingPrecision(static_cast<unsigned>(val));
        primitive->setVisible(wasVisible);

        updateCurrentEntity();

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::sphereRadiusChanged(double val) {
    if (!m_currentObject) return;

    ccSphere* sphere = ccHObjectCaster::ToSphere(m_currentObject);
    assert(sphere);

    PointCoordinateType radius = static_cast<PointCoordinateType>(val);
    if (sphere->getRadius() != radius) {
        bool wasVisible = sphere->isVisible();
        sphere->setRadius(radius);
        sphere->setVisible(wasVisible);

        updateCurrentEntity();

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::coneHeightChanged(double val) {
    if (!m_currentObject) return;

    ccCone* cone = ccHObjectCaster::ToCone(m_currentObject);
    assert(cone);

    PointCoordinateType height = static_cast<PointCoordinateType>(val);
    if (cone->getHeight() != height) {
        bool wasVisible = cone->isVisible();
        cone->setHeight(height);
        cone->setVisible(wasVisible);

        updateCurrentEntity();

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::coneBottomRadiusChanged(double val) {
    if (!m_currentObject) return;

    ccCone* cone = ccHObjectCaster::ToCone(m_currentObject);
    assert(cone);

    PointCoordinateType radius = static_cast<PointCoordinateType>(val);
    if (cone->getBottomRadius() != radius) {
        bool wasVisible = cone->isVisible();
        cone->setBottomRadius(radius);  // works for both the bottom and top
                                        // radii for cylinders!
        cone->setVisible(wasVisible);

        updateCurrentEntity();

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::coneTopRadiusChanged(double val) {
    if (!m_currentObject) return;

    ccCone* cone = ccHObjectCaster::ToCone(m_currentObject);
    assert(cone);

    PointCoordinateType radius = static_cast<PointCoordinateType>(val);
    if (cone->getTopRadius() != radius) {
        bool wasVisible = cone->isVisible();
        cone->setTopRadius(radius);  // works for both the bottom and top radii
                                     // for cylinders!
        cone->setVisible(wasVisible);

        updateCurrentEntity();

        // we must also reset the properties display!
        updateModel();
    }
}

void ccPropertiesTreeDelegate::imageAlphaChanged(int val) {
    ccImage* image = ccHObjectCaster::ToImage(m_currentObject);

    float alpha = val / 255.0f;
    if (image && image->getAlpha() != alpha) {
        image->setAlpha(alpha);
        if (auto* view = ecvViewManager::instance().getEffectiveView()) {
            PROPERTY_PARAM param(image, static_cast<double>(alpha));
            param.entityType = ENTITY_TYPE::ECV_IMAGE;
            param.viewId = image->getViewId();
            param.viewport = 0;
            view->changeEntityProperties(param);
            view->renderScene();
        }
    }
}

ecvGenericGLDisplay* ccPropertiesTreeDelegate::applyOpacityPreview(int val) {
    if (!m_currentObject) {
        return nullptr;
    }

    const float opacity = val / 100.0f;
    auto* defaultView = ecvViewManager::instance().getEffectiveView();

    if (isOpacityComposite(m_currentObject)) {
        return applyOpacityToVtkOnly(m_currentObject, opacity, defaultView);
    }

    if (!isOpacityRenderable(m_currentObject)) {
        return nullptr;
    }

    PROPERTY_PARAM param(m_currentObject, static_cast<double>(opacity));
    param.entityType = opacityEntityType(m_currentObject);
    param.viewId = m_currentObject->getViewId();
    param.viewport = 0;

    ecvGenericGLDisplay* targetView =
            const_cast<ecvGenericGLDisplay*>(m_currentObject->getDisplay());
    if (!targetView) {
        targetView = defaultView;
    }
    if (targetView) {
        targetView->changeEntityProperties(param);
    }
    return targetView;
}

ecvGenericGLDisplay* ccPropertiesTreeDelegate::applyOpacityValue(int val) {
    ecvGenericGLDisplay* previewView = nullptr;
    if (!m_currentObject) {
        return previewView;
    }

    // Convert slider value [0, 100] to opacity [0.0, 1.0]
    float opacity = val / 100.0f;

    if (isOpacityComposite(m_currentObject)) {
        auto* folderView = ecvViewManager::instance().getEffectiveView();
        std::function<void(ccHObject*, float)> applyOpacityRecursive =
                [&applyOpacityRecursive, folderView, &previewView](
                        ccHObject* obj, float op) {
                    if (!obj || !obj->isEnabled()) return;

                    if (ownsAppearanceActor(obj)) {
                        if (std::abs(obj->getOpacity() - op) >= 0.001f) {
                            if (folderView) {
                                auto* rep = ecvRepresentationManager::instance()
                                                    .ensureRepresentation(
                                                            obj, folderView);
                                if (rep) {
                                    auto props = rep->properties();
                                    props.opacity = op;
                                    rep->setProperties(props);
                                }
                            }

                            obj->setOpacity(op);

                            PROPERTY_PARAM param(obj, static_cast<double>(op));
                            param.entityType = opacityEntityType(obj);
                            param.viewId = obj->getViewId();
                            param.viewport = 0;

                            ecvGenericGLDisplay* objView =
                                    const_cast<ecvGenericGLDisplay*>(
                                            obj->getDisplay());
                            if (!objView) {
                                objView = folderView;
                            }
                            if (objView) {
                                objView->changeEntityProperties(param);
                                previewView = objView;
                            }
                        }
                    }

                    for (unsigned i = 0; i < obj->getChildrenNumber(); ++i) {
                        applyOpacityRecursive(obj->getChild(i), op);
                    }
                };

        applyOpacityRecursive(m_currentObject, opacity);
        // Persist the facet's own opacity too: the slider readback averages
        // the container + descendants, and the facet itself owns no actor.
        if (m_currentObject->isKindOf(CV_TYPES::FACET)) {
            m_currentObject->setOpacity(opacity);
        }
        if (!previewView) {
            previewView = folderView;
        }

        CVLog::PrintVerbose(
                QString("[ccPropertiesTreeDelegate::applyOpacityValue] "
                        "Set opacity to %1 for folder '%2' and all renderable "
                        "children")
                        .arg(opacity)
                        .arg(m_currentObject->getName()));
    } else {
        if (std::abs(m_currentObject->getOpacity() - opacity) < 0.001f) {
            return previewView;
        }

        auto* activeView = ecvViewManager::instance().getEffectiveView();
        if (activeView) {
            auto* rep =
                    ecvRepresentationManager::instance().ensureRepresentation(
                            m_currentObject, activeView);
            if (rep) {
                auto props = rep->properties();
                props.opacity = opacity;
                rep->setProperties(props);
            }
        }

        m_currentObject->setOpacity(opacity);

        PROPERTY_PARAM param(m_currentObject, static_cast<double>(opacity));
        param.entityType = opacityEntityType(m_currentObject);
        param.viewId = m_currentObject->getViewId();
        param.viewport = 0;

        ecvGenericGLDisplay* targetView =
                const_cast<ecvGenericGLDisplay*>(m_currentObject->getDisplay());
        if (!targetView) {
            targetView = ecvViewManager::instance().getEffectiveView();
        }
        if (targetView) {
            targetView->changeEntityProperties(param);
            previewView = targetView;
        }

        CVLog::PrintVerbose(
                QString("[ccPropertiesTreeDelegate::applyOpacityValue] "
                        "Set opacity to %1 for object '%2'")
                        .arg(opacity)
                        .arg(m_currentObject->getName()));
    }

    return previewView;
}

void ccPropertiesTreeDelegate::opacityChanged(int val) {
    if (!m_currentObject) {
        return;
    }

    // ParaView-style live preview: VTK actor only + coalesced render.
    m_pendingOpacityValue = val;
    m_lastPreviewView = applyOpacityPreview(val);
    m_viewPropertyRenderTimer.start();
}

void ccPropertiesTreeDelegate::opacityCommit() {
    m_viewPropertyRenderTimer.stop();
    if (!m_currentObject) {
        m_pendingOpacityValue = -1;
        m_lastPreviewView = nullptr;
        return;
    }

    if (m_pendingOpacityValue >= 0) {
        applyOpacityValue(m_pendingOpacityValue);
    }
    refreshActiveDisplayLikeUpdateScreen();
    m_pendingOpacityValue = -1;
    m_lastPreviewView = nullptr;
}

void ccPropertiesTreeDelegate::perViewOpacityChanged(int val) {
    if (!m_currentObject) return;
    auto* activeView = ecvViewManager::instance().getEffectiveView();
    if (!activeView) return;
    auto* rep = ecvRepresentationManager::instance().getRepresentation(
            m_currentObject, activeView);
    if (!rep) return;

    auto props = rep->properties();
    props.opacity = static_cast<float>(val) / 100.0f;
    rep->setProperties(props);
    emit ccObjectAppearanceChanged(m_currentObject);
}

void ccPropertiesTreeDelegate::perViewPointSizeChanged(int val) {
    if (!m_currentObject) return;
    auto* activeView = ecvViewManager::instance().getEffectiveView();
    if (!activeView) return;
    auto* rep = ecvRepresentationManager::instance().getRepresentation(
            m_currentObject, activeView);
    if (!rep) return;

    auto props = rep->properties();
    props.pointSize = static_cast<float>(val);
    rep->setProperties(props);
    emit ccObjectAppearanceChanged(m_currentObject);
}

void ccPropertiesTreeDelegate::applyImageViewport() {
    if (!m_currentObject) return;

    ccImage* image = ccHObjectCaster::ToImage(m_currentObject);
    assert(image);

    if (image->getAssociatedSensor() &&
        image->getAssociatedSensor()->applyViewport()) {
        CVLog::Print("[ApplyImageViewport] Viewport applied");
    }
}

void ccPropertiesTreeDelegate::applySensorViewport() {
    if (!m_currentObject) return;

    ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
    assert(sensor);

    if (sensor->applyViewport()) {
        CVLog::PrintDebug(tr("[ApplySensorViewport] Viewport applied"));
    }
}

void ccPropertiesTreeDelegate::applyLabelViewport() {
    if (!m_currentObject) return;

    cc2DViewportObject* viewport =
            ccHObjectCaster::To2DViewportObject(m_currentObject);
    assert(viewport);

    if (auto* v = ecvViewManager::instance().getEffectiveView()) {
        const auto& p = viewport->getParameters();
        CVLog::Print(QString("[applyLabelViewport] '%1' → view=%2 "
                             "persp=%3 objCentered=%4 fov=%5 pixelSize=%6 "
                             "focalDist=%7")
                             .arg(viewport->getName())
                             .arg(v->getUniqueID())
                             .arg(p.perspectiveView)
                             .arg(p.objectCenteredView)
                             .arg(p.fov_deg)
                             .arg(p.pixelSize, 0, 'f', 6)
                             .arg(p.getFocalDistance(), 0, 'f', 3));
        v->setViewportParameters(p);
    }
    refreshActiveDisplayLikeUpdateScreen();
}

void ccPropertiesTreeDelegate::updateLabelViewport() {
    if (!m_currentObject) return;

    cc2DViewportObject* viewport =
            ccHObjectCaster::To2DViewportObject(m_currentObject);
    assert(viewport);

    if (auto* v = ecvViewManager::instance().getEffectiveView()) {
        viewport->setParameters(v->getViewportParameters());
    }
    CVLog::Print(tr("Viewport '%1' has been updated").arg(viewport->getName()));
}

void ccPropertiesTreeDelegate::sensorScaleChanged(double val) {
    if (!m_currentObject) return;

    ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
    assert(sensor);

    if (sensor &&
        sensor->getGraphicScale() != static_cast<PointCoordinateType>(val)) {
        sensor->setGraphicScale(static_cast<PointCoordinateType>(val));
        updateCurrentEntity();
    }
}

void ccPropertiesTreeDelegate::coordinateSystemDisplayScaleChanged(double val) {
    if (!m_currentObject) {
        return;
    }

    ccCoordinateSystem* cs =
            ccHObjectCaster::ToCoordinateSystem(m_currentObject);
    assert(cs);

    if (cs && cs->getDisplayScale() != static_cast<PointCoordinateType>(val)) {
        cs->setDisplayScale(static_cast<PointCoordinateType>(val));
        updateDisplay();
    }
}

void ccPropertiesTreeDelegate::sensorUncertaintyChanged() {
    if (!m_currentObject) return;

    QLineEdit* lineEdit = qobject_cast<QLineEdit*>(QObject::sender());
    if (!lineEdit) {
        assert(false);
        return;
    }

    ccGBLSensor* sensor = ccHObjectCaster::ToGBLSensor(m_currentObject);
    assert(sensor);

    PointCoordinateType uncertainty =
            static_cast<PointCoordinateType>(lineEdit->text().toDouble());
    if (sensor && sensor->getUncertainty() != uncertainty) {
        sensor->setUncertainty(uncertainty);
    }
}

void ccPropertiesTreeDelegate::sensorIndexChanged(double val) {
    if (!m_currentObject) return;

    ccSensor* sensor = ccHObjectCaster::ToSensor(m_currentObject);
    assert(sensor);

    if (sensor && sensor->getActiveIndex() != val) {
        sensor->setActiveIndex(val);
        updateCurrentEntity();
    }
}

void ccPropertiesTreeDelegate::trihedronsScaleChanged(double val) {
    if (!m_currentObject) return;

    ccIndexedTransformationBuffer* buffer =
            ccHObjectCaster::ToTransBuffer(m_currentObject);
    assert(buffer);

    if (buffer && buffer->triherdonsDisplayScale() != static_cast<float>(val)) {
        buffer->setTriherdonsDisplayScale(static_cast<float>(val));
        if (buffer->triherdonsShown()) {
            updateCurrentEntity();
        }
    }
}

void ccPropertiesTreeDelegate::cloudPointSizeChanged(int size) {
    if (!m_currentObject) return;

    ccGenericPointCloud* cloud =
            ccHObjectCaster::ToGenericPointCloud(m_currentObject);
    assert(cloud);

    if (cloud && cloud->getPointSize() != size) {
        cloud->setPointSize(static_cast<unsigned>(size));
        updateCurrentEntity(false);
    }
}

void ccPropertiesTreeDelegate::cloudPointGaussianRadiusChanged(double radius) {
    if (!m_currentObject) return;

    if (m_currentObject->pointGaussianRadius() != radius) {
        m_currentObject->setPointGaussianRadius(radius);
        updateCurrentEntity(false);
    }
}

void ccPropertiesTreeDelegate::cloudPointGaussianPresetChanged(int preset) {
    if (!m_currentObject) return;

    if (m_currentObject->pointGaussianShaderPreset() != preset) {
        m_currentObject->setPointGaussianShaderPreset(preset);
        updateCurrentEntity(false);
    }
}

void ccPropertiesTreeDelegate::setPointGaussianSubPropsEnabled(bool enabled) {
    if (!m_model) return;
    static const CC_PROPERTY_ROLE subRoles[] = {
            OBJECT_CLOUD_POINT_GAUSSIAN_PRESET,
            OBJECT_CLOUD_POINT_GAUSSIAN_RADIUS,
            OBJECT_CLOUD_POINT_GAUSSIAN_EMISSIVE,
    };
    for (int row = 0; row < m_model->rowCount(); ++row) {
        QStandardItem* valItem = m_model->item(row, 1);
        if (!valItem) continue;
        QVariant roleVar = valItem->data();
        if (!roleVar.isValid()) continue;
        int role = roleVar.toInt();
        for (auto sr : subRoles) {
            if (role == sr) {
                QStandardItem* labelItem = m_model->item(row, 0);
                if (labelItem) {
                    Qt::ItemFlags lf = labelItem->flags();
                    lf = enabled ? (lf | Qt::ItemIsEnabled)
                                 : (lf & ~Qt::ItemIsEnabled);
                    labelItem->setFlags(lf);
                }
                Qt::ItemFlags vf = valItem->flags();
                vf = enabled ? (vf | Qt::ItemIsEnabled)
                             : (vf & ~Qt::ItemIsEnabled);
                valItem->setFlags(vf);

                QModelIndex editorIdx = m_model->index(row, 1);
                QWidget* editor =
                        qobject_cast<QWidget*>(m_view->indexWidget(editorIdx));
                if (editor) editor->setEnabled(enabled);
                break;
            }
        }
    }
}

void ccPropertiesTreeDelegate::polyineWidthChanged(int size) {
    if (!m_currentObject) return;

    ccPolyline* polyline = ccHObjectCaster::ToPolyline(m_currentObject);
    cloudViewer::geometry::LineSet* lineSet =
            polyline ? nullptr : ccHObjectCaster::ToLineSet(m_currentObject);

    if (polyline &&
        polyline->getWidth() != static_cast<PointCoordinateType>(size)) {
        polyline->setWidth(static_cast<PointCoordinateType>(size));
        updateCurrentEntity(false);
    } else if (lineSet &&
               lineSet->getWidth() != static_cast<PointCoordinateType>(size)) {
        lineSet->setWidth(static_cast<PointCoordinateType>(size));
        updateCurrentEntity(false);
    }
}

void ccPropertiesTreeDelegate::coordinateSystemAxisWidthChanged(int size) {
    if (!m_currentObject) {
        return;
    }

    ccCoordinateSystem* cs =
            ccHObjectCaster::ToCoordinateSystem(m_currentObject);
    assert(cs);

    if (cs && cs->getAxisWidth() != static_cast<PointCoordinateType>(size)) {
        cs->setAxisWidth(static_cast<PointCoordinateType>(size));
        updateDisplay();
    }
}

void ccPropertiesTreeDelegate::objectDisplayIndexChanged(int index) {
    if (!m_currentObject) return;

    auto* comboBox = qobject_cast<QComboBox*>(sender());
    if (!comboBox || index < 0) return;

    int viewID = comboBox->itemData(index).toInt();

    if (viewID < 0) {
        auto* oldDisplay = m_currentObject->getDisplay();
        if (oldDisplay) {
            ecvViewManager::instance().detachEntityFromView(m_currentObject,
                                                            oldDisplay);
        }
        m_currentObject->clearAllDisplays_recursive();
        if (oldDisplay) oldDisplay->redraw(false, true);
        return;
    }

    ecvGenericGLDisplay* targetDisplay =
            ecvViewManager::instance().findView(viewID);
    if (!targetDisplay) return;

    auto* oldDisplay = m_currentObject->getDisplay();
    if (oldDisplay == targetDisplay) return;

    ecvViewManager::instance().moveEntityToView(m_currentObject, targetDisplay);

    ccBBox bb = m_currentObject->getDisplayBB_recursive(false, targetDisplay);
    if (bb.isValid()) {
        auto* viewObject = dynamic_cast<QObject*>(targetDisplay);
        QTimer::singleShot(0, viewObject, [targetDisplay, bb]() {
            QTimer::singleShot(50, [targetDisplay, bb]() {
                if (targetDisplay) {
                    targetDisplay->updateConstellationCenterAndZoom(&bb);
                }
            });
        });
    }
}

void ccPropertiesTreeDelegate::colorSourceChanged(const QString& source) {
    if (!m_currentObject) return;

    bool appearanceChanged = false;

    if (source == s_noneString) {
        appearanceChanged =
                m_currentObject->colorsShown() || m_currentObject->sfShown();
        m_currentObject->showColors(false);
        m_currentObject->showSF(false);
        if (appearanceChanged) {
            m_currentObject->setRedrawFlagRecursive(true);
        }
    } else if (source == s_rgbColor) {
        appearanceChanged =
                !m_currentObject->colorsShown() || m_currentObject->sfShown();
        m_currentObject->showColors(true);
        m_currentObject->showSF(false);
        if (m_currentObject->hasColors() &&
            !m_currentObject->isColorOverridden()) {
            m_currentObject->setRedrawFlagRecursive(true);
        }
    } else if (source == s_sfColor) {
        appearanceChanged =
                m_currentObject->colorsShown() || !m_currentObject->sfShown();
        m_currentObject->showColors(false);
        m_currentObject->showSF(true);
        if (appearanceChanged) {
            m_currentObject->setRedrawFlagRecursive(true);
        }
    } else {
        CVLog::Warning(QString("unsupported source type [%1]").arg(source));
    }

    if (appearanceChanged) {
        updateDisplay();
    } else {
        m_currentObject->setRedrawFlagRecursive(true);
        m_currentObject->redrawDisplay();
    }
}

void ccPropertiesTreeDelegate::updateCurrentEntity(bool redraw /* = true*/) {
    m_currentObject->setRedrawFlagRecursive(redraw);
    updateDisplay();
}

// ParaView-style View Properties implementation

void ccPropertiesTreeDelegate::applyLightIntensityPreview(double intensity) {
    auto* view = ecvViewManager::instance().getEffectiveView();
    if (!view || !m_currentObject) {
        return;
    }

    if (isOpacityComposite(m_currentObject)) {
        m_lastPreviewView = applyLightIntensityToObjects(
                m_currentObject, intensity, view, false);
        return;
    }

    if (isOpacityRenderable(m_currentObject)) {
        const QString viewID = m_currentObject->getViewId();
        if (!viewID.isEmpty()) {
            view->setObjectLightIntensity(viewID, intensity, false);
            m_lastPreviewView = view;
            return;
        }
    }

    view->setLightIntensity(intensity);
    m_lastPreviewView = view;
}

void ccPropertiesTreeDelegate::applyLightIntensityValue(double intensity) {
    auto* view = ecvViewManager::instance().getEffectiveView();
    if (!view || !m_currentObject) {
        return;
    }

    if (isOpacityComposite(m_currentObject)) {
        applyLightIntensityToObjects(m_currentObject, intensity, view, false);
        return;
    }

    if (isOpacityRenderable(m_currentObject)) {
        const QString viewID = m_currentObject->getViewId();
        if (!viewID.isEmpty()) {
            view->setObjectLightIntensity(viewID, intensity, false);
            return;
        }
    }

    view->setLightIntensity(intensity);
}

void ccPropertiesTreeDelegate::lightIntensityChanged(double intensity) {
    if (!m_currentObject) {
        return;
    }

    m_pendingLightIntensity = intensity;
    applyLightIntensityPreview(intensity);
    m_viewPropertyRenderTimer.start();
}

void ccPropertiesTreeDelegate::lightIntensityCommit() {
    m_viewPropertyRenderTimer.stop();
    if (!m_currentObject) {
        m_pendingLightIntensity = -1.0;
        m_lastPreviewView = nullptr;
        return;
    }

    if (m_pendingLightIntensity >= 0.0) {
        applyLightIntensityValue(m_pendingLightIntensity);
    }
    refreshActiveDisplayLikeUpdateScreen();
    m_pendingLightIntensity = -1.0;
    m_lastPreviewView = nullptr;
}

void ccPropertiesTreeDelegate::dataAxesGridEditRequested() {
    // Get viewID from current object
    if (!m_currentObject) {
        return;
    }

    QString viewID = m_currentObject->getViewId();
    if (viewID.isEmpty()) {
        return;
    }

    auto* viewForGrid = ecvViewManager::instance().getEffectiveView();
    if (!viewForGrid) {
        return;
    }

    // Create and show dialog with current properties
    ecvAxesGridDialog dialog(tr("Data Axes Grid Properties"), m_view);

    // Get current properties from backend (using struct-based interface)
    AxesGridProperties props;

    try {
        viewForGrid->getDataAxesGridProperties(viewID, props);
    } catch (const std::exception& e) {
        CVLog::Warning(
                QString("[Data Axes Grid] Exception getting properties: %1")
                        .arg(e.what()));
        props = AxesGridProperties();
    } catch (...) {
        CVLog::Warning("[Data Axes Grid] Unknown exception getting properties");
        props = AxesGridProperties();
    }

    // Set current values in dialog from backend
    try {
        // Clamp color values to valid range [0, 255]
        int r = std::max(0, std::min(255, static_cast<int>(props.color.x)));
        int g = std::max(0, std::min(255, static_cast<int>(props.color.y)));
        int b = std::max(0, std::min(255, static_cast<int>(props.color.z)));
        dialog.setColor(QColor::fromRgb(r, g, b));

        // Set all properties from backend
        dialog.setLineWidth(props.lineWidth);
        dialog.setOpacity(props.opacity);
        dialog.setShowLabels(props.showLabels);
        dialog.setShowGrid(props.showGrid);
        dialog.setXTitle(props.xTitle);
        dialog.setYTitle(props.yTitle);
        dialog.setZTitle(props.zTitle);
        dialog.setXAxisUseCustomLabels(props.xUseCustomLabels);
        dialog.setYAxisUseCustomLabels(props.yUseCustomLabels);
        dialog.setZAxisUseCustomLabels(props.zUseCustomLabels);
        dialog.setXAxisCustomLabels(props.xCustomLabels);
        dialog.setYAxisCustomLabels(props.yCustomLabels);
        dialog.setZAxisCustomLabels(props.zCustomLabels);
        dialog.setUseCustomBounds(props.useCustomBounds);

        // Set custom bounds values (FIX: These were missing!)
        dialog.setXMin(props.xMin);
        dialog.setXMax(props.xMax);
        dialog.setYMin(props.yMin);
        dialog.setYMax(props.yMax);
        dialog.setZMin(props.zMin);
        dialog.setZMax(props.zMax);
    } catch (const std::exception& e) {
        CVLog::Warning(QString("[Data Axes Grid] Exception setting dialog "
                               "properties: %1")
                               .arg(e.what()));
    } catch (...) {
        CVLog::Warning(
                "[Data Axes Grid] Unknown exception setting dialog properties");
    }

    // Lambda for applying properties (used by both Apply and OK buttons)
    auto applyProperties = [&]() {
        // Use the new struct-based interface (cleaner API)
        AxesGridProperties props;

        // Get all values from dialog
        QColor dialogColor = dialog.getGridColor();
        props.visible = true;  // Auto-enable when editing (ParaView-style)
        props.color = CCVector3(dialogColor.red(), dialogColor.green(),
                                dialogColor.blue());
        props.lineWidth = dialog.getLineWidth();
        // Keep spacing and subdivisions from backend (not exposed in dialog
        // yet) props.spacing and props.subdivisions already set from
        // getDataAxesGridProperties
        props.showLabels = dialog.getShowLabels();
        props.opacity = dialog.getOpacity();

        // Extended properties
        props.showGrid = dialog.getShowGrid();
        props.xTitle = dialog.getXTitle();
        props.yTitle = dialog.getYTitle();
        props.zTitle = dialog.getZTitle();
        props.xUseCustomLabels = dialog.getXAxisUseCustomLabels();
        props.yUseCustomLabels = dialog.getYAxisUseCustomLabels();
        props.zUseCustomLabels = dialog.getZAxisUseCustomLabels();
        props.useCustomBounds = dialog.getUseCustomBounds();

        // Custom labels (ParaView-style)
        props.xCustomLabels = dialog.getXAxisCustomLabels();
        props.yCustomLabels = dialog.getYAxisCustomLabels();
        props.zCustomLabels = dialog.getZAxisCustomLabels();

        // Custom bounds values (FIX: These were missing!)
        props.xMin = dialog.getXMin();
        props.xMax = dialog.getXMax();
        props.yMin = dialog.getYMin();
        props.yMax = dialog.getYMax();
        props.zMin = dialog.getZMin();
        props.zMax = dialog.getZMax();

        // Apply using clean struct-based interface
        if (auto* view = ecvViewManager::instance().getEffectiveView()) {
            view->setDataAxesGridProperties(viewID, props);
        }
        refreshActiveDisplayLikeUpdateScreen();
    };

    // Connect Apply button for real-time preview (ParaView-style)
    connect(&dialog, &ecvAxesGridDialog::applyRequested, this, applyProperties);

    // Show non-modal dialog (allows moving and interacting with scene)
    dialog.show();

    // Wait for dialog to close
    int result = dialog.exec();

    // Apply on OK (final confirmation)
    if (result == QDialog::Accepted) {
        applyProperties();
    }
}
