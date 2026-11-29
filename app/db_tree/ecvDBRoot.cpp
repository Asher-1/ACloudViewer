// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "ecvDBRoot.h"

// Qt
#include <QtCompat.h>

#include <QApplication>
#include <QDateTime>
#include <QDir>
#include <QHash>
#include <QHeaderView>
#include <QInputDialog>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QSet>
#include <QSettings>
#include <QStandardItemModel>
#include <QTimer>
#include <QTreeView>

// LOCAL
#include "MainWindow.h"
#include "ecvProgressDialog.h"
#include "ecvPropertiesTreeDelegate.h"
#include "ecvSelectChildrenDlg.h"

#ifdef USE_VTK_BACKEND
#include <Tools/SelectionTools/cvSelectionHighlighter.h>
#include <Tools/SelectionTools/cvSelectionToolController.h>
#include <Tools/SelectionTools/cvViewSelectionManager.h>
#endif

// CV_CORE_LIB
#include <CVLog.h>
#include <CVMiscTools.h>

// CV_DB_LIB
#include <ecv2DLabel.h>
#include <ecv2DViewportLabel.h>
#include <ecvDisplayTools.h>
#include <ecvDisplayTypes.h>
#include <ecvEntityAddRemoveCommand.h>
#include <ecvFacet.h>
#include <ecvGBLSensor.h>
#include <ecvGenericGLDisplay.h>
#include <ecvGenericPointCloud.h>
#include <ecvGenericPrimitive.h>
#include <ecvHObject.h>
#include <ecvHObjectCaster.h>
#include <ecvImage.h>
#include <ecvMaterialSet.h>
#include <ecvMesh.h>
#include <ecvPlane.h>
#include <ecvPointCloud.h>
#include <ecvPolyline.h>
#include <ecvPropertyChangeCommand.h>
#include <ecvRedrawScope.h>
#include <ecvRepresentationManager.h>
#include <ecvScalarField.h>
#include <ecvScalarFieldEditCommand.h>
#include <ecvUndoManager.h>
#include <ecvViewManager.h>
#include <ecvViewRepresentation.h>

// common
#include <ecvPickOneElementDlg.h>

// system
#include <algorithm>
#include <cassert>
#include <cstring>

// Minimum width of the left column of the properties tree view
static const int c_propViewLeftColumnWidth = 115;

// test whether a cloud can be deleted or moved
static bool CanDetachCloud(const ccHObject* obj) {
    if (!obj) {
        assert(false);
        return false;
    }

    ccHObject* parent = obj->getParent();
    if (!parent) {
        assert(false);
        return true;
    }

    // can't delete the vertices of a mesh or the verties of a polyline
    bool blocked =
            ((parent->isKindOf(CV_TYPES::MESH) &&
              (ccHObjectCaster::ToGenericMesh(parent)->getAssociatedCloud() ==
               obj)) ||
             (parent->isKindOf(CV_TYPES::POLY_LINE) &&
              (dynamic_cast<ccPointCloud*>(ccHObjectCaster::ToPolyline(parent)
                                                   ->getAssociatedCloud()) ==
               obj)));

    return !blocked;
}

class DBRootIcons {
public:
    const QIcon& icon(CV_CLASS_ENUM id, bool locked) {
        if (mIconMap.isEmpty()) {
            init();
        }

        if (!mIconMap.contains(id)) {
            return (locked ? mDefaultIcons.second : mDefaultIcons.first);
        }

        const int index = mIconMap[id];
        const IconPair& icons = mIconList[index];

        if (!locked) {
            return icons.first;
        }

        // If we don't have a locked icon for this class, return the unlocked
        // one
        return (icons.second.isNull() ? icons.first : icons.second);
    }

private:
    using IconPair =
            QPair<QIcon, QIcon>;  // unlocked icon, locked icon (if any)
    using IconPairList = QVector<IconPair>;
    using IconMap = QMap<CV_CLASS_ENUM, int>;

    void init() {
        // Special case for default - no icon in general, but a lock if locked
        mDefaultIcons = {
                {},
                QIcon(QStringLiteral(
                        ":/Resources/images/svg/db/dbLockSymbol.svg"))};

        const int hObjectIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbHObjectSymbol.svg")),
                 QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                      "dbHObjectSymbolLocked.svg"))});

        const int cloudIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbCloudSymbol.svg")),
                 QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                      "dbCloudSymbolLocked.svg"))});

        const int geomIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbMiscGeomSymbol.svg")),
                 QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                      "dbMiscGeomSymbolLocked.svg"))});

        const int meshIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbMeshSymbol.svg")),
                 QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbMeshSymbolLocked.svg"))});

        const int subMeshIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbSubMeshSymbol.svg")),
                 QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                      "dbSubMeshSymbolLocked.svg"))});

        const int polyLineIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbPolylineSymbol.svg")),
                 {}});

        const int lineSetIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbPolylineSymbol.svg")),
                 {}});

        const int circleIndex = mIconList.count();
        mIconList.append({QIcon(QStringLiteral(
                                  ":/Resources/images/svg/db/dbCircle.svg")),
                          {}});

        const int octreeIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbOctreeSymbol.svg")),
                 QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                      "dbOctreeSymbolLocked.svg"))});

        const int calibratedImageIndex = mIconList.count();
        mIconList.append({QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                               "dbCalibratedImageSymbol.svg")),
                          {}});

        const int imageIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbImageSymbol.svg")),
                 {}});

        const int sensorIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbGBLSensorSymbol.svg")),
                 {}});

        const int cameraSensorIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbCamSensorSymbol.svg")),
                 {}});

        const int materialSetIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbMaterialSymbol.svg")),
                 {}});

        const int containerIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbContainerSymbol.svg")),
                 QIcon(QStringLiteral(":/Resources/images/svg/db/"
                                      "dbContainerSymbolLocked.svg"))});

        const int labelIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbLabelSymbol.svg")),
                 {}});

        const int viewportObjIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbViewportSymbol.svg")),
                 {}});

        const int viewportLabelIndex = mIconList.count();
        mIconList.append(
                {QIcon(QStringLiteral(
                         ":/Resources/images/svg/db/dbAreaLabelSymbol.svg")),
                 {}});

        mIconMap = {{CV_TYPES::HIERARCHY_OBJECT, hObjectIndex},
                    {CV_TYPES::POINT_CLOUD, cloudIndex},
                    {CV_TYPES::PLANE, geomIndex},
                    {CV_TYPES::SPHERE, geomIndex},
                    {CV_TYPES::TORUS, geomIndex},
                    {CV_TYPES::CYLINDER, geomIndex},
                    {CV_TYPES::CONE, geomIndex},
                    {CV_TYPES::BOX, geomIndex},
                    {CV_TYPES::DISH, geomIndex},
                    {CV_TYPES::EXTRU, geomIndex},
                    {CV_TYPES::FACET, geomIndex},
                    {CV_TYPES::QUADRIC, geomIndex},
                    {CV_TYPES::MESH, meshIndex},
                    {CV_TYPES::MESH_GROUP, subMeshIndex},
                    {CV_TYPES::SUB_MESH, subMeshIndex},
                    {CV_TYPES::POLY_LINE, polyLineIndex},
                    {CV_TYPES::LINESET, lineSetIndex},
                    {CV_TYPES::CIRCLE, circleIndex},
                    {CV_TYPES::POINT_OCTREE, octreeIndex},
                    {CV_TYPES::CALIBRATED_IMAGE, calibratedImageIndex},
                    {CV_TYPES::IMAGE, imageIndex},
                    {CV_TYPES::SENSOR, sensorIndex},
                    {CV_TYPES::GBL_SENSOR, sensorIndex},
                    {CV_TYPES::CAMERA_SENSOR, cameraSensorIndex},
                    {CV_TYPES::MATERIAL_SET, materialSetIndex},
                    {CV_TYPES::NORMALS_ARRAY, containerIndex},
                    {CV_TYPES::NORMAL_INDEXES_ARRAY, containerIndex},
                    {CV_TYPES::RGB_COLOR_ARRAY, containerIndex},
                    {CV_TYPES::TEX_COORDS_ARRAY, containerIndex},
                    {CV_TYPES::TRANS_BUFFER, containerIndex},
                    {CV_TYPES::LABEL_2D, labelIndex},
                    {CV_TYPES::VIEWPORT_2D_OBJECT, viewportObjIndex},
                    {CV_TYPES::VIEWPORT_2D_LABEL, viewportLabelIndex},
                    {CV_TYPES::COORDINATESYSTEM, geomIndex},
                    {CV_TYPES::DISC, geomIndex}};
    }

    IconPair mDefaultIcons;
    IconPairList mIconList;
    IconMap mIconMap;
};

Q_GLOBAL_STATIC(DBRootIcons, gDBRootIcons)

ccDBRoot::ccDBRoot(ccCustomQTreeView* dbTreeWidget,
                   QTreeView* propertiesTreeWidget,
                   QObject* parent)
    : QAbstractItemModel(parent) {
    m_treeRoot = new ccHObject("DB Tree");

    // DB Tree
    assert(dbTreeWidget);
    m_dbTreeWidget = dbTreeWidget;
    m_dbTreeWidget->setModel(this);
    m_dbTreeWidget->header()->hide();

    // drag & drop support
    m_dbTreeWidget->setDragEnabled(true);
    m_dbTreeWidget->setAcceptDrops(true);
    m_dbTreeWidget->setDropIndicatorShown(true);

    // context menu on DB tree elements
    m_dbTreeWidget->setContextMenuPolicy(Qt::CustomContextMenu);
    m_expandBranch = new QAction(tr("Expand branch"), this);
    m_collapseBranch = new QAction(tr("Collapse branch"), this);
    m_gatherInformation = new QAction(tr("Information (recursive)"), this);
    m_sortChildrenType = new QAction(tr("Sort children by type"), this);
    m_sortChildrenAZ = new QAction(tr("Sort children by name (A-Z)"), this);
    m_sortChildrenZA = new QAction(tr("Sort children by name (Z-A)"), this);
    m_selectByTypeAndName =
            new QAction(tr("Select children by type and/or name"), this);
    m_exportImages = new QAction(tr("Export images"), this);
    m_deleteSelectedEntities = new QAction(tr("Delete"), this);
    m_toggleSelectedEntities = new QAction(tr("Toggle"), this);
    m_toggleSelectedEntitiesVisibility =
            new QAction(tr("Toggle visibility"), this);
    m_toggleSelectedEntitiesColor = new QAction(tr("Toggle color"), this);
    m_toggleSelectedEntitiesNormals = new QAction(tr("Toggle normals"), this);
    m_toggleSelectedEntitiesMat =
            new QAction(tr("Toggle materials/textures"), this);
    m_toggleSelectedEntitiesSF = new QAction(tr("Toggle SF"), this);
    m_toggleSelectedEntities3DName = new QAction(tr("Toggle 3D name"), this);
    m_addEmptyGroup = new QAction(tr("Add empty group"), this);
    m_alignCameraWithEntity = new QAction(tr("Align camera"), this);
    m_alignCameraWithEntityReverse =
            new QAction(tr("Align camera (reverse)"), this);
    m_enableBubbleViewMode = new QAction(
            QIcon(QStringLiteral(
                    ":/Resources/images/svg/view/viewSensorTools.svg")),
            tr("Bubble-view"), this);
    m_enableBubbleViewMode->setStatusTip(
            tr("Open the selected sensor in bubble-view mode"));
    m_editLabelScalarValue = new QAction(tr("Edit scalar value"), this);

    m_contextMenuPos = QPoint(-1, -1);

    // connect custom context menu actions
    connect(m_dbTreeWidget, &QWidget::customContextMenuRequested, this,
            &ccDBRoot::showContextMenu);
    connect(m_expandBranch, &QAction::triggered, this, &ccDBRoot::expandBranch);
    connect(m_collapseBranch, &QAction::triggered, this,
            &ccDBRoot::collapseBranch);
    connect(m_gatherInformation, &QAction::triggered, this,
            &ccDBRoot::gatherRecursiveInformation);
    connect(m_sortChildrenAZ, &QAction::triggered, this,
            &ccDBRoot::sortChildrenAZ);
    connect(m_sortChildrenZA, &QAction::triggered, this,
            &ccDBRoot::sortChildrenZA);
    connect(m_sortChildrenType, &QAction::triggered, this,
            &ccDBRoot::sortChildrenType);
    connect(m_selectByTypeAndName, &QAction::triggered, this,
            &ccDBRoot::selectByTypeAndName);
    connect(m_exportImages, &QAction::triggered, this, &ccDBRoot::exportImages);
    connect(m_deleteSelectedEntities, &QAction::triggered, this,
            &ccDBRoot::deleteSelectedEntities);
    connect(m_toggleSelectedEntities, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntities);
    connect(m_toggleSelectedEntitiesVisibility, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntitiesVisibility);
    connect(m_toggleSelectedEntitiesColor, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntitiesColor);
    connect(m_toggleSelectedEntitiesNormals, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntitiesNormals);
    connect(m_toggleSelectedEntitiesMat, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntitiesMat);
    connect(m_toggleSelectedEntitiesSF, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntitiesSF);
    connect(m_toggleSelectedEntities3DName, &QAction::triggered, this,
            &ccDBRoot::toggleSelectedEntities3DName);
    connect(m_addEmptyGroup, &QAction::triggered, this,
            &ccDBRoot::addEmptyGroup);
    connect(m_alignCameraWithEntity, &QAction::triggered, this,
            &ccDBRoot::alignCameraWithEntityDirect);
    connect(m_alignCameraWithEntityReverse, &QAction::triggered, this,
            &ccDBRoot::alignCameraWithEntityIndirect);
    connect(m_enableBubbleViewMode, &QAction::triggered, this,
            &ccDBRoot::enableBubbleViewMode);
    connect(m_editLabelScalarValue, &QAction::triggered, this,
            &ccDBRoot::editLabelScalarValue);

    // other DB tree signals/slots connection
    connect(m_dbTreeWidget->selectionModel(),
            &QItemSelectionModel::selectionChanged, this,
            &ccDBRoot::changeSelection);

    // Properties Tree
    assert(propertiesTreeWidget);
    m_propertiesTreeWidget = propertiesTreeWidget;
    m_propertiesModel = new QStandardItemModel(0, 2, parent);
    m_ccPropDelegate = new ccPropertiesTreeDelegate(m_propertiesModel,
                                                    m_propertiesTreeWidget);
    m_propertiesTreeWidget->setItemDelegate(m_ccPropDelegate);
    m_propertiesTreeWidget->setModel(m_propertiesModel);
    m_propertiesTreeWidget->header()->setSectionResizeMode(
            QHeaderView::Interactive);
    m_propertiesTreeWidget->header()->setStretchLastSection(true);
    m_propertiesTreeWidget->setEnabled(false);

    // Properties tree signals/slots connection
    connect(m_ccPropDelegate,
            &ccPropertiesTreeDelegate::ccObjectPropertiesChanged, this,
            &ccDBRoot::updateCCObject);
    connect(m_ccPropDelegate,
            &ccPropertiesTreeDelegate::ccObjectAppearanceChanged, this,
            &ccDBRoot::redrawCCObject);
    connect(m_ccPropDelegate,
            &ccPropertiesTreeDelegate::ccObjectAndChildrenAppearanceChanged,
            this, &ccDBRoot::redrawCCObjectAndChildren);
    connect(m_ccPropDelegate,
            &ccPropertiesTreeDelegate::exportMetadataImageRequested, this,
            &ccDBRoot::exportMetadataImage);
    connect(m_ccPropDelegate,
            &ccPropertiesTreeDelegate::exportAllMetadataImagesRequested, this,
            &ccDBRoot::exportAllMetadataImages);

    // Per-view visibility: refresh checkbox states when the active view
    // changes so that checkboxes reflect the new view's visibility.
    m_propertiesRefreshTimer.setSingleShot(true);
    connect(&m_propertiesRefreshTimer, &QTimer::timeout, this,
            &ccDBRoot::updatePropertiesView);
    connect(&ecvViewManager::instance(), &ecvViewManager::activeViewChanged,
            this,
            [this](ecvGenericGLDisplay* /*newActive*/,
                   ecvGenericGLDisplay* /*oldActive*/) {
                // Refresh all rows (including nested children) so that
                // CheckState/ForegroundRole/ToolTipRole reflect the new
                // active view's per-view visibility.
                emit layoutChanged();
                // Also refresh the properties panel so per-view properties
                // (opacity, normals, etc.) reflect the new active view.
                schedulePropertiesRefresh();
            });
}

void ccDBRoot::schedulePropertiesRefresh() {
    // A rebuild instantiates an editor widget per property row (250 ms and
    // up), and a view operation such as closing a view switches the active
    // view several times. The panel only depends on the final state, so one
    // deferred rebuild per event-loop iteration serves every switch.
    m_propertiesRefreshTimer.start(0);
}

ccDBRoot::~ccDBRoot() {
    // Both tree views are owned by MainWindow and outlive this model; detach
    // them while the model is still intact. MainWindow::disconnect() on this
    // object already cut the destroyed() path the view relies on, and Qt 6
    // item views disconnect from their raw model pointer in their destructor.
    m_dbTreeWidget->setModel(nullptr);
    m_propertiesTreeWidget->setModel(nullptr);
    delete m_ccPropDelegate;
    delete m_propertiesModel;
    delete m_treeRoot;
}

void ccDBRoot::hide() {
    m_propertiesTreeWidget->hide();
    m_dbTreeWidget->hide();
}

void ccDBRoot::show() {
    m_propertiesTreeWidget->show();
    m_dbTreeWidget->show();
}

void ccDBRoot::unloadAll() {
    if (!m_treeRoot) {
        return;
    }

    while (m_treeRoot->getChildrenNumber() > 0) {
        int i = static_cast<int>(m_treeRoot->getChildrenNumber()) - 1;
        ccHObject* object = m_treeRoot->getChild(static_cast<unsigned int>(i));
        assert(object);

        beginRemoveRows(index(object).parent(), i, i);
        m_treeRoot->removeChild(i);
        endRemoveRows();
    }

    emit dbIsEmpty();

    updatePropertiesView();

    ecvViewManager::instance().setRemoveAllFlag(true);
    if (auto* mw = MainWindow::TheInstance(); mw && !mw->m_closing) {
        mw->refreshAll();
    }
}

ccHObject* ccDBRoot::getRootEntity() { return m_treeRoot; }

void ccDBRoot::addElement(ccHObject* object, bool autoExpand /*=true*/) {
    QElapsedTimer addTimer;
    addTimer.start();
    if (!m_treeRoot) {
        assert(false);
        return;
    }
    if (!object) {
        assert(false);
        return;
    }

    bool wasEmpty = (m_treeRoot->getChildrenNumber() == 0);

    // look for object's parent
    ccHObject* parentObject = object->getParent();
    if (!parentObject) {
        // if the object has no parent, it will be inserted at tree root
        parentObject = m_treeRoot;
        m_treeRoot->addChild(object);
    } else {
        // DGM TODO: how could we check that the object is not already inserted
        // in the DB tree? The double insertion can cause serious damage to it
        // (not sure why excatly though).

        // The code below doesn't work because the 'index' method will always
        // return a valid index as soon as the object has a parent (index
        // creation is a purely 'logical' approach) QModelIndex nodeIndex =
        // index(object); if (nodeIndex.isValid()) 	return;
    }

    // look for insert node index in tree
    QModelIndex insertNodeIndex = index(parentObject);
    int childPos = parentObject->getChildIndex(object);

    // row insertion operation (start)
    beginInsertRows(insertNodeIndex, childPos, childPos);

    // row insertion operation (end)
    endInsertRows();

    if (autoExpand) {
        // expand the parent (just in case)
        m_dbTreeWidget->expand(index(parentObject));
        // and the child
        m_dbTreeWidget->expand(index(object));
    } else  // if (parentObject)
    {
        m_dbTreeWidget->expand(insertNodeIndex);
    }

    ecvViewManager::instance().invalidateLabelCache();

    if (wasEmpty && m_treeRoot->getChildrenNumber() != 0) {
        emit dbIsNotEmptyAnymore();
    }

    // Bottleneck probe: massive imports must stay O(1) per element here.
    const qint64 addMs = addTimer.elapsed();
    if (addMs > 5) {
        CVLog::Print("[DBTree] addElement '%s' took %lld ms",
                     object ? object->getName().toLatin1().constData() : "?",
                     static_cast<long long>(addMs));
    }
}

void ccDBRoot::expandElement(ccHObject* object, bool state) {
    if (!object || object->getChildrenNumber() == 0 || !m_dbTreeWidget) {
        return;
    }

    ccHObject* item = object;

    // we recursively expand sub-branches
    ccHObject::Container toExpand;
    try {
        toExpand.push_back(item);
        while (!toExpand.empty()) {
            item = toExpand.back();
            toExpand.pop_back();

            QModelIndex itemIndex = index(item);
            if (itemIndex.isValid()) {
                if (state)
                    m_dbTreeWidget->expand(itemIndex);
                else
                    m_dbTreeWidget->collapse(itemIndex);
            }

            assert(item->getChildrenNumber() != 0);
            for (unsigned i = 0; i < item->getChildrenNumber(); ++i) {
                if (item->getChild(i)->getChildrenNumber() != 0)
                    toExpand.push_back(item->getChild(i));
            }
        }
    } catch (const std::bad_alloc&) {
        // not enough memory!
    }

    m_dbTreeWidget->setExpanded(index(object), state);
}

void ccDBRoot::removeElements(ccHObject::Container& objects) {
    if (objects.empty()) {
        assert(false);
        return;
    }

    // we hide properties view in case this is the deleted object that is
    // currently selected
    hidePropertiesView();

    // every object in tree must have a parent!
    for (ccHObject* object : objects) {
        ccHObject* parent = object->getParent();
        if (!parent) {
            CVLog::Warning(tr("[ccDBRoot::removeElements] Internal error: "
                              "object '%1' has no parent")
                                   .arg(object->getName()));
            continue;
        }

        int childPos = parent->getChildIndex(object);
        assert(childPos >= 0);
        {
            // row removal operation (start)
            beginRemoveRows(index(parent), childPos, childPos);

            parent->removeChild(childPos);

            // row removal operation (end)
            endRemoveRows();
        }
    }

    // we restore properties view
    updatePropertiesView();

    if (m_treeRoot->getChildrenNumber() == 0) {
        emit dbIsEmpty();
    }
}

void ccDBRoot::removeElement(ccHObject* object) {
    if (!object) {
        assert(false);
        return;
    }

    // we hide properties view in case this is the deleted object that is
    // currently selected
    hidePropertiesView();

    // every object in tree must have a parent!
    ccHObject* parent = object->getParent();
    if (!parent) {
        CVLog::Warning(
                tr("[ccDBRoot::removeElement] Internal error: object has no "
                   "parent"));
        return;
    }

    int childPos = parent->getChildIndex(object);
    assert(childPos >= 0);
    {
        // row removal operation (start)
        beginRemoveRows(index(parent), childPos, childPos);

        parent->removeChild(childPos);

        // row removal operation (end)
        endRemoveRows();
    }

    ecvViewManager::instance().invalidateLabelCache();

    // we restore properties view
    updatePropertiesView();

    if (m_treeRoot->getChildrenNumber() == 0) {
        emit dbIsEmpty();
    }
}

void ccDBRoot::deleteSelectedEntities() {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    if (selectedIndexes.empty()) {
        return;
    }
    unsigned selCount = static_cast<unsigned>(selectedIndexes.size());

    hidePropertiesView();
    bool verticesWarningIssued = false;

    // we remove all objects that are children of other deleted ones!
    //(otherwise we may delete the parent before the child!)
    // TODO DGM: not sure this is still necessary with the new dependency
    // mechanism
    std::vector<ccHObject*> toBeDeleted;
    for (unsigned i = 0; i < selCount; ++i) {
        ccHObject* obj =
                static_cast<ccHObject*>(selectedIndexes[i].internalPointer());
        // we don't take care of parent-less objects (i.e. the tree root)
        if (!obj->getParent() || obj->isLocked()) {
            CVLog::Warning(tr("Object '%1' can't be deleted this way (locked)")
                                   .arg(obj->getName()));
            continue;
        }

        // we don't consider objects that are 'descendent' of others in the
        // selection
        bool isDescendent = false;
        for (unsigned j = 0; j < selCount; ++j) {
            if (i != j) {
                ccHObject* otherObj = static_cast<ccHObject*>(
                        selectedIndexes[j].internalPointer());
                if (otherObj->isAncestorOf(obj)) {
                    isDescendent = true;
                    break;
                }
            }
        }

        if (!isDescendent) {
            // last check: mesh vertices
            if (obj->isKindOf(CV_TYPES::POINT_CLOUD) && !CanDetachCloud(obj)) {
                if (!verticesWarningIssued) {
                    CVLog::Warning(
                            tr("Vertices can't be deleted without their parent "
                               "mesh"));
                    verticesWarningIssued = true;
                }
                continue;
            }

            toBeDeleted.push_back(obj);
        }
    }

    // Invalidate before detaching: source/actor references must not outlive
    // their DB owner, including when the undo command removes it again.
    auto invalidateSelectionForRemoval = [](ccHObject* removed) {
#ifdef USE_VTK_BACKEND
        auto* window = MainWindow::TheInstance();
        auto* manager = window ? window->getSelectionManager() : nullptr;
        if (!removed || !manager) return;
        auto* source = manager->getSourceObject();
        bool affected =
                source && (source == removed || removed->isAncestorOf(source));
        QSet<QString> selectedSources;
        for (const auto& info : manager->currentSelection().actorInfos()) {
            selectedSources.insert(info.sourceId);
        }
        std::vector<ccHObject*> pending{removed};
        while (!affected && !pending.empty()) {
            auto* object = pending.back();
            pending.pop_back();
            affected = selectedSources.contains(object->getViewId());
            for (unsigned i = 0; i < object->getChildrenNumber(); ++i) {
                pending.push_back(object->getChild(i));
            }
        }
        if (affected) {
            manager->clearCurrentSelection();
            auto* controller = window->getSelectionController();
            if (controller && controller->highlighter()) {
                controller->highlighter()->clearHighlights();
            }
        }
#else
        Q_UNUSED(removed);
#endif
    };

    qism->clear();
    std::vector<removeInfo> toBeDeletedInfos;
    auto* undoMgr = ecvViewManager::instance().undoManager();

    while (!toBeDeleted.empty()) {
        ccHObject* object = toBeDeleted.back();
        assert(object);
        object->getTypeID_recursive(toBeDeletedInfos, true);
        toBeDeleted.pop_back();

        if (object->isKindOf(CV_TYPES::MESH)) {
            if (object->getParent() &&
                object->getParent() == ccHObjectCaster::ToGenericMesh(object)
                                               ->getAssociatedCloud()) {
                object->getParent()->setVisible(true);
            }
        }

        ccHObject* parent = object->getParent();
        int childPos = parent->getChildIndex(object);
        assert(childPos >= 0);

        invalidateSelectionForRemoval(object);
        beginRemoveRows(index(object).parent(), childPos, childPos);
        parent->detachChild(object);
        endRemoveRows();

        if (undoMgr) {
            auto addFunc = [this](ccHObject* ent, ccHObject* par) {
                par->addChild(ent);
                addElement(ent, false);
            };
            auto removeFunc = [this,
                               invalidateSelectionForRemoval](ccHObject* ent) {
                ccHObject* par = ent->getParent();
                if (!par) return;
                int pos = par->getChildIndex(ent);
                if (pos < 0) return;
                invalidateSelectionForRemoval(ent);
                beginRemoveRows(index(ent).parent(), pos, pos);
                par->detachChild(ent);
                endRemoveRows();
            };
            auto refreshFunc = []() {
                MainWindow::TheInstance()->refreshAll();
            };
            undoMgr->push(new ecvEntityAddRemoveCommand(
                    object, parent, ecvEntityAddRemoveCommand::Mode::Remove,
                    addFunc, removeFunc, refreshFunc,
                    tr("Delete '%1'").arg(object->getName())));
        } else {
            delete object;
        }
    }

    updatePropertiesView();

    ecvViewManager::instance().invalidateLabelCache();

    if (m_treeRoot->getChildrenNumber() == 0) {
        emit dbIsEmpty();
    }

    if (!toBeDeletedInfos.empty()) {
        ecvViewManager::instance().setRemoveViewIds(toBeDeletedInfos);
        ecvDisplayTools::CheckIfRemove();
        ecvViewManager::instance().setRedrawRecursive(false);
        ecvViewManager::instance().redrawAll(false, true);
    }
}

QVariant ccDBRoot::data(const QModelIndex& index, int role) const {
    if (!index.isValid()) {
        return QVariant();
    }

    const ccHObject* item =
            static_cast<const ccHObject*>(index.internalPointer());
    assert(item);
    if (!item) {
        return QVariant();
    }

    switch (role) {
        case Qt::DisplayRole: {
            QString baseName(item->getName());
            if (baseName.isEmpty()) baseName = QStringLiteral("no name");
            // specific case
            if (item->isA(CV_TYPES::LABEL_2D))
                baseName = QStringLiteral("2D label: ") + baseName;
            else if (item->isA(CV_TYPES::VIEWPORT_2D_LABEL))
                baseName = QStringLiteral("2D area label: ") + baseName;

            return baseName;
        }

        case Qt::EditRole: {
            return item->getName();
        }

        case Qt::DecorationRole: {
            // does the object have an "embedded icon"? - It may be the case for
            // ccHObject defined in plugins
            QIcon icon = item->getIcon();
            if (!icon.isNull()) {
                return icon;
            }

            const bool locked = item->isLocked();

            switch (item->getClassID()) {
                case CV_TYPES::HIERARCHY_OBJECT:
                    if (item->getChildrenNumber()) {
                        return gDBRootIcons->icon(item->getClassID(), locked);
                    }

                    return {};

                default: {
                    return gDBRootIcons->icon(item->getClassID(), locked);
                }
            }
            break;
        }

        case Qt::CheckStateRole: {
            if (item->getClassID() == CV_TYPES::HIERARCHY_OBJECT) {
                if (item->getChildrenNumber() == 0) {
                    return {};
                }

                ccHObject::Container drawableObjects;

                unsigned int count =
                        item->filterChildren(drawableObjects, true,
                                             CV_TYPES::HIERARCHY_OBJECT, true);

                if (item->getChildCountRecursive() == count) {
                    return {};
                }
            }

            if (!item->isEnabled()) return Qt::Unchecked;

            auto* mItem = const_cast<ccHObject*>(item);
            auto* activeView = ecvViewManager::instance().getActiveView();
            if (activeView) {
                // Labels use global visibility, not per-view rep
                if (item->isKindOf(CV_TYPES::LABEL_2D)) {
                    return item->isVisible() ? Qt::Checked : Qt::Unchecked;
                }

                // Folders are pure containers — always show as checked
                // when enabled.  They must not have per-view reps.
                if (item->getClassID() == CV_TYPES::HIERARCHY_OBJECT) {
                    return Qt::Checked;
                }

                auto* rep =
                        ecvRepresentationManager::instance().getRepresentation(
                                mItem, activeView);
                if (rep && rep->hasVisibilityOverride()) {
                    return rep->isVisible() ? Qt::Checked : Qt::Unchecked;
                }
            }
            return Qt::Checked;
        }

        case Qt::ForegroundRole: {
            // Dim text for entities hidden in the active view via per-view
            // override, providing a visual hint that the entity is visible
            // in other views but not the current one.
            // Folders are pure containers — never dim them.
            if (item->getClassID() == CV_TYPES::HIERARCHY_OBJECT) return {};
            auto* mutableItem = const_cast<ccHObject*>(item);
            if (item->isEnabled()) {
                auto* activeView = ecvViewManager::instance().getActiveView();
                if (activeView) {
                    auto* rep =
                            ecvRepresentationManager::instance()
                                    .getRepresentation(mutableItem, activeView);
                    if (rep && rep->hasVisibilityOverride() &&
                        !rep->isVisible()) {
                        return QColor(160, 160, 160);
                    }
                }
            }
            return {};
        }

        case Qt::ToolTipRole: {
            auto* mutableItem = const_cast<ccHObject*>(item);
            if (item->isEnabled() &&
                ecvViewManager::instance().getAllViews().size() > 1) {
                auto reps = ecvRepresentationManager::instance()
                                    .getRepresentationsForEntity(mutableItem);
                int hiddenCount = 0;
                for (auto* r : reps) {
                    if (r && r->hasVisibilityOverride() && !r->isVisible())
                        ++hiddenCount;
                }
                if (hiddenCount > 0) {
                    return tr("Hidden in %1 view(s)").arg(hiddenCount);
                }
            }
            return {};
        }

        default:
            // unhandled role
            break;
    }

    return QVariant();
}

namespace {

void hideShowObjectOnDisplays(const ccHObject* obj, bool visible) {
    if (!obj || !ecvViewManager::instance().activeWidget()) return;
    CC_DRAW_CONTEXT ctx;
    ctx.visible = visible;
    ctx.viewID = obj->getViewId();
    ctx.hideShowEntityType = obj->getEntityType();
    ctx.display = const_cast<ecvGenericGLDisplay*>(obj->getDisplay());
    if (ctx.display) ctx.display->hideShowEntities(ctx);
    if (!obj->getDisplay()) {
        for (auto* view : ecvViewManager::instance().getAllViews()) {
            ecvGenericGLDisplay* primary =
                    ecvViewManager::instance().getEffectiveView();
            if (!view || view == primary) continue;
            CC_DRAW_CONTEXT vctx = ctx;
            vctx.display = view;
            if (vctx.display) vctx.display->hideShowEntities(vctx);
        }
    }
}

}  // namespace

/// Clear 3D VTK actors for all cc2DLabel descendants so they don't
/// linger in the scene after the subtree is disabled.
static void clearLabelsRecursive(ccHObject* entity) {
    if (!entity) return;
    if (entity->isA(CV_TYPES::LABEL_2D)) {
        if (auto* label = ccHObjectCaster::To2DLabel(entity)) {
            label->clearLabel(true);
        }
    }
    for (unsigned i = 0; i < entity->getChildrenNumber(); ++i) {
        clearLabelsRecursive(entity->getChild(i));
    }
}

static void toggleFolderChildrenVisibility(ccHObject* parent,
                                           bool parentActive) {
    for (unsigned i = 0; i < parent->getChildrenNumber(); ++i) {
        ccHObject* child = parent->getChild(i);
        if (!child) continue;

        bool childActive = parentActive && child->isEnabled();
        child->toggleVisibility_recursive(childActive, false);

        if (child->getChildrenNumber() > 0) {
            toggleFolderChildrenVisibility(child, childActive);
        }
    }
}

/// Recursively set per-view visibility for an entity and its children.
/// Unlike global setEnabled(), this only affects the specified view.
/// HIERARCHY_OBJECT (folders) are skipped — they are pure containers
/// and must not get per-view reps that would block children's visibility.
static void setPerViewVisibilityRecursive(ccHObject* entity,
                                          ecvGenericGLDisplay* view,
                                          bool visible) {
    if (!entity || !view) return;

    if (entity->getClassID() == CV_TYPES::HIERARCHY_OBJECT) {
        // Folder: recurse into children without creating a per-view rep
    } else if (entity->isKindOf(CV_TYPES::LABEL_2D)) {
        entity->setVisible(visible);
        if (!visible) {
            if (auto* label = ccHObjectCaster::To2DLabel(entity)) {
                label->clearLabel(true);
            }
        }
    } else {
        auto* rep = ecvRepresentationManager::instance().ensureRepresentation(
                entity, view);
        if (rep) {
            rep->setVisible(visible);
        }
    }

    for (unsigned i = 0; i < entity->getChildrenNumber(); ++i) {
        ccHObject* child = entity->getChild(i);
        if (child && child->isEnabled()) {
            setPerViewVisibilityRecursive(child, view, visible);
        }
    }
}

bool ccDBRoot::setData(const QModelIndex& index,
                       const QVariant& value,
                       int role) {
    if (index.isValid()) {
        if (role == Qt::EditRole) {
            if (value.toString().isEmpty()) {
                return false;
            }

            ccHObject* item = static_cast<ccHObject*>(index.internalPointer());
            assert(item);
            if (item) {
                // particular cases:
                // - labels name is their title (so we update them)
                // - name might be displayed in 3D
                if (item->nameShownIn3D() ||
                    item->isKindOf(CV_TYPES::LABEL_2D)) {
                    if (item->isEnabled() && item->isVisible()) {
                        ecvGenericGLDisplay* wpDisp =
                                const_cast<ecvGenericGLDisplay*>(
                                        item->getDisplay());
                        if (!wpDisp) {
                            wpDisp = ecvViewManager::instance()
                                             .getEffectiveView();
                        }
                        WIDGETS_PARAMETER wpTxt(WIDGETS_TYPE::WIDGET_T2D,
                                                item->getViewId());
                        wpTxt.context.display = wpDisp;
                        if (wpTxt.context.display)
                            wpTxt.context.display->removeWidgets(wpTxt);
                        WIDGETS_PARAMETER wpRect(
                                WIDGETS_TYPE::WIDGET_RECTANGLE_2D,
                                item->getViewId());
                        wpRect.context.display = wpDisp;
                        if (wpRect.context.display)
                            wpRect.context.display->removeWidgets(wpRect);
                    }
                }

                QString oldName = item->getName();
                QString newName = value.toString();
                item->setName(newName);

                auto refreshAfter = [this, index]() {
                    reflectObjectPropChange(
                            static_cast<ccHObject*>(index.internalPointer()));
                    updatePropertiesView();
                    emit dataChanged(index, index);
                    MainWindow::TheInstance()->refreshAll(true, false);
                };

                auto* undoMgr = ecvViewManager::instance().undoManager();
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<QString>(
                            item->getUniqueID(), QStringLiteral("name"),
                            oldName, newName,
                            [item](const QString& v) { item->setName(v); },
                            refreshAfter,
                            tr("Rename '%1' to '%2'").arg(oldName, newName)));
                }

                if (item->isEnabled() && item->isVisible()) {
                    MainWindow::TheInstance()->refreshAll(true, false);
                }

                reflectObjectPropChange(item);
                updatePropertiesView();

                emit dataChanged(index, index);
            }

            return true;
        } else if (role == Qt::CheckStateRole) {
            ccHObject* item = static_cast<ccHObject*>(index.internalPointer());
            assert(item);
            if (!item) return false;

            static QHash<unsigned int, qint64> s_checkTimestamp;
            unsigned int uid = item->getUniqueID();
            qint64 now = QDateTime::currentMSecsSinceEpoch();
            if (s_checkTimestamp.contains(uid) &&
                (now - s_checkTimestamp[uid]) < 300) {
                return true;
            }
            s_checkTimestamp[uid] = now;

            bool newVal = (value == Qt::Checked);
            auto& viewMgr = ecvViewManager::instance();
            auto* activeView = viewMgr.getActiveView();

            // Keep DB tree check behavior aligned with CloudCompare:
            // checkbox toggles global enabled state of the entity subtree.
            {
                bool wasBefore = item->isEnabled();
                if (wasBefore == newVal) return true;

                item->setEnabled(newVal);

                // Bind unbound objects to the active view when re-enabling
                // (ParaView-aligned: re-checking a detached entity binds it
                // to the currently active view).
                if (newVal && activeView && item->getDisplay() == nullptr) {
                    item->setDisplay(activeView);
                }

                auto* undoMgr = viewMgr.undoManager();
                if (undoMgr && wasBefore != newVal) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("enabled"),
                            wasBefore, newVal,
                            [item](const bool& v) { item->setEnabled(v); },
                            []() { MainWindow::TheInstance()->refreshAll(); },
                            tr("Toggle enable '%1'").arg(item->getName())));
                }

                if (item->isKindOf(CV_TYPES::POINT_OCTREE) ||
                    item->isKindOf(CV_TYPES::POINT_KDTREE)) {
                    MainWindow::TheInstance()->refreshObject(item);
                } else if (item->isA(CV_TYPES::LABEL_2D) ||
                           item->isA(CV_TYPES::VIEWPORT_2D_LABEL)) {
                    if (item->isEnabled()) {
                        item->setForceRedraw(true);
                        cc2DLabel* label = ccHObjectCaster::To2DLabel(item);
                        cc2DViewportLabel* vpLabel =
                                ccHObjectCaster::To2DViewportLabel(item);
                        if (label) label->updateLabel();
                        if (vpLabel) vpLabel->updateLabel();
                        if (auto* v = viewMgr.getEffectiveView())
                            v->updateScene();
                    } else {
                        hideShowObjectOnDisplays(item, false);
                        cc2DLabel* label = ccHObjectCaster::To2DLabel(item);
                        if (label) {
                            label->clearLabel(true);
                        }
                        if (auto* v = viewMgr.getEffectiveView())
                            v->updateScene();
                    }
                } else if (item->isKindOf(CV_TYPES::SENSOR)) {
                    ccSensor* sensor = ccHObjectCaster::ToSensor(item);
                    if (sensor) {
                        CC_DRAW_CONTEXT context;
                        context.visible = sensor->isEnabled();
                        context.display = const_cast<ecvGenericGLDisplay*>(
                                sensor->getDisplay());
                        if (!context.display) {
                            context.display = viewMgr.getEffectiveView();
                        }
                        context.hideShowEntityType = ENTITY_TYPE::ECV_SENSOR;
                        sensor->hideShowDrawings(context);
                        context.viewID = sensor->getViewId();
                        if (sensor->isSelected() && context.visible) {
                            bool shouldShowBB = true;
                            ecvGenericGLDisplay* axesDisp =
                                    const_cast<ecvGenericGLDisplay*>(
                                            sensor->getDisplay());
                            if (!axesDisp) {
                                axesDisp = viewMgr.getEffectiveView();
                            }
                            AxesGridProperties axesGridProps;
                            bool haveAxesProps = false;
                            if (axesDisp) {
                                axesDisp->getDataAxesGridProperties(
                                        context.viewID, axesGridProps);
                                haveAxesProps = true;
                            }
                            if (haveAxesProps && axesGridProps.visible) {
                                shouldShowBB = false;
                            }
                            if (shouldShowBB) {
                                sensor->showBB(context);
                            } else {
                                sensor->hideBB(context);
                            }
                        } else {
                            sensor->hideBB(context);
                        }
                        if (auto* v = viewMgr.getEffectiveView())
                            v->renderScene();
                    }
                } else if (item->isKindOf(CV_TYPES::PRIMITIVE)) {
                    ccGenericPrimitive* prim =
                            ccHObjectCaster::ToPrimitive(item);
                    if (prim) {
                        CC_DRAW_CONTEXT context;
                        context.visible = prim->isEnabled();
                        prim->hideShowDrawings(context);
                        if (item->isKindOf(CV_TYPES::FACET)) {
                            ccFacet* facet = static_cast<ccFacet*>(item);
                            if (context.visible)
                                facet->showNormalArrowActors(context);
                            else
                                facet->hideNormalArrowActors(context);
                        } else if (item->isKindOf(CV_TYPES::PLANE)) {
                            ccPlane* plane = static_cast<ccPlane*>(item);
                            if (context.visible)
                                plane->showNormalArrowActors(context);
                            else
                                plane->hideNormalArrowActors(context);
                        }
                        context.viewID = prim->getViewId();
                        if (prim->isSelected() && context.visible) {
                            bool shouldShowBB = true;
                            ecvGenericGLDisplay* axesDisp =
                                    const_cast<ecvGenericGLDisplay*>(
                                            prim->getDisplay());
                            if (!axesDisp) {
                                axesDisp = viewMgr.getEffectiveView();
                            }
                            AxesGridProperties axesGridProps;
                            bool haveAxesProps = false;
                            if (axesDisp) {
                                axesDisp->getDataAxesGridProperties(
                                        context.viewID, axesGridProps);
                                haveAxesProps = true;
                            }
                            if (haveAxesProps && axesGridProps.visible) {
                                shouldShowBB = false;
                            }
                            if (shouldShowBB) {
                                prim->showBB(context);
                            } else {
                                prim->hideBB(context);
                            }
                        } else {
                            prim->hideBB(context);
                        }
                        if (auto* v = viewMgr.getEffectiveView())
                            v->updateScene();
                    }
                } else {
                    bool active = item->isEnabled();
                    if (!active) {
                        item->toggleVisibility_recursive(false, false);
                        if (item->getChildrenNumber() > 0) {
                            toggleFolderChildrenVisibility(item, false);
                        }
                        // Clear 3D VTK actors for any label children
                        // that would otherwise linger in the scene.
                        clearLabelsRecursive(item);
                        // Use the same redraw path as the enable branch so
                        // VTK actor visibility is re-evaluated through the
                        // draw pipeline (updateScene alone doesn't suffice).
                        // NON-forced: hiding is a STATE change — the pushes
                        // above already landed and the plain pass re-evaluates
                        // the draw gates; a forced pass here re-converted all
                        // 286 camera geometries (~250ms) on every uncheck.
                        {
                            ecvRedrawScope scope(false, false);
                            scope.markDirty(item);
                        }
                    } else {
                        item->toggleVisibility_recursive(true, false);
                        if (item->getChildrenNumber() > 0) {
                            toggleFolderChildrenVisibility(item, true);
                        }
                        item->setForceRedrawRecursive(true);
                        viewMgr.setRedrawRecursive(false);
                        redrawCCObjectAndChildren(item, false);
                    }
                }
                return true;
            }
        }
    }

    return false;
}

QModelIndex ccDBRoot::index(int row,
                            int column,
                            const QModelIndex& parentIndex) const {
    if (!hasIndex(row, column, parentIndex)) {
        return QModelIndex();
    }

    ccHObject* parent =
            (parentIndex.isValid()
                     ? static_cast<ccHObject*>(parentIndex.internalPointer())
                     : m_treeRoot);
    assert(parent);
    if (!parent) {
        return QModelIndex();
    }

    ccHObject* child = parent->getChild(row);
    return child ? createIndex(row, column, child) : QModelIndex();
}

QModelIndex ccDBRoot::index(ccHObject* object) {
    assert(object);

    if (object == m_treeRoot) {
        return QModelIndex();
    }

    ccHObject* parent = object->getParent();
    if (!parent) {
        // DGM: actually, it can happen (for instance if the entity is displayed
        // in the local DB of a 3D view) CVLog::Error(QString("An error occurred
        // while creating DB tree index: object '%1' has no
        // parent").arg(object->getName()));
        return QModelIndex();
    }

    int pos = parent->getChildIndex(object);
    assert(pos >= 0);

    return createIndex(pos, 0, object);
}

QModelIndex ccDBRoot::parent(const QModelIndex& index) const {
    if (!index.isValid()) {
        return QModelIndex();
    }

    ccHObject* childItem = static_cast<ccHObject*>(index.internalPointer());
    if (!childItem) {
        assert(false);
        return QModelIndex();
    }
    ccHObject* parentItem = childItem->getParent();

    assert(parentItem);
    if (!parentItem || parentItem == m_treeRoot) {
        return QModelIndex();
    }

    return createIndex(parentItem->getIndex(), 0, parentItem);
}

int ccDBRoot::rowCount(const QModelIndex& parent) const {
    ccHObject* parentItem = nullptr;
    if (!parent.isValid())
        parentItem = m_treeRoot;
    else
        parentItem = static_cast<ccHObject*>(parent.internalPointer());

    assert(parentItem);
    return (parentItem ? parentItem->getChildrenNumber() : 0);
}

int ccDBRoot::columnCount(const QModelIndex& parent) const {
    Q_UNUSED(parent);
    return 1;
}

void ccDBRoot::changeSelection(const QItemSelection& selected,
                               const QItemSelection& deselected) {
    // first unselect
    QModelIndexList deselectedItems = deselected.indexes();
    {
        for (int i = 0; i < deselectedItems.count(); ++i) {
            ccHObject* element = static_cast<ccHObject*>(
                    deselectedItems.at(i).internalPointer());
            assert(element);
            if (element) {
                element->setSelected(false);
            }
        }
    }

    // then select
    QModelIndexList selectedItems = selected.indexes();
    {
        for (int i = 0; i < selectedItems.count(); ++i) {
            ccHObject* element = static_cast<ccHObject*>(
                    selectedItems.at(i).internalPointer());
            assert(element);
            if (element) {
                element->setSelected(true);
            }
        }
    }

    updatePropertiesView();

    // Apply interaction-mode / camera adjustments before the single redraw.
    emit selectionChanged();

    // O(changed) selection highlight: the selected entities' highlight is
    // their tempColor BAKED into the polydata vertex colors — it needs a
    // REBUILD of those entities (drawPointCloud/drawMesh rebuild gate is
    // isRedraw() || firstShow). The previous full forced pass did that for
    // every entity (~230ms per click on a 286-camera scene); the later
    // plain non-forced pass silently killed the highlight entirely. Scope
    // marks ONLY the selection-delta entities (folders excluded — no own
    // geometry, recursive markDirty would relight the whole subtree) and
    // lets the non-forced pass rebuild just them.
    {
        ecvRedrawScope hlScope(false, /*forceRedraw=*/false);
        for (int i = 0; i < deselectedItems.count(); ++i) {
            ccHObject* element = static_cast<ccHObject*>(
                    deselectedItems.at(i).internalPointer());
            if (element && !element->isA(CV_TYPES::HIERARCHY_OBJECT)) {
                hlScope.markDirty(element);
            }
        }
        for (int i = 0; i < selectedItems.count(); ++i) {
            ccHObject* element = static_cast<ccHObject*>(
                    selectedItems.at(i).internalPointer());
            if (element && !element->isA(CV_TYPES::HIERARCHY_OBJECT)) {
                hlScope.markDirty(element);
            }
        }
    }
}

void ccDBRoot::unselectEntity(ccHObject* obj) {
    if (obj && obj->isSelected()) {
        QModelIndex objIndex = index(obj);
        if (objIndex.isValid()) {
            QItemSelectionModel* selectionModel =
                    m_dbTreeWidget->selectionModel();
            assert(selectionModel);
            selectionModel->select(objIndex, QItemSelectionModel::Deselect);
        }
    }
}

void ccDBRoot::unselectAllEntities() {
    QItemSelectionModel* selectionModel = m_dbTreeWidget->selectionModel();
    assert(selectionModel);

    selectionModel->clear();
}

void ccDBRoot::selectEntity(ccHObject* obj,
                            bool forceAdditiveSelection /*=false*/) {
    QElapsedTimer selProbe;
    selProbe.start();
    bool additiveSelection =
            forceAdditiveSelection ||
            (QApplication::keyboardModifiers() & Qt::ControlModifier);

    QItemSelectionModel* selectionModel = m_dbTreeWidget->selectionModel();
    assert(selectionModel);

    // valid object? then we will try to select (or toggle) it
    if (obj) {
        QModelIndex selectedIndex = index(obj);
        if (selectedIndex.isValid()) {
            // if CTRL is pushed (or additive selection is forced)
            if (additiveSelection) {
                // default case: toggle current item selection state
                if (!obj->isSelected()) {
                    QModelIndexList selectedIndexes =
                            selectionModel->selectedIndexes();
                    if (!selectedIndexes.empty()) {
                        // special case: labels can only be merged with labels!
                        if (obj->isA(CV_TYPES::LABEL_2D) !=
                            static_cast<ccHObject*>(
                                    selectedIndexes[0].internalPointer())
                                    ->isA(CV_TYPES::LABEL_2D)) {
                            CVLog::Warning(
                                    tr("[Selection] Labels and other entities "
                                       "can't be mixed (release the CTRL key "
                                       "to start a new selection)"));
                            return;
                        }
                    }
                }
                selectionModel->select(selectedIndex,
                                       QItemSelectionModel::Toggle);
                obj->setSelected(true);
            } else {
                if (selectionModel->isSelected(selectedIndex))  // nothing to do
                    return;
                selectionModel->select(selectedIndex,
                                       QItemSelectionModel::ClearAndSelect);
                obj->setSelected(true);
            }

            // hack: auto-scroll to selected element
            if (obj->isSelected() && !additiveSelection)
                m_dbTreeWidget->scrollTo(selectedIndex);
        }
    }
    // otherwise we clear current selection (if CTRL is not pushed)
    else if (!additiveSelection) {
        selectionModel->clear();
    }
    if (selProbe.elapsed() > 50 && CVLog::diagnosticsEnabled()) {
        CVLog::Print("[selection] ccDBRoot::selectEntity took %lld ms",
                     (long long)selProbe.elapsed());
    }
}

void ccDBRoot::selectEntities(std::unordered_set<int> entIDs) {
    bool ctrlPushed = (QApplication::keyboardModifiers() & Qt::ControlModifier);

    // convert input list of IDs to proper entities
    ccHObject::Container entities;
    {
        try {
            entities.reserve(entIDs.size());
        } catch (const std::bad_alloc&) {
            CVLog::Warning(tr("[ccDBRoot::selectEntities] Not enough memory"));
            return;
        }

        for (std::unordered_set<int>::const_iterator it = entIDs.begin();
             it != entIDs.end(); ++it) {
            ccHObject* obj = find(*it);
            if (obj) entities.push_back(obj);
        }
    }

    selectEntities(entities, ctrlPushed);
}

void ccDBRoot::selectEntities(const ccHObject::Container& entities,
                              bool incremental /*=false*/) {
    // selection model
    QItemSelectionModel* selectionModel = m_dbTreeWidget->selectionModel();
    assert(selectionModel);

    // count the number of lables
    size_t labelCount = 0;
    {
        for (size_t i = 0; i < entities.size(); ++i) {
            ccHObject* ent = entities[i];
            if (!ent) {
                assert(false);
                continue;
            }
            if (ent->isA(CV_TYPES::LABEL_2D)) ++labelCount;
        }
    }

    // create new selection structure
    QItemSelection newSelection;
    {
        // shall we keep labels?
        bool keepLabels = false;
        {
            QModelIndexList formerSelectedIndexes =
                    selectionModel->selectedIndexes();
            if (formerSelectedIndexes.isEmpty() || !incremental)
                keepLabels = (labelCount ==
                              entities.size());  // yes if they are the only
                                                 // selected entities
            else if (incremental)
                keepLabels =
                        static_cast<ccHObject*>(
                                formerSelectedIndexes[0].internalPointer())
                                ->isA(CV_TYPES::LABEL_2D);  // yes if previously
                                                            // selected entities
                                                            // were already
                                                            // labels
        }

        for (size_t i = 0; i < entities.size(); ++i) {
            ccHObject* ent = entities[i];
            if (ent) {
                // filter input selection (can't keep both labels and standard
                // entities --> we can't mix them!)
                bool isLabel = ent->isA(CV_TYPES::LABEL_2D);
                if (isLabel == keepLabels &&
                    (!incremental || !ent->isSelected())) {
                    QModelIndex selectedIndex = index(ent);
                    if (selectedIndex.isValid())
                        newSelection.merge(
                                QItemSelection(selectedIndex, selectedIndex),
                                QItemSelectionModel::Select);
                }
            }
        }
    }

    // default behavior: clear previous selection if CTRL is not pushed
    selectionModel->select(newSelection,
                           incremental ? QItemSelectionModel::Select
                                       : QItemSelectionModel::ClearAndSelect);
}

ccHObject* ccDBRoot::find(int uniqueID) const {
    return m_treeRoot->find(uniqueID);
}

void ccDBRoot::showPropertiesView(ccHObject* obj) {
    // Selection-chain probe: the properties rebuild is the remaining
    // unattributed segment of ccDBRoot::selectEntity.
    QElapsedTimer panelTimer;
    panelTimer.start();
    m_ccPropDelegate->fillModel(obj);
    if (panelTimer.elapsed() > 20 && CVLog::diagnosticsEnabled()) {
        CVLog::Print("[selection] properties fillModel took %lld ms",
                     static_cast<long long>(panelTimer.elapsed()));
    }

    m_propertiesTreeWidget->setEnabled(true);
    m_propertiesTreeWidget->setColumnWidth(0, c_propViewLeftColumnWidth);
    // m_propertiesTreeWidget->setColumnWidth(1, m_propertiesTreeWidget->width()
    // - c_propViewLeftColumnWidth);
}

void ccDBRoot::hidePropertiesView() {
    m_ccPropDelegate->unbind();
    m_propertiesModel->clear();
    m_propertiesTreeWidget->setEnabled(false);
}

void ccDBRoot::reflectObjectPropChange(ccHObject* obj) {
    assert(m_ccPropDelegate);
    assert(m_propertiesTreeWidget);
    if (!m_propertiesTreeWidget->isEnabled() ||
        m_ccPropDelegate->getCurrentObject() != obj) {
        showPropertiesView(obj);
    }
}

void ccDBRoot::updatePropertiesView() {
    // A synchronous rebuild makes a pending deferred one redundant.
    m_propertiesRefreshTimer.stop();
    assert(m_dbTreeWidget);
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    if (selectedIndexes.size() == 1) {
        showPropertiesView(
                static_cast<ccHObject*>(selectedIndexes[0].internalPointer()));
    } else {
        hidePropertiesView();
    }
}

void ccDBRoot::updateCCObject(ccHObject* object) {
    assert(object);

    QModelIndex idx = index(object);

    if (idx.isValid()) emit dataChanged(idx, idx);
}

void ccDBRoot::redrawCCObject(ccHObject* object, bool forceRedraw /* = true*/) {
    assert(object);
    // Appearance changes (scalar-field ranges, color scales, display flags)
    // are baked into the rendered representation: arm the entity so its draw
    // rebuilds it. redrawDisplay alone only forces the redraw pass, which
    // clean entities skip in their fast path — scalar-field range edits
    // (ccHistogramWindow::setMinDispValue etc.) never reached the geometry.
    object->setRedrawFlagRecursive(true);
    object->redrawDisplay(forceRedraw);
}

void ccDBRoot::redrawCCObjectAndChildren(ccHObject* object,
                                         bool forceRedraw /* = true*/) {
    assert(object);
    object->setRedrawFlagRecursive(true);
    object->redrawDisplay(forceRedraw);
}

int ccDBRoot::countSelectedEntities(CV_CLASS_ENUM filter) {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();

    if (selCount == 0 || filter == CV_TYPES::OBJECT) return selCount;

    int realCount = 0;
    for (int i = 0; i < selCount; ++i) {
        ccHObject* object =
                static_cast<ccHObject*>(selectedIndexes[i].internalPointer());
        if (object && object->isKindOf(filter)) ++realCount;
    }

    return realCount;
}

size_t ccDBRoot::getSelectedEntities(ccHObject::Container& selectedEntities,
                                     CV_CLASS_ENUM filter /*=CV_TYPES::OBJECT*/,
                                     dbTreeSelectionInfo* info /*=nullptr*/) {
    selectedEntities.clear();

    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();

    try {
        int selCount = selectedIndexes.size();
        for (int i = 0; i < selCount; ++i) {
            ccHObject* object = static_cast<ccHObject*>(
                    selectedIndexes[i].internalPointer());
            if (object && object->isKindOf(filter))
                selectedEntities.push_back(object);
        }
    } catch (const std::bad_alloc&) {
        // not enough memory!
    }

    if (info) {
        info->reset();
        info->selCount = selectedIndexes.size();

        for (size_t i = 0; i < info->selCount; ++i) {
            ccHObject* obj = selectedEntities[i];

            info->sfCount += obj->hasScalarFields() ? 1 : 0;
            info->colorCount += obj->hasColors() ? 1 : 0;
            info->normalsCount += obj->hasNormals() ? 1 : 0;

            if (obj->isA(CV_TYPES::HIERARCHY_OBJECT)) {
                info->groupCount++;
            } else if (obj->isKindOf(CV_TYPES::POINT_CLOUD)) {
                ccGenericPointCloud* genericCloud =
                        ccHObjectCaster::ToGenericPointCloud(obj);
                info->cloudCount++;
                info->octreeCount +=
                        genericCloud->getOctree() != nullptr ? 1 : 0;
                ccPointCloud* qccCloud = ccHObjectCaster::ToPointCloud(obj);
                info->gridCound += qccCloud->gridCount();
            } else if (obj->isKindOf(CV_TYPES::MESH)) {
                info->meshCount++;

                if (obj->isKindOf(CV_TYPES::PLANE)) info->planeCount++;
            } else if (obj->isKindOf(CV_TYPES::POLY_LINE)) {
                info->polylineCount++;

                if (obj->isKindOf(CV_TYPES::CIRCLE)) {
                    info->circleCount++;
                }
            } else if (obj->isKindOf(CV_TYPES::LINESET)) {
                info->lineSetCount++;
            } else if (obj->isKindOf(CV_TYPES::SENSOR)) {
                info->sensorCount++;
                if (obj->isKindOf(CV_TYPES::GBL_SENSOR)) info->gblSensorCount++;
                if (obj->isKindOf(CV_TYPES::CAMERA_SENSOR))
                    info->cameraSensorCount++;
            } else if (obj->isKindOf(CV_TYPES::POINT_KDTREE)) {
                info->kdTreeCount++;
            }
        }
    }

    return selectedEntities.size();
}

Qt::DropActions ccDBRoot::supportedDropActions() const {
    return Qt::MoveAction;
}

Qt::ItemFlags ccDBRoot::flags(const QModelIndex& index) const {
    if (!index.isValid()) return Qt::NoItemFlags;

    Qt::ItemFlags defaultFlags = QAbstractItemModel::flags(index);

    // common flags
    defaultFlags |= (Qt::ItemIsUserCheckable | Qt::ItemIsEnabled |
                     Qt::ItemIsSelectable | Qt::ItemIsEditable);

    // class type based filtering
    const ccHObject* item =
            static_cast<const ccHObject*>(index.internalPointer());
    assert(item);
    if (item && !item->isLocked())  // locked items cannot be drag-dropped
    {
        if (item->isA(CV_TYPES::HIERARCHY_OBJECT) ||
            (item->isKindOf(CV_TYPES::POINT_CLOUD) &&
             CanDetachCloud(item)) ||  // vertices can't be displaced
            (item->isKindOf(CV_TYPES::MESH) &&
             !item->isA(CV_TYPES::SUB_MESH)) ||  // a sub-mesh can't leave its
                                                 // parent mesh
            item->isKindOf(CV_TYPES::IMAGE) ||
            item->isKindOf(CV_TYPES::LABEL_2D) ||
            item->isKindOf(CV_TYPES::CAMERA_SENSOR) ||
            item->isKindOf(CV_TYPES::PRIMITIVE) ||
            item->isKindOf(CV_TYPES::FACET) ||
            item->isKindOf(CV_TYPES::CUSTOM_H_OBJECT))

        {
            defaultFlags |= (Qt::ItemIsDragEnabled | Qt::ItemIsDropEnabled);
        } else if (item->isKindOf(CV_TYPES::POLY_LINE)) {
            const ccPolyline* poly = static_cast<const ccPolyline*>(item);
            // we can only displace a polyline if it is not dependent on it's
            // father!
            const ccHObject* polyVertices =
                    dynamic_cast<const ccHObject*>(poly->getAssociatedCloud());
            if (polyVertices != poly->getParent()) {
                defaultFlags |= (Qt::ItemIsDragEnabled | Qt::ItemIsDropEnabled);
            }
        } else if (item->isKindOf(CV_TYPES::LINESET)) {
            defaultFlags |= (Qt::ItemIsDragEnabled | Qt::ItemIsDropEnabled);
        } else if (item->isKindOf(CV_TYPES::VIEWPORT_2D_OBJECT)) {
            defaultFlags |= Qt::ItemIsDragEnabled;
        }
    }

    return defaultFlags;
}

QMap<int, QVariant> ccDBRoot::itemData(const QModelIndex& index) const {
    QMap<int, QVariant> map = QAbstractItemModel::itemData(index);

    if (index.isValid()) {
        const ccHObject* object =
                static_cast<const ccHObject*>(index.internalPointer());
        if (object) map.insert(Qt::UserRole, QVariant(object->getUniqueID()));
    }

    return map;
}

bool ccDBRoot::dropMimeData(const QMimeData* data,
                            Qt::DropAction action,
                            int destRow,
                            int destColumn,
                            const QModelIndex& destParent) {
    Q_UNUSED(destColumn);
    if (action != Qt::MoveAction) {
        return false;
    }

    // default mime type for QAbstractItemModel items)
    if (!data->hasFormat("application/x-qabstractitemmodeldatalist")) {
        return false;
    }

    // new parent (can't be a leaf object!)
    ccHObject* newParent =
            destParent.isValid()
                    ? static_cast<ccHObject*>(destParent.internalPointer())
                    : m_treeRoot;
    if (newParent && newParent->isLeaf()) {
        return false;
    }

    // decode data
    QByteArray encoded = data->data("application/x-qabstractitemmodeldatalist");
    QDataStream stream(&encoded, QIODevice::ReadOnly);
    while (!stream.atEnd()) {
        // decode current item index data (row, col, data 'roles' map)
        int srcRow, srcCol;
        QMap<int, QVariant> roleDataMap;
        stream >> srcRow >> srcCol >> roleDataMap;
        if (!roleDataMap.contains(Qt::UserRole)) continue;

        // selected item
        int uniqueID = roleDataMap.value(Qt::UserRole).toInt();
        ccHObject* item = m_treeRoot->find(uniqueID);
        if (!item) continue;
        // CVLog::Print(QString("[Drag & Drop] Source:
        // %1").arg(item->getName()));

        // old parent
        ccHObject* oldParent = item->getParent();
        // CVLog::Print(QString("[Drag & Drop] Parent: %1").arg(oldParent ?
        // oldParent->getName() : "none")));

        // let's check if we can actually move the entity
        if (oldParent) {
            if (item->isKindOf(CV_TYPES::POINT_CLOUD)) {
                // point cloud == mesh vertices?
                if (oldParent->isKindOf(CV_TYPES::MESH) &&
                    ccHObjectCaster::ToGenericMesh(oldParent)
                                    ->getAssociatedCloud() == item) {
                    if (oldParent != newParent) {
                        CVLog::Error(
                                tr("Vertices can't leave their parent mesh"));
                        return false;
                    }
                }
            } else if (item->isKindOf(CV_TYPES::MESH)) {
                // a sub-mesh can't leave its parent mesh
                if (item->isA(CV_TYPES::SUB_MESH)) {
                    assert(false);
                    CVLog::Error(tr("Sub-meshes can't leave their mesh group"));
                    return false;
                }
                // a mesh can't leave its associated cloud
                else if (oldParent->isKindOf(CV_TYPES::POINT_CLOUD) &&
                         ccHObjectCaster::ToGenericMesh(item)
                                         ->getAssociatedCloud() == oldParent) {
                    if (oldParent != newParent) {
                        CVLog::Error(
                                tr("Meshes can't leave their associated cloud "
                                   "(vertices set)"));
                        return false;
                    }
                }
            } else if (/*item->isKindOf(CV_TYPES::PRIMITIVE) || */ item
                               ->isKindOf(CV_TYPES::IMAGE)) {
                if (oldParent != newParent) {
                    CVLog::Error(
                            tr("This kind of entity can't leave their parent"));
                    return false;
                }
            } else if (oldParent != newParent) {
                // a label or a group of labels can't be moved to another cloud!
                // ccHObject::Container labels;
                // if (item->isA(CV_TYPES::LABEL_2D))
                //	labels.push_back(item);
                // else
                //	item->filterChildren(labels, true, CV_TYPES::LABEL_2D);

                ////for all labels in the sub-tree
                // for (ccHObject::Container::const_iterator it =
                // labels.begin(); it != labels.end(); ++it)
                //{
                //	if ((*it)->isA(CV_TYPES::LABEL_2D)) //Warning:
                // cc2DViewportLabel is also a kind of 'CV_TYPES::LABEL_2D'!
                //	{
                //		cc2DLabel* label = static_cast<cc2DLabel*>(*it);
                //		bool canMove = false;
                //		for (unsigned j = 0; j < label->size(); ++j)
                //		{
                //			assert(label->getPoint(j).cloud);
                //			//3 options to allow moving a label:
                //			if
                //(item->isAncestorOf(label->getPoint(j).cloud) //label's cloud
                // is inside sub-tree
                //				|| newParent ==
                // label->getPoint(j).cloud //destination is label's cloud
                //				||
                // label->getPoint(j).cloud->isAncestorOf(newParent))
                ////destination is below label's cloud
                //			{
                //				canMove = true;
                //				break;
                //			}
                //		}

                //		if (!canMove)
                //		{
                //			CVLog::Error("Labels (or group of) can't
                // leave their parent"); 			return false;
                //		}
                //	}
                //}
            }
        }

        // special case: moving an item inside the same 'parent'
        if (oldParent && newParent == oldParent) {
            int oldRow = oldParent->getChildIndex(item);
            if (destRow < 0) {
                assert(oldParent->getChildrenNumber() != 0);
                destRow = static_cast<int>(oldParent->getChildrenNumber()) - 1;
            } else if (oldRow < destRow) {
                assert(destRow > 0);
                --destRow;
            } else if (oldRow == destRow) {
                return false;  // nothing to do
            }
        }

        // remove link with old parent (only CHILD/PARENT related flags!)
        int itemDependencyFlags = item->getDependencyFlagsWith(
                oldParent);  // works even with nullptr
        int fatherDependencyFlags =
                oldParent ? oldParent->getDependencyFlagsWith(item) : 0;
        if (oldParent) {
            oldParent->removeDependencyFlag(item,
                                            ccHObject::DP_PARENT_OF_OTHER);
            item->removeDependencyFlag(oldParent,
                                       ccHObject::DP_PARENT_OF_OTHER);
        }

        // remove item from current position
        removeElement(item);

        // sets new parent
        assert(newParent);
        newParent->addChild(
                item, fatherDependencyFlags & ccHObject::DP_PARENT_OF_OTHER,
                destRow);
        item->addDependency(
                newParent, itemDependencyFlags & ccHObject::DP_PARENT_OF_OTHER);
        // restore other flags on old parent (as all flags have been removed
        // when calling removeElement!)
        if (oldParent) {
            oldParent->addDependency(
                    item,
                    fatherDependencyFlags & (~ccHObject::DP_PARENT_OF_OTHER));
            item->addDependency(
                    oldParent,
                    itemDependencyFlags & (~ccHObject::DP_PARENT_OF_OTHER));
        }

        // add item back
        addElement(item, false);
    }

    // MainWindow::RefreshAllGLWindow(false);
    MainWindow::TheInstance()->refreshAll(false, false);
    return true;
}

void ccDBRoot::expandBranch() { expandOrCollapseHoveredBranch(true); }

void ccDBRoot::collapseBranch() { expandOrCollapseHoveredBranch(false); }

void ccDBRoot::expandOrCollapseHoveredBranch(bool expand) {
    // not initialized?
    if (m_contextMenuPos.x() < 0 || m_contextMenuPos.y() < 0) return;

    QModelIndex clickIndex = m_dbTreeWidget->indexAt(m_contextMenuPos);
    if (!clickIndex.isValid()) return;
    ccHObject* item = static_cast<ccHObject*>(clickIndex.internalPointer());
    assert(item);

    if (!item || item->getChildrenNumber() == 0) return;

    // we recursively expand sub-branches
    ccHObject::Container toExpand;
    try {
        toExpand.push_back(item);
        while (!toExpand.empty()) {
            item = toExpand.back();
            toExpand.pop_back();

            QModelIndex itemIndex = index(item);
            if (itemIndex.isValid()) {
                if (expand)
                    m_dbTreeWidget->expand(itemIndex);
                else
                    m_dbTreeWidget->collapse(itemIndex);
            }

            assert(item->getChildrenNumber() != 0);
            for (unsigned i = 0; i < item->getChildrenNumber(); ++i) {
                if (item->getChild(i)->getChildrenNumber() != 0)
                    toExpand.push_back(item->getChild(i));
            }
        }
    } catch (const std::bad_alloc&) {
        // not enough memory!
    }
}

void ccDBRoot::alignCameraWithEntity(bool reverse) {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) return;

    ccHObject* obj =
            static_cast<ccHObject*>(selectedIndexes[0].internalPointer());
    if (!obj) return;

    // plane normal
    CCVector3d planeNormal;
    CCVector3d planeVertDir;
    CCVector3 center;

    if (obj->isA(CV_TYPES::LABEL_2D))  // 2D label with 3 points?
    {
        cc2DLabel* label = static_cast<cc2DLabel*>(obj);
        // work only with labels with 3 points!
        if (label->size() == 3) {
            const cc2DLabel::PickedPoint& A = label->getPickedPoint(0);
            const CCVector3* _A = A.cloud->getPoint(A.index);
            const cc2DLabel::PickedPoint& B = label->getPickedPoint(1);
            const CCVector3* _B = B.cloud->getPoint(B.index);
            const cc2DLabel::PickedPoint& C = label->getPickedPoint(2);
            const CCVector3* _C = C.cloud->getPoint(C.index);
            CCVector3 N = (*_B - *_A).cross(*_C - *_A);
            planeNormal = CCVector3d::fromArray(N.u);
            // planeVertDir = /*(*_B-*_A)*/win->getCurrentUpDir();
            center = (*_A + *_B + *_C) / 3;
        } else {
            assert(false);
            return;
        }
    } else if (obj->isA(CV_TYPES::PLANE))  // plane
    {
        ccPlane* plane = static_cast<ccPlane*>(obj);
        // 3rd column = plane normal!
        planeNormal = CCVector3d::fromArray(plane->getNormal().u);
        planeVertDir = CCVector3d::fromArray(
                plane->getTransformation().getColumnAsVec3D(1).u);
        center = plane->getOwnBB().getCenter();
    } else if (obj->isA(CV_TYPES::FACET))  // facet
    {
        ccFacet* facet = static_cast<ccFacet*>(obj);
        planeNormal = CCVector3d::fromArray(facet->getNormal().u);
        CCVector3d planeHorizDir(0, 1, 0);
        cloudViewer::CCMiscTools::ComputeBaseVectors(planeNormal, planeHorizDir,
                                                     planeVertDir);
        center = facet->getBB_recursive(false, false).getCenter();
    } else {
        assert(false);
        return;
    }

    // we can now make the camera look in the direction of the normal
    if (!reverse) planeNormal *= -1;

    // output the transformation matrix that would make this normal points
    // towards +Z
    {
        ccGLMatrixd transMat;
        transMat.setTranslation(-center);

        CVLog::Print(tr("[Align camera] Corresponding view matrix:"));
        CVLog::Print(
                tr("[Orientation] You can copy this matrix values (CTRL+C) and "
                   "paste them in the 'Apply transformation tool' dialog"));
    }
}

void ccDBRoot::gatherRecursiveInformation() {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) return;

    struct GlobalInfo {
        // properties
        unsigned pointCount;
        unsigned triangleCount;
        unsigned colorCount;
        unsigned normalCount;
        unsigned materialCount;
        unsigned scalarFieldCount;

        // entities
        unsigned cloudCount;
        unsigned meshCount;
        unsigned octreeCount;
        unsigned imageCount;
        unsigned sensorCount;
        unsigned labelCount;
    } info;

    memset(&info, 0, sizeof(GlobalInfo));

    // init the list of entities to process
    ccHObject::Container toProcess;
    try {
        toProcess.resize(selCount);
    } catch (const std::bad_alloc&) {
        CVLog::Error(tr("Not engough memory"));
        return;
    }

    for (int i = 0; i < selCount; ++i) {
        toProcess[i] =
                static_cast<ccHObject*>(selectedIndexes[i].internalPointer());
    }

    ccHObject::Container alreadyProcessed;
    while (!toProcess.empty()) {
        ccHObject* ent = toProcess.back();
        toProcess.pop_back();

        // we don't process entities twice!
        if (std::find(alreadyProcessed.begin(), alreadyProcessed.end(), ent) !=
            alreadyProcessed.end()) {
            continue;
        }

        // gather information from current entity
        if (ent->isA(CV_TYPES::POINT_CLOUD)) {
            ccPointCloud* cloud = static_cast<ccPointCloud*>(ent);
            info.cloudCount++;

            unsigned cloudSize = cloud->size();
            info.pointCount += cloudSize;
            info.colorCount += (cloud->hasColors() ? cloudSize : 0);
            info.normalCount += (cloud->hasNormals() ? cloudSize : 0);
            info.scalarFieldCount += cloud->getNumberOfScalarFields();
        } else if (ent->isKindOf(CV_TYPES::MESH)) {
            ccMesh* mesh = static_cast<ccMesh*>(ent);

            info.meshCount++;
            unsigned meshSize = mesh->size();
            info.triangleCount += meshSize;
            info.normalCount += (mesh->hasTriNormals() ? meshSize : 0);
            info.materialCount += 0;
        } else if (ent->isKindOf(CV_TYPES::LABEL_2D)) {
            info.labelCount++;
        } else if (ent->isKindOf(CV_TYPES::SENSOR)) {
            info.sensorCount++;
        } else if (ent->isKindOf(CV_TYPES::POINT_OCTREE)) {
            info.octreeCount++;
        } else if (ent->isKindOf(CV_TYPES::IMAGE)) {
            info.imageCount++;
        }

        // we can add its children to the 'toProcess' list and itself to the
        // 'processed' list
        try {
            for (unsigned i = 0; i < ent->getChildrenNumber(); ++i) {
                toProcess.push_back(ent->getChild(i));
            }
            alreadyProcessed.push_back(ent);
        } catch (const std::bad_alloc&) {
            CVLog::Error(tr("Not engough memory"));
            return;
        }
    }

    // output information
    {
        QStringList infoStr;

        const QString separator("--------------------------");

        infoStr << tr("Point(s):\t\t%1").arg(info.pointCount);
        infoStr << tr("Triangle(s):\t\t%1").arg(info.triangleCount);

        infoStr << separator;
        if (info.colorCount)
            infoStr << tr("Color(s):\t\t%1").arg(info.colorCount);
        if (info.normalCount)
            infoStr << tr("Normal(s):\t\t%1").arg(info.normalCount);
        if (info.scalarFieldCount)
            infoStr << tr("Scalar field(s):\t\t%1").arg(info.scalarFieldCount);
        if (info.materialCount)
            infoStr << tr("Material(s):\t\t%1").arg(info.materialCount);

        infoStr << separator;
        infoStr << tr("Cloud(s):\t\t%1").arg(info.cloudCount);
        infoStr << tr("Mesh(es):\t\t%1").arg(info.meshCount);
        if (info.octreeCount)
            infoStr << tr("Octree(s):\t\t%1").arg(info.octreeCount);
        if (info.imageCount)
            infoStr << tr("Image(s):\t\t%1").arg(info.imageCount);
        if (info.labelCount)
            infoStr << tr("Label(s):\t\t%1").arg(info.labelCount);
        if (info.sensorCount)
            infoStr << tr("Sensor(s):\t\t%1").arg(info.sensorCount);

        // display info box
        QMessageBox::information(MainWindow::TheInstance(), tr("Information"),
                                 infoStr.join("\n"));
    }
}

void ccDBRoot::sortChildrenAZ() { sortSelectedEntitiesChildren(SORT_A2Z); }

void ccDBRoot::sortChildrenZA() { sortSelectedEntitiesChildren(SORT_Z2A); }

void ccDBRoot::sortChildrenType() {
    sortSelectedEntitiesChildren(SORT_BY_TYPE);
}

void ccDBRoot::sortSelectedEntitiesChildren(SortRules sortRule) {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) return;

    for (int i = 0; i < selCount; ++i) {
        ccHObject* item =
                static_cast<ccHObject*>(selectedIndexes[i].internalPointer());
        unsigned childCount = (item ? item->getChildrenNumber() : 0);
        if (childCount > 1) {
            // remove all children from DB tree
            beginRemoveRows(selectedIndexes[i], 0, childCount - 1);

            // row removal operation (end)
            endRemoveRows();

            // sort
            for (unsigned k = 0; k < childCount - 1; ++k) {
                unsigned firstChildIndex = k;
                ccHObject* firstChild = item->getChild(k);
                QString firstChildName = firstChild->getName().toUpper();

                for (unsigned j = k + 1; j < childCount; ++j) {
                    bool swap = false;
                    QString currentName =
                            item->getChild(j)->getName().toUpper();
                    switch (sortRule) {
                        case SORT_A2Z:
                            swap = (firstChildName.compare(currentName) > 0);
                            break;
                        case SORT_Z2A:
                            swap = (firstChildName.compare(currentName) < 0);
                            break;
                        case SORT_BY_TYPE:
                            if (firstChild->getClassID() ==
                                item->getChild(j)->getClassID())
                                swap = (firstChildName.compare(currentName) >
                                        0);  // A2Z in second choice
                            else
                                swap = (firstChild->getClassID() >
                                        item->getChild(j)->getClassID());
                            break;
                    }

                    if (swap) {
                        firstChildIndex = j;
                        firstChildName = currentName;
                    }
                }

                if (k != firstChildIndex)
                    item->swapChildren(k, firstChildIndex);
            }

            // add children back
            beginInsertRows(selectedIndexes[i], 0, childCount - 1);

            // row insertion operation (end)
            endInsertRows();
        }
    }
}

void ccDBRoot::selectByTypeAndName() {
    ccSelectChildrenDlg scDlg(MainWindow::TheInstance());
    scDlg.addType(tr("Point cloud"), CV_TYPES::POINT_CLOUD);
    scDlg.addType(tr("Poly-line"), CV_TYPES::POLY_LINE);
    scDlg.addType(tr("Line set"), CV_TYPES::LINESET);
    scDlg.addType(tr("Mesh"), CV_TYPES::MESH);
    scDlg.addType(tr("  Sub-mesh"), CV_TYPES::SUB_MESH);
    scDlg.addType(tr("  Primitive"), CV_TYPES::PRIMITIVE);
    scDlg.addType(tr("    Plane"), CV_TYPES::PLANE);
    scDlg.addType(tr("    Sphere"), CV_TYPES::SPHERE);
    scDlg.addType(tr("    Torus"), CV_TYPES::TORUS);
    scDlg.addType(tr("    Cylinder"), CV_TYPES::CYLINDER);
    scDlg.addType(tr("    Cone"), CV_TYPES::CONE);
    scDlg.addType(tr("    Box"), CV_TYPES::BOX);
    scDlg.addType(tr("    Dish"), CV_TYPES::DISH);
    scDlg.addType(tr("    Disc"), CV_TYPES::DISC);
    scDlg.addType(tr("    Extrusion"), CV_TYPES::EXTRU);
    scDlg.addType(tr("Sensor"), CV_TYPES::SENSOR);
    scDlg.addType(tr("  GBL/TLS sensor"), CV_TYPES::GBL_SENSOR);
    scDlg.addType(tr("  Camera sensor"), CV_TYPES::CAMERA_SENSOR);
    scDlg.addType(tr("Image"), CV_TYPES::IMAGE);
    scDlg.addType(tr("Facet"), CV_TYPES::FACET);
    scDlg.addType(tr("Label"), CV_TYPES::LABEL_2D);
    scDlg.addType(tr("Area label"), CV_TYPES::VIEWPORT_2D_LABEL);
    scDlg.addType(tr("Octree"), CV_TYPES::POINT_OCTREE);
    scDlg.addType(tr("Kd-tree"), CV_TYPES::POINT_KDTREE);
    scDlg.addType(tr("Viewport"), CV_TYPES::VIEWPORT_2D_OBJECT);
    scDlg.addType(tr("Custom Types"), CV_TYPES::CUSTOM_H_OBJECT);

    if (!scDlg.exec()) return;

    // for type checking
    CV_CLASS_ENUM type = CV_TYPES::OBJECT;  // all objects are matched by def
    bool exclusive = false;

    if (scDlg.getTypeIsUsed())  // we are using type checking
    {
        type = scDlg.getSelectedType();

        // some types are exclusive, some are generic, and some can be both
        //(e.g. Meshes)
        //
        // For generic-only types the match type gets overridden and forced to
        // false because exclusive match makes no sense!
        switch (type) {
            case CV_TYPES::HIERARCHY_OBJECT:  // returned if no type is selected
                                              // (i.e. all objects are
                                              // selected!)
            case CV_TYPES::PRIMITIVE:
            case CV_TYPES::SENSOR:
            case CV_TYPES::IMAGE:
                exclusive = false;
                break;
            default:
                exclusive = scDlg.getStrictMatchState();
                break;
        }
    }

    // for name matching - def values
    bool regex = false;
    QString name;  // an empty string by default

    if (scDlg.getNameMatchIsUsed()) {
        regex = scDlg.getNameIsRegex();
        name = scDlg.getSelectedName();
    }

    selectChildrenByTypeAndName(type, exclusive, name, regex);
}

/* name is optional, if passed it is used to restrict the selection by type */
void ccDBRoot::selectChildrenByTypeAndName(CV_CLASS_ENUM type,
                                           bool typeIsExclusive /*=true*/,
                                           QString name /*=QString()*/,
                                           bool nameIsRegex /*= false*/) {
    // not initialized?
    if (m_contextMenuPos.x() < 0 || m_contextMenuPos.y() < 0) return;

    QModelIndex clickIndex = m_dbTreeWidget->indexAt(m_contextMenuPos);
    if (!clickIndex.isValid()) return;
    ccHObject* item = static_cast<ccHObject*>(clickIndex.internalPointer());
    assert(item);

    if (!item || item->getChildrenNumber() == 0) return;

    ccHObject::Container filteredByType;
    item->filterChildren(filteredByType, true, type, typeIsExclusive);

    // The case of an empty filteredByType is handled implicitly, to make
    // the ctrlPushed behavior below more consistent (i.e. when no object
    // is found and Control was NOT pressed the selection will still be
    // cleared).
    ccHObject::Container toSelect;
    try {
        if (name.isEmpty()) {
            toSelect = filteredByType;
        } else {
            for (size_t i = 0; i < filteredByType.size(); ++i) {
                ccHObject* child = filteredByType[i];

                if (nameIsRegex)  // regex matching
                {
                    QRegularExpression re(name);
                    QRegularExpressionMatch match = re.match(child->getName());
                    bool hasMatch = match.hasMatch();  // true
                    if (hasMatch) toSelect.push_back(child);

                }

                else if (child->getName().compare(name) ==
                         0)  // simple comparison
                    toSelect.push_back(child);
            }
        }
    } catch (const std::bad_alloc&) {
        CVLog::Warning(tr("[selectChildrenByTypeAndName] Not enough memory"));
        return;
    }

    bool ctrlPushed = (QApplication::keyboardModifiers() & Qt::ControlModifier);
    selectEntities(toSelect, ctrlPushed);
}

void ccDBRoot::toggleSelectedEntitiesProperty(TOGGLE_PROPERTY prop) {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) return;

    hidePropertiesView();
    auto* undoMgr = ecvViewManager::instance().undoManager();

    for (int i = 0; i < selCount; ++i) {
        ccHObject* item =
                static_cast<ccHObject*>(selectedIndexes[i].internalPointer());
        if (!item) {
            assert(false);
            continue;
        }

        auto refreshAll = []() { MainWindow::TheInstance()->refreshAll(); };

        switch (prop) {
            case TG_ENABLE: {
                bool wasBefore = item->isEnabled();
                item->setEnabled(!wasBefore);
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("enabled"),
                            wasBefore, !wasBefore,
                            [item](const bool& v) { item->setEnabled(v); },
                            refreshAll,
                            tr("Toggle enable '%1'").arg(item->getName())));
                }
            } break;
            case TG_VISIBLE: {
                bool wasBefore = item->isVisible();
                item->toggleVisibility();
                item->setForceRedrawRecursive(true);
                if (item->getClassID() == CV_TYPES::HIERARCHY_OBJECT &&
                    item->getChildrenNumber() > 0) {
                    toggleFolderChildrenVisibility(
                            item, item->isVisible() && item->isEnabled());
                }
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("visible"),
                            wasBefore, !wasBefore,
                            [item](const bool& v) {
                                item->setVisible(v);
                                item->setForceRedrawRecursive(true);
                            },
                            refreshAll,
                            tr("Toggle visibility '%1'").arg(item->getName())));
                }
            } break;
            case TG_COLOR: {
                bool wasBefore = item->colorsShown();
                item->toggleColors();
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("colorsShown"),
                            wasBefore, !wasBefore,
                            [item](const bool& v) { item->showColors(v); },
                            refreshAll,
                            tr("Toggle colors '%1'").arg(item->getName())));
                }
            } break;
            case TG_NORMAL: {
                bool wasBefore = item->normalsShown();
                item->toggleNormals();
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("normalsShown"),
                            wasBefore, !wasBefore,
                            [item](const bool& v) { item->showNormals(v); },
                            refreshAll,
                            tr("Toggle normals '%1'").arg(item->getName())));
                }
            } break;
            case TG_SF: {
                bool wasBefore = item->sfShown();
                item->toggleSF();
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("sfShown"),
                            wasBefore, !wasBefore,
                            [item](const bool& v) { item->showSF(v); },
                            refreshAll,
                            tr("Toggle SF '%1'").arg(item->getName())));
                }
            } break;
            case TG_3D_NAME: {
                bool wasBefore = item->nameShownIn3D();
                item->toggleShowName();
                if (undoMgr) {
                    undoMgr->push(new ecvPropertyChangeCommand<bool>(
                            item->getUniqueID(), QStringLiteral("showNameIn3D"),
                            wasBefore, !wasBefore,
                            [item](const bool& v) { item->showNameIn3D(v); },
                            refreshAll,
                            tr("Toggle 3D name '%1'").arg(item->getName())));
                }
            } break;
        }
    }

    updatePropertiesView();

    if (TG_ENABLE == prop || TG_VISIBLE == prop || TG_3D_NAME == prop) {
        MainWindow::TheInstance()->refreshAll(true, false);
    } else {
        MainWindow::TheInstance()->refreshAll();
    }
}

namespace {

//! True when any entity in the subtree carries the given name.
bool treeContainsName(const ccHObject* root, const QString& name) {
    if (!root) return false;
    if (root->getName() == name) return true;
    for (unsigned i = 0; i < root->getChildrenNumber(); ++i) {
        if (treeContainsName(root->getChild(i), name)) return true;
    }
    return false;
}

//! Unique entity name: base, base_2, base_3, ...
QString uniqueEntityName(const ccHObject* root, QString base) {
    if (!treeContainsName(root, base)) return base;
    for (int i = 2;; ++i) {
        const QString candidate = QStringLiteral("%1_%2").arg(base).arg(i);
        if (!treeContainsName(root, candidate)) return candidate;
    }
}

//! Human-readable entity name from a metadata key
//! ("RFDetr/Det1/mask_png" -> "RFDetr_Det1_mask").
QString entityNameFromMetaKey(const QString& key) {
    QString name = key;
    name.replace(QLatin1Char('/'), QLatin1Char('_'));
    if (name.endsWith(QStringLiteral("_png"))) {
        name.chop(4);
    }
    return name;
}

}  // namespace

void ccDBRoot::exportMetadataImage(const QImage& image, const QString& key) {
    if (image.isNull()) return;
    const QString name =
            uniqueEntityName(m_treeRoot, entityNameFromMetaKey(key));
    auto* img = new ccImage(image, name);
    addElement(img, true);
    CVLog::Print(tr("[DB] Exported metadata image '%1'.").arg(name));
}

void ccDBRoot::exportAllMetadataImages(
        const QVector<QPair<QString, QImage>>& images) {
    if (images.isEmpty()) return;
    auto* group = new ccHObject(tr("Masks"));
    for (const auto& entry : images) {
        if (entry.second.isNull()) continue;
        const QString name = uniqueEntityName(
                m_treeRoot, entityNameFromMetaKey(entry.first));
        group->addChild(new ccImage(entry.second, name));
    }
    if (group->getChildrenNumber() == 0) {
        delete group;
        return;
    }
    addElement(group, true);
    CVLog::Print(tr("[DB] Exported %1 metadata image(s) into '%2'.")
                         .arg(group->getChildrenNumber())
                         .arg(group->getName()));
}

void ccDBRoot::addEmptyGroup() {
    // not initialized?
    if (m_contextMenuPos.x() < 0 || m_contextMenuPos.y() < 0) return;

    QModelIndex index = m_dbTreeWidget->indexAt(m_contextMenuPos);
    ccHObject* newGroup = new ccHObject(tr("Group"));
    if (index.isValid()) {
        ccHObject* parent = static_cast<ccHObject*>(index.internalPointer());
        if (parent) parent->addChild(newGroup);
    }

    addElement(newGroup);
}

void ccDBRoot::enableBubbleViewMode() {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) return;

    for (int i = 0; i < selCount; ++i) {
        ccHObject* item =
                static_cast<ccHObject*>(selectedIndexes[i].internalPointer());
        if (item && item->isA(CV_TYPES::GBL_SENSOR)) {
            static_cast<ccGBLSensor*>(item)->applyViewport();
        }
    }

    // MainWindow::RefreshAllGLWindow(false);
    MainWindow::TheInstance()->refreshAll();
}

void ccDBRoot::editLabelScalarValue() {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) {
        return;
    }

    ccHObject* obj =
            static_cast<ccHObject*>(selectedIndexes[0].internalPointer());
    cc2DLabel* label = ccHObjectCaster::To2DLabel(obj);
    if (!label || label->size() != 1) {
        return;
    }

    const cc2DLabel::PickedPoint& P = label->getPickedPoint(0);
    if (!P.cloud) {
        assert(false);
        return;
    }

    if (!P.cloud->isA(CV_TYPES::POINT_CLOUD) || !P.cloud->hasScalarFields()) {
        return;
    }

    ccPointCloud* pc = static_cast<ccPointCloud*>(P.cloud);
    ccScalarField* sf = pc->getCurrentDisplayedScalarField();
    if (!sf) {
        CVLog::Warning(tr("[editLabelScalarValue] No active scalar field"));
        return;
    }

    ScalarType s = sf->getValue(P.index);

    bool ok = false;
    double newValue = QInputDialog::getDouble(
            MainWindow::TheInstance(), tr("Edit scalar value"),
            QString("%1 (%2) =").arg(sf->getName()).arg(P.index), s,
            -2147483647, 2147483647, 6, &ok);
    if (!ok) {
        // process cancelled by the user
        return;
    }

    ScalarType newS = static_cast<ScalarType>(newValue);
    if (s != newS) {
        sf->setValue(P.index, newS);
        sf->computeMinAndMax();
        pc->redrawDisplay();

        auto* undoMgr = ecvViewManager::instance().undoManager();
        if (undoMgr) {
            std::vector<ScalarType> beforeVals = {s};
            std::vector<ScalarType> afterVals = {newS};
            int sfIdx = pc->getScalarFieldIndexByName(sf->getName());
            undoMgr->push(new ecvScalarFieldEditCommand(
                    pc, sfIdx, P.index, beforeVals, afterVals,
                    [pc]() { pc->redrawDisplay(); },
                    tr("Edit scalar value '%1'[%2]")
                            .arg(sf->getName())
                            .arg(P.index)));
        }
    }
}

void ccDBRoot::exportImages() {
    QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();
    QModelIndexList selectedIndexes = qism->selectedIndexes();
    int selCount = selectedIndexes.size();
    if (selCount == 0) {
        return;
    }

    // find the images in the current selection
    std::set<ccImage*> images;
    try {
        for (int i = 0; i < selCount; ++i) {
            ccHObject* item = static_cast<ccHObject*>(
                    selectedIndexes[i].internalPointer());
            if (item->isKindOf(CV_TYPES::IMAGE)) {
                images.insert(ccHObjectCaster::ToImage(item));
            } else {
                // look for the children
                ccHObject::Container filteredChildren;
                if (item->filterChildren(filteredChildren, true,
                                         CV_TYPES::IMAGE) != 0) {
                    for (ccHObject* obj : filteredChildren) {
                        images.insert(ccHObjectCaster::ToImage(obj));
                    }
                }
            }
        }
    } catch (const std::bad_alloc&) {
        CVLog::Error(tr("Not enough memory"));
        return;
    }

    if (images.empty()) {
        CVLog::Warning(tr("No image in selection"));
        return;
    }

    // get default export folder from persistent settings
    QString saveDirectoryName;
    {
        QSettings settings;
        settings.beginGroup("SaveFile");
        QString currentPath =
                settings.value("CurrentPath", QDir::homePath()).toString();

        saveDirectoryName = QFileDialog::getExistingDirectory(
                MainWindow::TheInstance(), tr("Choose destination directory"),
                currentPath,
                QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);

        if (saveDirectoryName.isEmpty()) {
            // process cancelled by the user
            return;
        }

        // save last saving location
        settings.setValue("CurrentPath", saveDirectoryName);
        settings.endGroup();
    }

    QDir saveDirectory(saveDirectoryName);

    if (false == saveDirectory.exists()) {
        CVLog::Error(tr("Directory doesn't exist"));
        return;
    }

    ecvProgressDialog pDlg(true, MainWindow::TheInstance());
    pDlg.setRange(0, static_cast<int>(images.size()));
    pDlg.setWindowTitle(tr("Export images"));
    pDlg.start();
    pDlg.show();
    QCoreApplication::processEvents();

    // Save the images to the provided directory
    int overwriteImagesAnswer = QMessageBox::StandardButton::Default;
    QMap<QString, size_t> duplicateNameCounter;
    int imageCounter = 0;
    for (const ccImage* image : images) {
        QString baseName = image->getName();
        {
            // make sure the name is unique
            if (duplicateNameCounter.contains(baseName)) {
                baseName +=
                        QString("_%1").arg(duplicateNameCounter[baseName] + 1);
            }
            duplicateNameCounter[baseName] += 1;
        }

        baseName += QStringLiteral(".png");
        QString filename = saveDirectory.absoluteFilePath(baseName);

        bool skipImage = false;
        if (QFile(filename).exists()) {
            if (overwriteImagesAnswer == QMessageBox::StandardButton::Default) {
                // first time: ask the question to the user
                overwriteImagesAnswer = QMessageBox::question(
                        MainWindow::TheInstance(), tr("Overwriting files"),
                        tr("Overwrite existing files?"),
                        QMessageBox::StandardButton::YesToAll,
                        QMessageBox::StandardButton::NoToAll);
            }

            if (overwriteImagesAnswer == QMessageBox::StandardButton::NoToAll) {
                CVLog::Warning(tr("Image %1 has not been saved so as to not "
                                  "overwrite an existing file")
                                       .arg(baseName));
                skipImage = true;
            }
        }

        if (!skipImage) {
            image->data().save(filename);
        }

        if (pDlg.isCancelRequested()) {
            break;
        }
        pDlg.setValue(++imageCounter);
    }

    pDlg.stop();
    CVLog::Print(tr("[Export images] %1 image(s) exported").arg(imageCounter));
}

void ccDBRoot::showContextMenu(const QPoint& menuPos) {
    m_contextMenuPos = menuPos;

    // build custom context menu
    QMenu menu;

    QModelIndex index = m_dbTreeWidget->indexAt(menuPos);
    if (index.isValid()) {
        QItemSelectionModel* qism = m_dbTreeWidget->selectionModel();

        // selected items?
        QModelIndexList selectedIndexes = qism->selectedIndexes();
        int selCount = selectedIndexes.size();
        if (selCount) {
            bool toggleVisibility = false;
            bool toggleOtherProperties = false;
            bool toggleMaterials = false;
            bool hasMoreThanOneChild = false;
            bool hasExactlyOnePlanarEntity = false;
            bool leafObject = false;
            bool hasExacltyOneGBLSenor = false;
            bool hasExactlyOnePlane = false;
            bool canEditLabelScalarValue = false;
            bool hasImages = false;
            for (int i = 0; i < selCount; ++i) {
                ccHObject* item = static_cast<ccHObject*>(
                        selectedIndexes[i].internalPointer());
                if (!item) {
                    assert(false);
                    continue;
                }
                if (item->getChildrenNumber() > 1) {
                    hasMoreThanOneChild = true;
                }
                leafObject |= item->isLeaf();
                if (!item->isA(CV_TYPES::HIERARCHY_OBJECT)) {
                    toggleVisibility = true;
                    if (item->isKindOf(CV_TYPES::POINT_CLOUD)) {
                        toggleOtherProperties = true;
                    } else if (item->isKindOf(CV_TYPES::MESH)) {
                        toggleMaterials = true;
                        toggleOtherProperties = true;
                    }
                    if (item->isKindOf(CV_TYPES::IMAGE)) {
                        hasImages = true;
                    }

                    // check for images in children
                    ccHObject::Container filteredChildren;
                    if (item->filterChildren(filteredChildren, true,
                                             CV_TYPES::IMAGE) != 0) {
                        hasImages = true;
                    }

                    if (selCount == 1) {
                        if (item->isA(CV_TYPES::LABEL_2D)) {
                            hasExactlyOnePlanarEntity =
                                    (static_cast<cc2DLabel*>(item)->size() ==
                                     3);
                            cc2DLabel* label = ccHObjectCaster::To2DLabel(item);
                            if (label) {
                                canEditLabelScalarValue =
                                        (label->size() == 1 &&
                                         label->getPickedPoint(0).cloud &&
                                         label->getPickedPoint(0)
                                                 .cloud->hasScalarFields() &&
                                         label->getPickedPoint(0).cloud->isA(
                                                 CV_TYPES::POINT_CLOUD) &&
                                         static_cast<ccPointCloud*>(
                                                 label->getPickedPoint(0).cloud)
                                                         ->getCurrentDisplayedScalarField() !=
                                                 0);
                            } else {
                                assert(false);
                            }
                        } else if (item->isA(CV_TYPES::PLANE) ||
                                   item->isA(CV_TYPES::FACET)) {
                            hasExactlyOnePlanarEntity = true;
                            hasExactlyOnePlane =
                                    item->isKindOf(CV_TYPES::PLANE);
                        } else if (item->isA(CV_TYPES::GBL_SENSOR)) {
                            hasExacltyOneGBLSenor = true;
                        }
                    }
                }
            }

            if (hasExactlyOnePlanarEntity) {
                menu.addAction(m_alignCameraWithEntity);
                menu.addAction(m_alignCameraWithEntityReverse);
                menu.addSeparator();
            }
            if (hasExactlyOnePlane) {
                // MainWindow::TheInstance()->addEditPlaneAction( menu );
            }
            if (hasExacltyOneGBLSenor) {
                menu.addAction(m_enableBubbleViewMode);
            }

            menu.addAction(m_gatherInformation);
            menu.addSeparator();
            menu.addAction(m_toggleSelectedEntities);
            if (toggleVisibility) {
                menu.addAction(m_toggleSelectedEntitiesVisibility);
            }
            if (toggleOtherProperties) {
                menu.addAction(m_toggleSelectedEntitiesColor);
                menu.addAction(m_toggleSelectedEntitiesNormals);
                menu.addAction(m_toggleSelectedEntitiesSF);
            }
            if (toggleMaterials) {
                menu.addAction(m_toggleSelectedEntitiesMat);
            }
            menu.addAction(m_toggleSelectedEntities3DName);
            menu.addSeparator();
            menu.addAction(m_deleteSelectedEntities);
            if (selCount == 1 && hasMoreThanOneChild) {
                menu.addSeparator();
                menu.addAction(m_sortChildrenAZ);
                menu.addAction(m_sortChildrenZA);
                menu.addAction(m_sortChildrenType);
            }

            if (selCount == 1 && !leafObject) {
                menu.addSeparator();
                menu.addAction(m_selectByTypeAndName);
                menu.addSeparator();
                menu.addAction(m_addEmptyGroup);
            }

            if (hasImages) {
                menu.addSeparator();
                menu.addAction(m_exportImages);
            }

            if (canEditLabelScalarValue) {
                menu.addSeparator();
                menu.addAction(m_editLabelScalarValue);
            }

            if (toggleVisibility &&
                ecvViewManager::instance().viewCount() > 1) {
                menu.addSeparator();
                QMenu* moveMenu = menu.addMenu(QIcon(), tr("Move to View"));
                moveMenu->addAction(
                        tr("None (All Views)"), [this, selectedIndexes]() {
                            moveSelectedToView(nullptr, selectedIndexes);
                        });
                const auto& views = ecvViewManager::instance().getAllViews();
                for (auto* view : views) {
                    if (!view) continue;
                    moveMenu->addAction(
                            view->getTitle(), [this, view, selectedIndexes]() {
                                moveSelectedToView(view, selectedIndexes);
                            });
                }
            }

            menu.addSeparator();
        }

        menu.addAction(m_expandBranch);
        menu.addAction(m_collapseBranch);
    } else {
        menu.addSeparator();
        menu.addAction(m_addEmptyGroup);
    }

    menu.exec(m_dbTreeWidget->mapToGlobal(menuPos));
}

void ccDBRoot::moveSelectedToView(ecvGenericGLDisplay* view,
                                  const QModelIndexList& indexes) {
    if (!view) return;

    ccBBox movedBB;
    for (const auto& idx : indexes) {
        auto* item = static_cast<ccHObject*>(idx.internalPointer());
        if (!item) continue;
        ecvViewManager::instance().moveEntityToView(item, view);

        ccBBox itemBB = item->getDisplayBB_recursive(false, view);
        if (itemBB.isValid()) {
            movedBB += itemBB;
        }
    }

    // Defer zoom-to-fit until after queued redraw / representationChanged
    // handlers finish creating VTK actors in the target view.
    auto* viewObject = dynamic_cast<QObject*>(view);
    const ccBBox zoomBox = movedBB;
    QTimer::singleShot(0, viewObject, [viewObject, view, zoomBox]() {
        QTimer::singleShot(50, viewObject, [view, zoomBox]() {
            if (!view) return;
            if (zoomBox.isValid()) {
                view->updateConstellationCenterAndZoom(&zoomBox);
            } else {
                view->updateConstellationCenterAndZoom();
            }
        });
    });

    updatePropertiesView();
}

QItemSelectionModel::SelectionFlags ccCustomQTreeView::selectionCommand(
        const QModelIndex& index, const QEvent* event /*=0*/) const {
    if (index.isValid()) {
        // special case: labels can only be merged with labels!
        QModelIndexList selectedIndexes = selectionModel()->selectedIndexes();
        if (!selectedIndexes.empty() && !selectionModel()->isSelected(index)) {
            ccHObject* selectedItem =
                    static_cast<ccHObject*>(index.internalPointer());
            if (selectedItem &&
                selectedItem->isA(CV_TYPES::LABEL_2D) !=
                        static_cast<ccHObject*>(
                                selectedIndexes[0].internalPointer())
                                ->isA(CV_TYPES::LABEL_2D))
                return QItemSelectionModel::ClearAndSelect;
        }
    }

    return QTreeView::selectionCommand(index, event);
}
