// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/**
 * @file cvSelectionPipeline.cpp
 * @brief Implementation of selection pipeline and VTK selection handling.
 */

// VTK's GL loader must precede Qt's OpenGL headers.
#include <vtkVersion.h>
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
#include <vtk_glad.h>
#else
#include <vtk_glew.h>
#endif

#include "cvHardwareSelector.h"
#include "cvSelectionPipeline.h"

// LOCAL
#include <ecvDisplayTools.h>

#include "Visualization/VtkVis.h"
#include "cvSelectionAlgebra.h"
#include "cvSelectionData.h"

// CV_CORE_LIB
#include <CVLog.h>

// STL
#include <algorithm>
#include <cmath>
#include <vector>

// Qt
#include <QApplication>
#include <QCheckBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QLabel>
#include <QSet>
#include <QSettings>
#include <QStyle>
#include <QVBoxLayout>

// VTK
#include <vtkActor.h>
#include <vtkCell.h>
#include <vtkCellData.h>
#include <vtkCompositeDataDisplayAttributes.h>
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 5, 0)
#include <vtkCompositePolyDataMapper.h>
#else
#include <vtkCompositePolyDataMapper2.h>
#endif
#include <vtkDataObject.h>
#include <vtkDataSet.h>
#include <vtkExtractSelectedFrustum.h>
#include <vtkIdTypeArray.h>
#include <vtkInformation.h>
#include <vtkIntArray.h>
#include <vtkMapper.h>
#include <vtkMultiBlockDataSet.h>
#include <vtkPlanes.h>
#include <vtkPointData.h>
#include <vtkPolyData.h>
#include <vtkProp.h>
#include <vtkPropCollection.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSelection.h>
#include <vtkSelectionNode.h>
#include <vtkTransform.h>
#include <vtkTransformPolyDataFilter.h>

// Qt
#include <QMap>

//-----------------------------------------------------------------------------
namespace {

// Expand thin/single-pixel rubber bands so HW selection captures sub-pixel
// points.
bool normalizeSelectionRegion(int region[4],
                              bool forPoints,
                              unsigned int pointPickingRadius,
                              vtkRenderer* renderer) {
    int x0 = std::min(region[0], region[2]);
    int x1 = std::max(region[0], region[2]);
    int y0 = std::min(region[1], region[3]);
    int y1 = std::max(region[1], region[3]);

    bool isSinglePixelClick = (x0 == x1 && y0 == y1);

    if (!isSinglePixelClick) {
        constexpr int kMinSpan = 2;
        if (x1 - x0 < kMinSpan) {
            const int cx = (x0 + x1) / 2;
            x0 = cx - kMinSpan / 2;
            x1 = cx + kMinSpan / 2;
        }
        if (y1 - y0 < kMinSpan) {
            const int cy = (y0 + y1) / 2;
            y0 = cy - kMinSpan / 2;
            y1 = cy + kMinSpan / 2;
        }

        if (forPoints && pointPickingRadius > 0) {
            int pad = static_cast<int>(pointPickingRadius / 8);
            pad = std::max(1, std::min(pad, 8));
            x0 -= pad;
            y0 -= pad;
            x1 += pad;
            y1 += pad;
        }
    }

    // VTK's capture and generation APIs take unsigned coordinates. Intersect
    // after padding so a border pick cannot wrap a negative origin to UINT_MAX.
    const int* origin = renderer->GetOrigin();
    const int* size = renderer->GetSize();
    region[0] = std::max(x0, origin[0]);
    region[1] = std::max(y0, origin[1]);
    region[2] = std::min(x1, origin[0] + size[0] - 1);
    region[3] = std::min(y1, origin[1] + size[1] - 1);
    return region[0] <= region[2] && region[1] <= region[3];
}

}  // namespace

std::set<vtkProp*> cvSelectionPipeline::dataSelectionProps(
        Visualization::VtkVis* viewer) {
    std::set<vtkProp*> result;
    auto* root = ecvDisplayTools::GetSceneDB();
    if (!viewer || !root) return result;

    // Walk the actual DB, not the actor maps: labels also create temporary
    // ccMesh/ccPolyline objects and register them as ordinary rendering props.
    // O(N log P): ordered prop membership is reused by capture and frustum
    // traversal; N is DB objects and P is distinct data actors.
    std::vector<ccHObject*> pending{root};
    while (!pending.empty()) {
        auto* object = pending.back();
        pending.pop_back();
        if (object->isKindOf(CV_TYPES::MESH) ||
            object->isKindOf(CV_TYPES::POINT_CLOUD)) {
            const auto viewId = object->getViewId().toStdString();
            if (viewer->contains(viewId) || viewer->isCompositeLeaf(viewId)) {
                if (auto* actor = viewer->actorForRenderingProperties(viewId)) {
                    result.insert(actor);
                }
            }
        }
        for (unsigned i = 0; i < object->getChildrenNumber(); ++i) {
            pending.push_back(object->getChild(i));
        }
    }
    return result;
}

cvSelectionPipeline::cvSelectionPipeline(QObject* parent)
    : QObject(parent),
      m_viewer(nullptr),
      m_renderer(nullptr),
      m_cachingEnabled(false),
      m_cacheHits(0),
      m_cacheMisses(0) {
    // CVLog::PrintVerbose("[cvSelectionPipeline] Created");
}

//-----------------------------------------------------------------------------
cvSelectionPipeline::~cvSelectionPipeline() { clearCache(); }

//-----------------------------------------------------------------------------
void cvSelectionPipeline::setVisualizer(Visualization::VtkVis* viewer) {
    if (m_viewer == viewer) {
        return;
    }

    m_viewer = viewer;
    m_renderer = nullptr;

    if (m_viewer) {
        m_renderer = m_viewer->getCurrentRenderer();
    }

    // Clear cache when visualizer changes
    clearCache();
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkSelection> cvSelectionPipeline::executeRectangleSelection(
        int region[4], SelectionType type) {
    if (!m_viewer || !m_renderer) {
        CVLog::Warning("[cvSelectionPipeline] Invalid viewer or renderer");
        emit errorOccurred("Invalid viewer or renderer");
        return {};
    }

    // Check cache first
    if (m_cachingEnabled) {
        QString cacheKey = generateCacheKey(region, type);
        vtkSmartPointer<vtkSelection> cached = getCachedSelection(cacheKey);
        if (cached) {
            m_cacheHits++;

            // Return a copy
            vtkSmartPointer<vtkSelection> copy =
                    vtkSmartPointer<vtkSelection>::New();
            copy->DeepCopy(cached);
            return copy;
        }
        m_cacheMisses++;
    }

    // Perform hardware selection
    FieldAssociation fieldAssoc = getFieldAssociation(type);
    vtkSmartPointer<vtkSelection> selection =
            performHardwareSelection(region, fieldAssoc);

    if (!selection) {
        CVLog::Warning("[cvSelectionPipeline] Hardware selection failed");
        emit errorOccurred("Hardware selection failed");
        return {};
    }

    // Cache the result
    if (m_cachingEnabled) {
        QString cacheKey = generateCacheKey(region, type);
        cacheSelection(cacheKey, selection);
    }

    emit selectionCompleted(selection);
    return selection;
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkSelection> cvSelectionPipeline::executePolygonSelection(
        vtkIntArray* polygon, SelectionType type) {
    if (!m_viewer || !m_renderer || !polygon) {
        CVLog::Warning(
                "[cvSelectionPipeline] Invalid viewer, renderer, or polygon");
        emit errorOccurred("Invalid parameters");
        return {};
    }

    // The polygon array has 2 components (x, y) per tuple
    // Each tuple represents one vertex, so GetNumberOfTuples() == number of
    // vertices NOTE: Don't divide by 2! The array is structured as 2-component
    // tuples.
    vtkIdType numPoints = polygon->GetNumberOfTuples();
    // Validate polygon
    if (numPoints < 3) {
        CVLog::Warning("[cvSelectionPipeline] Polygon needs at least 3 points");
        emit errorOccurred("Invalid polygon: needs at least 3 points");
        return {};
    }

    // ParaView approach: Use vtkHardwareSelector::GeneratePolygonSelection
    // for pixel-precise polygon selection
    // Reference: vtkPVRenderView::SelectPolygon

    // Step 1: Find bounding box of polygon
    int minX = INT_MAX, minY = INT_MAX;
    int maxX = INT_MIN, maxY = INT_MIN;

    for (vtkIdType i = 0; i < numPoints; ++i) {
        int x = polygon->GetValue(i * 2);
        int y = polygon->GetValue(i * 2 + 1);
        minX = std::min(minX, x);
        minY = std::min(minY, y);
        maxX = std::max(maxX, x);
        maxY = std::max(maxY, y);
    }

    // Validate bounding box
    if (minX >= maxX || minY >= maxY) {
        CVLog::Warning("[cvSelectionPipeline] Invalid polygon bounding box");
        emit errorOccurred("Invalid polygon geometry");
        return {};
    }

    FieldAssociation fieldAssoc = getFieldAssociation(type);
    int bbox[4] = {minX, minY, maxX, maxY};
    if (!normalizeSelectionRegion(bbox, fieldAssoc == FIELD_ASSOCIATION_POINTS,
                                  m_pointPickingRadius, m_renderer)) {
        return vtkSmartPointer<vtkSelection>::New();
    }

    // Step 2: Get render window
    vtkRenderWindow* renderWindow = m_viewer->getRenderWindow();
    if (!renderWindow) {
        CVLog::Warning("[cvSelectionPipeline] Invalid render window");
        emit errorOccurred("Invalid render window");
        return {};
    }

    // Step 3: Create or reuse cvHardwareSelector (ParaView-style)
    if (!m_hardwareSelector) {
        m_hardwareSelector.TakeReference(cvHardwareSelector::New());
        m_hardwareSelector->SetPointPickingRadius(m_pointPickingRadius);
    }

    m_hardwareSelector->SetRenderer(m_renderer);

    // Set field association
    if (fieldAssoc == FIELD_ASSOCIATION_CELLS) {
        m_hardwareSelector->SetFieldAssociation(
                vtkDataObject::FIELD_ASSOCIATION_CELLS);
    } else {
        m_hardwareSelector->SetFieldAssociation(
                vtkDataObject::FIELD_ASSOCIATION_POINTS);
    }

    // Step 4: one capture/query lifecycle shared with the rectangle path.
    // PolygonSelect captures the viewport only when the buffers are stale and
    // then tests pixels against the polygon; the polygon itself is a query, not
    // a reason to re-render the ID buffers.
    m_hardwareSelector->SetSelectableProps(dataSelectionProps(m_viewer));

    std::vector<int> polygonArray(numPoints * 2);
    for (vtkIdType i = 0; i < numPoints * 2; ++i) {
        polygonArray[i] = polygon->GetValue(i);
    }

    vtkSelection* selection = m_hardwareSelector->PolygonSelect(
            polygonArray.data(), static_cast<vtkIdType>(numPoints * 2));

    if (!selection) {
        // GeneratePolygonSelection always returns a selection object, even an
        // empty one; a null result means the ID buffers could not be captured.
        CVLog::Warning(
                "[cvSelectionPipeline] Failed to capture buffers for polygon");
        emit errorOccurred("Buffer capture failed");
        return {};
    }

    // Wrap in smart pointer for automatic cleanup
    vtkSmartPointer<vtkSelection> smartSelection;
    smartSelection.TakeReference(selection);

    // Cache last selection
    m_lastSelection = smartSelection;

    // Count total selected items
    int totalItems = 0;
    for (unsigned int i = 0; i < smartSelection->GetNumberOfNodes(); ++i) {
        vtkSelectionNode* node = smartSelection->GetNode(i);
        if (node && node->GetSelectionList()) {
            totalItems += node->GetSelectionList()->GetNumberOfTuples();
        }
    }

    emit selectionCompleted(smartSelection);
    return smartSelection;
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkIdTypeArray> cvSelectionPipeline::extractSelectionIds(
        vtkSelection* selection, FieldAssociation fieldAssociation) {
    if (!selection) {
        return {};
    }

    unsigned int numNodes = selection->GetNumberOfNodes();
    if (numNodes == 0) {
        return {};
    }

    // ParaView merges IDs from all matching selection nodes via
    // vtkSelection::Union. We collect IDs from all nodes whose field type
    // matches the requested association.
    vtkSmartPointer<vtkIdTypeArray> merged =
            vtkSmartPointer<vtkIdTypeArray>::New();

    const int targetFieldType = fieldAssociation == FIELD_ASSOCIATION_CELLS
                                        ? vtkSelectionNode::CELL
                                        : vtkSelectionNode::POINT;

    for (unsigned int i = 0; i < numNodes; ++i) {
        vtkSelectionNode* node = selection->GetNode(i);
        if (!node) continue;

        int nodeFieldType = node->GetFieldType();
        if (nodeFieldType != targetFieldType &&
            nodeFieldType != vtkSelectionNode::POINT &&
            nodeFieldType != vtkSelectionNode::CELL) {
            nodeFieldType = targetFieldType;
        }
        if (numNodes > 1 && nodeFieldType != targetFieldType) {
            continue;
        }

        vtkIdTypeArray* selectionList =
                vtkIdTypeArray::SafeDownCast(node->GetSelectionList());
        if (!selectionList) continue;

        for (vtkIdType j = 0; j < selectionList->GetNumberOfTuples(); ++j) {
            merged->InsertNextValue(selectionList->GetValue(j));
        }
    }

    if (merged->GetNumberOfTuples() == 0) {
        return {};
    }

    return merged;
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::setEnableCaching(bool enable) {
    if (m_cachingEnabled != enable) {
        m_cachingEnabled = enable;

        if (!enable) {
            clearCache();
        }
    }
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::clearCache() {
    // Smart pointers handle cleanup automatically
    m_selectionCache.clear();

    // CVLog::PrintVerbose("[cvSelectionPipeline] Cache cleared");
}

//-----------------------------------------------------------------------------
int cvSelectionPipeline::getCacheSize() const {
    return m_selectionCache.size();
}

//-----------------------------------------------------------------------------
int cvSelectionPipeline::getCacheHits() const { return m_cacheHits; }

//-----------------------------------------------------------------------------
int cvSelectionPipeline::getCacheMisses() const { return m_cacheMisses; }

//-----------------------------------------------------------------------------
bool cvSelectionPipeline::hasCachedBuffers() const {
    // Check if hardware selector has cached buffers
    // VTK doesn't expose this directly, so we track it ourselves
    return m_inSelectionMode && m_hardwareSelector != nullptr;
}

//-----------------------------------------------------------------------------
bool cvSelectionPipeline::captureBuffersForFastPreSelection() {
    if (!m_viewer || !m_renderer) {
        CVLog::Warning(
                "[cvSelectionPipeline] Cannot capture buffers - no "
                "viewer/renderer");
        return false;
    }

    vtkRenderWindow* renderWindow = m_viewer->getRenderWindow();
    if (!renderWindow) {
        CVLog::Warning(
                "[cvSelectionPipeline] Cannot capture buffers - no render "
                "window");
        return false;
    }

    // Create cvHardwareSelector if needed (ParaView-style)
    if (!m_hardwareSelector) {
        m_hardwareSelector.TakeReference(cvHardwareSelector::New());
        m_hardwareSelector->SetPointPickingRadius(m_pointPickingRadius);
    }

    m_hardwareSelector->SetRenderer(m_renderer);

    // Set area to full viewport
    int* size = m_renderer->GetSize();
    int* origin = m_renderer->GetOrigin();
    m_hardwareSelector->SetArea(origin[0], origin[1], origin[0] + size[0] - 1,
                                origin[1] + size[1] - 1);

    // Capture the buffers
    m_hardwareSelector->SetSelectableProps(dataSelectionProps(m_viewer));
    bool success = m_hardwareSelector->CaptureBuffers();

    if (success) {
        m_inSelectionMode = true;
    } else {
        CVLog::Warning("[cvSelectionPipeline] Failed to capture buffers");
    }

    return success;
}

//-----------------------------------------------------------------------------
cvSelectionPipeline::PixelSelectionInfo
cvSelectionPipeline::getPixelSelectionInfo(int x, int y, bool selectCells) {
    PixelSelectionInfo result;

    // CRITICAL: Check if invalidation is in progress
    // This prevents crashes when mouse events arrive during cache invalidation
    if (m_invalidating) {
        return result;  // Return empty result - safe to skip this hover update
    }

    if (!m_viewer || !m_renderer) {
        CVLog::Warning(
                "[cvSelectionPipeline::getPixelSelectionInfo] Invalid viewer "
                "or renderer");
        return result;
    }

    // PARAVIEW STYLE: Always do fresh hardware selection, NO CACHING
    // Caching causes stale actor problems and incorrect IDs
    // Reference: ParaView never caches for hover/tooltip - always fresh render

    // Do a single-pixel hardware selection
    int region[4] = {x, y, x, y};
    vtkSmartPointer<vtkSelection> selection = performHardwareSelection(
            region,
            selectCells ? FIELD_ASSOCIATION_CELLS : FIELD_ASSOCIATION_POINTS);

    result.selection = convertToCvSelectionData(
            selection,
            selectCells ? FIELD_ASSOCIATION_CELLS : FIELD_ASSOCIATION_POINTS,
            m_viewer);
    if (!result.selection.isEmpty() && result.selection.hasActorInfo()) {
        const auto info = result.selection.actorInfo();
        if (info.polyData && !info.selectedIds.isEmpty()) {
            result.valid = true;
            result.attributeID = info.selectedIds.front();
            result.prop = info.actor;
            result.polyData = info.polyData;
        }
    }

    return result;
}

//-----------------------------------------------------------------------------
vtkIdType cvSelectionPipeline::fastPreSelectAt(int x, int y, bool selectCells) {
    // Use the new comprehensive method and return only the ID for backward
    // compatibility
    PixelSelectionInfo info = getPixelSelectionInfo(x, y, selectCells);
    return info.valid ? info.attributeID : -1;
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::enterSelectionMode() {
    if (m_inSelectionMode) {
        return;
    }

    m_inSelectionMode = true;

    // ParaView-style: When entering selection mode, the render view
    // switches to INTERACTION_MODE_SELECTION which tells it to cache
    // selection render buffers for faster repeated selections.
    // Reference: vtkPVRenderView::SetInteractionMode
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::exitSelectionMode() {
    if (!m_inSelectionMode) {
        return;
    }

    m_inSelectionMode = false;

    // Leaving selection mode releases the viewport-sized pixel buffers but
    // keeps the selector and its prop identities. Released buffers are not
    // reusable, so the next query must capture again.
    if (m_hardwareSelector) {
        m_hardwareSelector->ClearBuffers();
        m_hardwareSelector->Modified();
    }
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::invalidateCachedSelection() {
    // Set invalidating flag to prevent concurrent access
    // This prevents crashes when mouse events arrive during invalidation
    m_invalidating = true;

    // Clear the selection cache
    clearCache();

    // ParaView-style: Reset hardware selector to invalidate cached buffers
    // Reference: vtkPVRenderView::InvalidateCachedSelection() clears internal
    // state Note: vtkSmartPointer uses = nullptr instead of Reset() (unlike
    // std::shared_ptr)
    m_hardwareSelector = nullptr;

    // Clear last selection
    m_lastSelection = nullptr;

    // Clear invalidating flag
    m_invalidating = false;

    // CVLog::PrintVerbose("[cvSelectionPipeline] Invalidated cached
    // selection");
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::setPointPickingRadius(unsigned int radius) {
    m_pointPickingRadius = radius;

    // Update cvHardwareSelector if it exists
    if (m_hardwareSelector) {
        m_hardwareSelector->SetPointPickingRadius(radius);
    }
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkSelection> cvSelectionPipeline::performHardwareSelection(
        int region[4], FieldAssociation fieldAssociation) {
    // Reference: ParaView's vtkPVRenderView::Select() and
    // vtkPVHardwareSelector::Select() This method now uses cvHardwareSelector
    // which is adapted from ParaView's vtkPVHardwareSelector for consistent
    // behavior.

    // CRITICAL: Check if invalidation is in progress
    // This prevents crashes when selection is attempted during cache
    // invalidation
    if (m_invalidating) {
        return {};  // Safe to return - selection will be retried later
    }

    if (!m_viewer || !m_renderer) {
        return {};
    }

    vtkRenderWindow* renderWindow = m_viewer->getRenderWindow();
    if (!renderWindow) {
        CVLog::Warning("[cvSelectionPipeline] Invalid render window");
        return {};
    }

    // IMPORTANT: region coordinates come from VTK's interactor events
    // (GetEventPosition), which already use VTK coordinate system:
    // origin at bottom-left, Y increases upward.
    // NO coordinate conversion needed here!

    int vtk_region[4] = {region[0], region[1], region[2], region[3]};
    if (!normalizeSelectionRegion(vtk_region,
                                  fieldAssociation == FIELD_ASSOCIATION_POINTS,
                                  m_pointPickingRadius, m_renderer)) {
        return vtkSmartPointer<vtkSelection>::New();
    }

    // ParaView-style: Disable buffer swapping during selection to avoid
    // clobbering the user's view (BUG #16042 in ParaView)
    // Reference: vtkPVRenderView::PrepareSelect() lines 966-967
    int previousSwapBuffers = renderWindow->GetSwapBuffers();
    renderWindow->SwapBuffersOff();

    // Create or reuse cvHardwareSelector (ParaView-style)
    // Reference: vtkPVRenderView uses vtkPVHardwareSelector
    if (!m_hardwareSelector) {
        m_hardwareSelector.TakeReference(cvHardwareSelector::New());
        m_hardwareSelector->SetPointPickingRadius(m_pointPickingRadius);
    }

    // Configure selector
    m_hardwareSelector->SetRenderer(m_renderer);
    m_hardwareSelector->SetSelectableProps(dataSelectionProps(m_viewer));

    // Set field association
    if (fieldAssociation == FIELD_ASSOCIATION_CELLS) {
        m_hardwareSelector->SetFieldAssociation(
                vtkDataObject::FIELD_ASSOCIATION_CELLS);
    } else {
        m_hardwareSelector->SetFieldAssociation(
                vtkDataObject::FIELD_ASSOCIATION_POINTS);
    }

    // Perform selection using cvHardwareSelector::Select()
    // This method handles:
    // - Buffer caching (NeedToRenderForSelection check)
    // - Point picking radius (automatic radius search if no direct hit)
    // ParaView-style: First try exact selection, only use radius if nothing
    // found Reference: vtkPVHardwareSelector::Select() lines 105-131
    vtkSmartPointer<vtkSelection> selection;
    selection.TakeReference(m_hardwareSelector->Select(vtk_region));

    // ParaView-style: Restore swap buffers setting
    renderWindow->SetSwapBuffers(previousSwapBuffers);

    if (!selection) {
        return {};
    }

    // Cache last selection for getPolyData() operations
    m_lastSelection = selection;

    return selection;
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkSelection> cvSelectionPipeline::getCachedSelection(
        const QString& key) {
    auto it = m_selectionCache.find(key);
    if (it != m_selectionCache.end()) {
        return it.value();
    }
    return {};
}

//-----------------------------------------------------------------------------
void cvSelectionPipeline::cacheSelection(const QString& key,
                                         vtkSelection* selection) {
    if (!selection) {
        return;
    }

    // Check cache size limit
    if (m_selectionCache.size() >= MAX_CACHE_SIZE) {
        // Remove oldest entry (first in hash)
        // Smart pointer handles cleanup automatically
        auto it = m_selectionCache.begin();
        m_selectionCache.erase(it);
    }

    // Store a copy (use smart pointer from the start)
    vtkSmartPointer<vtkSelection> copy = vtkSmartPointer<vtkSelection>::New();
    copy->DeepCopy(selection);
    m_selectionCache.insert(key, copy);
}

//-----------------------------------------------------------------------------
QString cvSelectionPipeline::generateCacheKey(int region[4],
                                              SelectionType type) const {
    // Generate a unique key based on selection parameters
    return QString("%1_%2_%3_%4_%5")
            .arg(region[0])
            .arg(region[1])
            .arg(region[2])
            .arg(region[3])
            .arg(type);
}

//-----------------------------------------------------------------------------
cvSelectionPipeline::FieldAssociation cvSelectionPipeline::getFieldAssociation(
        SelectionType type) const {
    switch (type) {
        case SURFACE_CELLS:
        case FRUSTUM_CELLS:
        case POLYGON_CELLS:
            return FIELD_ASSOCIATION_CELLS;

        case SURFACE_POINTS:
        case FRUSTUM_POINTS:
        case POLYGON_POINTS:
            return FIELD_ASSOCIATION_POINTS;

        default:
            return FIELD_ASSOCIATION_CELLS;
    }
}

//-----------------------------------------------------------------------------
// ParaView-style selection data extraction
//-----------------------------------------------------------------------------

QMap<vtkProp*, vtkDataSet*> cvSelectionPipeline::extractDataFromSelection(
        vtkSelection* selection) {
    QMap<vtkProp*, vtkDataSet*> result;

    if (!selection) {
        CVLog::Warning(
                "[cvSelectionPipeline::extractDataFromSelection] selection is "
                "nullptr");
        return result;
    }

    for (unsigned int i = 0; i < selection->GetNumberOfNodes(); ++i) {
        vtkSelectionNode* node = selection->GetNode(i);
        if (!node) continue;

        // Get the prop (actor) from selection node properties
        vtkInformation* properties = node->GetProperties();
        if (!properties || !properties->Has(vtkSelectionNode::PROP())) {
            continue;
        }

        vtkProp* prop = vtkProp::SafeDownCast(
                properties->Get(vtkSelectionNode::PROP()));
        if (!prop) continue;

        // Get data from actor's mapper
        vtkActor* actor = vtkActor::SafeDownCast(prop);
        if (actor) {
            vtkMapper* mapper = actor->GetMapper();
            if (mapper) {
                vtkDataSet* data = mapper->GetInput();
                if (data) {
                    result[prop] = data;
                }
            }
        } else {
            CVLog::Warning(
                    QString("[cvSelectionPipeline] prop is not vtkActor: %1")
                            .arg(prop ? prop->GetClassName() : "null"));
        }
    }

    return result;
}

//-----------------------------------------------------------------------------
vtkDataSet* cvSelectionPipeline::getPrimaryDataFromSelection(
        vtkSelection* selection) {
    QMap<vtkProp*, vtkDataSet*> dataMap = extractDataFromSelection(selection);

    if (dataMap.isEmpty()) {
        return nullptr;
    }

    // Return the data with most elements (points + cells)
    vtkDataSet* primaryData = nullptr;
    vtkIdType maxCount = 0;

    for (auto it = dataMap.begin(); it != dataMap.end(); ++it) {
        vtkDataSet* data = it.value();
        vtkIdType count = data->GetNumberOfPoints() + data->GetNumberOfCells();
        if (count > maxCount) {
            maxCount = count;
            primaryData = data;
        }
    }

    return primaryData;
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::convertToCvSelectionData(
        vtkSelection* selection,
        FieldAssociation fieldAssociation,
        Visualization::VtkVis* viewer) {
    if (!selection) {
        CVLog::Warning(
                "[cvSelectionPipeline::convertToCvSelectionData] selection is "
                "nullptr");
        return cvSelectionData();
    }

    // Extract IDs
    // NODE-BASED conversion (ParaView semantics): the hardware selector
    // emits ONE NODE PER HIT PROP — and for a composite group actor, ONE
    // NODE PER HIT BLOCK, each carrying COMPOSITE_INDEX and CELL/POINT ids
    // that are LOCAL TO THAT BLOCK. The previous implementation merged all
    // nodes' ids and attached them to the group actor's whole multiblock, so
    // block-local ids were applied against the flat multiblock space — the
    // highlighted/selected cells landed on unrelated geometry (reported:
    // "cells rect/polygon selection highlights cells far from the framed
    // region, while points selection is correct" — points on a dedicated
    // actor never hit the multi-block path).
    const bool wantCells = fieldAssociation == FIELD_ASSOCIATION_CELLS;
    const int targetFieldType =
            wantCells ? vtkSelectionNode::CELL : vtkSelectionNode::POINT;

    cvSelectionData result;
    bool primarySet = false;

    for (unsigned int i = 0; i < selection->GetNumberOfNodes(); ++i) {
        vtkSelectionNode* node = selection->GetNode(i);
        if (!node) continue;

        vtkInformation* properties = node->GetProperties();
        vtkProp* prop = properties && properties->Has(vtkSelectionNode::PROP())
                                ? vtkProp::SafeDownCast(properties->Get(
                                          vtkSelectionNode::PROP()))
                                : nullptr;
        vtkActor* actor = vtkActor::SafeDownCast(prop);
        if (!actor) continue;

        vtkIdTypeArray* nodeIds =
                vtkIdTypeArray::SafeDownCast(node->GetSelectionList());
        if (!nodeIds || nodeIds->GetNumberOfTuples() == 0) continue;

        const int nodeFieldType = node->GetFieldType();
        if (nodeFieldType != targetFieldType ||
            node->GetContentType() != vtkSelectionNode::INDICES)
            continue;

        // Resolve the polydata the node's ids refer to.
        vtkPolyData* polyData = nullptr;
        // COMPOSITE_INDEX: for composite-mapper selections the node's ids are
        // LOCAL to that block.
        vtkIdType compositeIndex = -1;
        if (properties &&
            properties->Has(vtkSelectionNode::COMPOSITE_INDEX())) {
            compositeIndex =
                    properties->Get(vtkSelectionNode::COMPOSITE_INDEX());
            auto* mb = vtkMultiBlockDataSet::SafeDownCast(
                    actor->GetMapper()
                            ? actor->GetMapper()->GetInputDataObject(0, 0)
                            : nullptr);
            if (mb && compositeIndex >= 1 &&
                compositeIndex <= mb->GetNumberOfBlocks()) {
                polyData = vtkPolyData::SafeDownCast(
                        mb->GetBlock(compositeIndex - 1));
            }
        }
        // 3) Fallback: the actor's own input (dedicated actors).
        if (!polyData && actor->GetMapper()) {
            polyData =
                    vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
        }
        if (!polyData) continue;

        // Keep source and display IDs in the same record; IDs have no
        // meaning without their source/block and field association.
        vtkNew<vtkIdTypeArray> localIds;
        const vtkIdType limit = wantCells ? polyData->GetNumberOfCells()
                                          : polyData->GetNumberOfPoints();
        for (vtkIdType j = 0; j < nodeIds->GetNumberOfTuples(); ++j) {
            const auto id = nodeIds->GetValue(j);
            if (id >= 0 && id < limit) localIds->InsertNextValue(id);
        }
        if (localIds->GetNumberOfTuples() == 0) continue;
        auto sourceIds = remapToSourceIds(localIds, polyData, wantCells);
        cvActorSelectionInfo info;
        info.actor = actor;
        info.polyData = polyData;
        if (compositeIndex >= 1) {
            info.blockIndex = static_cast<unsigned int>(compositeIndex - 1);
        }
        if (viewer) {
            info.sourceId = QString::fromStdString(
                    viewer->selectionSourceId(actor, info.blockIndex));
            if (info.sourceId.isEmpty()) continue;
        }
        QSet<qint64> uniqueSourceIds;
        for (vtkIdType j = 0; j < localIds->GetNumberOfTuples(); ++j) {
            const qint64 sourceId = sourceIds->GetValue(j);
            if (sourceId < 0) continue;
            info.selectedIds.append(localIds->GetValue(j));
            if (!uniqueSourceIds.contains(sourceId)) {
                uniqueSourceIds.insert(sourceId);
                info.sourceIds.append(sourceId);
            }
        }
        if (info.sourceIds.isEmpty()) continue;

        if (!primarySet) {
            // Primary IDs address the source object, not the displayed mesh.
            result = cvSelectionData(info.sourceIds,
                                     wantCells ? cvSelectionData::CELLS
                                               : cvSelectionData::POINTS);
            primarySet = true;
        }
        result.addActorInfo(info);
    }

    return result;
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::resolveSelectionForActor(
        const cvSelectionData& selection,
        const QString& sourceId,
        vtkActor* actor,
        vtkPolyData* polyData,
        unsigned int blockIndex) {
    if (!actor || !polyData || !actor->GetVisibility() || !actor->GetPickable())
        return {};
    const bool cells = selection.fieldAssociation() == cvSelectionData::CELLS;
    const auto limit = cells ? polyData->GetNumberOfCells()
                             : polyData->GetNumberOfPoints();
    cvSelectionData result;
    for (const auto& source : selection.actorInfos()) {
        const bool qualified = !source.sourceId.isEmpty();
        if (qualified ? source.sourceId != sourceId
                      : (source.actor != actor || source.polyData != polyData ||
                         source.blockIndex != blockIndex))
            continue;
        cvActorSelectionInfo info = source;
        info.actor = actor;
        info.polyData = polyData;
        info.blockIndex = blockIndex;
        if (source.actor != actor || source.polyData != polyData ||
            source.blockIndex != blockIndex || source.selectedIds.isEmpty()) {
            info.selectedIds.clear();
            QSet<qint64> wanted;
            for (auto id : source.sourceIds) wanted.insert(id);
            auto* originals = cells ? polyData->GetCellData()->GetArray(
                                              "vtkOriginalCellIds")
                                    : polyData->GetPointData()->GetArray(
                                              "vtkOriginalPointIds");
            // O(N + S): one scan retains ALL display vertices for a source
            // vertex split by normals/UVs, instead of a first-match inverse.
            for (vtkIdType local = 0; local < limit; ++local) {
                if (originals && local >= originals->GetNumberOfTuples())
                    continue;
                const qint64 id =
                        originals ? static_cast<qint64>(
                                            originals->GetComponent(local, 0))
                                  : static_cast<qint64>(local);
                if (wanted.contains(id)) info.selectedIds.append(local);
            }
        }
        // A complement needs a seed that resolved into THIS representation.
        // When the condition carries IDs but none of them map here (geometry
        // rebuilt without vtkOriginalPointIds, IDs from another domain), the
        // seed is lost: inverting it would silently select the whole domain.
        // An empty condition is different -- it legitimately inverts to U.
        const bool lostSeed =
                !source.sourceIds.isEmpty() && info.selectedIds.isEmpty();
        if (selection.insideOut() && !lostSeed) {
            // InsideOut: the effective set is U\\S, U being this producer's
            // whole display domain. Materialise it through the single invert
            // owner so every consumer sees the same complement.
            const cvSelectionData base(info.selectedIds,
                                       selection.fieldAssociation());
            const auto complement = cvSelectionFilter::invert(polyData, base);
            info.selectedIds = complement.ids();
            auto sourceIds =
                    remapToSourceIds(complement.vtkArray(), polyData, cells);
            info.sourceIds.clear();
            QSet<qint64> unique;
            for (vtkIdType j = 0;
                 sourceIds && j < sourceIds->GetNumberOfTuples(); ++j) {
                const qint64 id = sourceIds->GetValue(j);
                if (id < 0 || unique.contains(id)) continue;
                unique.insert(id);
                info.sourceIds.append(id);
            }
        }
        if (info.selectedIds.isEmpty()) continue;
        if (result.isEmpty())
            result = cvSelectionData(info.sourceIds,
                                     selection.fieldAssociation());
        result.addActorInfo(info);
    }
    return result;
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::resolveSelectionForView(
        const cvSelectionData& selection, Visualization::VtkVis* viewer) {
    if (!viewer || !viewer->getCurrentRenderer()) return {};
    cvSelectionData result;
    QSet<QString> expandedDomains;
    for (const auto& source : selection.actorInfos()) {
        vtkActor* actor = source.actor;
        vtkPolyData* polyData = source.polyData;
        unsigned int blockIndex = source.blockIndex;
        if (!source.sourceId.isEmpty()) {
            if (!viewer->selectionRepresentation(source.sourceId.toStdString(),
                                                 actor, polyData, blockIndex))
                continue;
        } else if (!actor ||
                   !viewer->getCurrentRenderer()->HasViewProp(actor)) {
            // Legacy actor-local selections cannot cross render windows.
            continue;
        }
        // InsideOut complements inside the producer's whole domain, so blocks
        // the condition never hit still contribute their full contents.
        std::vector<Visualization::VtkVis::SelectionDomainBlock> domain;
        if (selection.insideOut() && !source.sourceId.isEmpty()) {
            domain = viewer->selectionDomain(source.sourceId.toStdString());
            // One producer domain is expanded once, however many of its
            // blocks the condition hit.
            const QString key =
                    domain.empty()
                            ? source.sourceId
                            : QString::fromStdString(domain.front().sourceId);
            if (expandedDomains.contains(key)) continue;
            expandedDomains.insert(key);
        }
        if (domain.empty())
            domain.push_back({source.sourceId.toStdString(), actor, polyData,
                              blockIndex});

        for (const auto& block : domain) {
            cvActorSelectionInfo probe = source;
            probe.actor = block.actor;
            probe.polyData = block.polyData;
            probe.blockIndex = block.blockIndex;
            probe.sourceId = QString::fromStdString(block.sourceId);
            if (probe.actor != source.actor ||
                probe.polyData != source.polyData ||
                probe.blockIndex != source.blockIndex)
                probe.selectedIds.clear();

            QVector<qint64> blockIds;
            if (selection.insideOut() && !source.sourceId.isEmpty()) {
                // Only the condition belonging to this block seeds its
                // complement; sibling blocks keep their own ID domain.
                for (const auto& other : selection.actorInfos()) {
                    if (other.sourceId != probe.sourceId) continue;
                    blockIds += other.sourceIds.isEmpty() ? selection.ids()
                                                          : other.sourceIds;
                }
            } else {
                blockIds = source.sourceIds.isEmpty() ? selection.ids()
                                                      : source.sourceIds;
            }
            probe.sourceIds = blockIds;

            cvSelectionData single(blockIds, selection.fieldAssociation());
            single.setInsideOut(selection.insideOut());
            single.addActorInfo(probe);
            const auto resolved = resolveSelectionForActor(
                    single, probe.sourceId, probe.actor, probe.polyData,
                    probe.blockIndex);
            for (const auto& info : resolved.actorInfos()) {
                if (result.isEmpty())
                    result = cvSelectionData(info.sourceIds,
                                             selection.fieldAssociation());
                result.addActorInfo(info);
            }
        }
    }
    return result;
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkIdTypeArray> cvSelectionPipeline::remapToSourceIds(
        vtkIdTypeArray* vtkIds, vtkPolyData* polyData, bool isCells) {
    if (!vtkIds || !polyData) {
        return vtkIds;
    }

    const char* arrayName =
            isCells ? "vtkOriginalCellIds" : "vtkOriginalPointIds";
    vtkIdTypeArray* origIds = nullptr;
    if (isCells) {
        origIds = vtkIdTypeArray::SafeDownCast(
                polyData->GetCellData()->GetArray(arrayName));
    } else {
        origIds = vtkIdTypeArray::SafeDownCast(
                polyData->GetPointData()->GetArray(arrayName));
    }
    if (!origIds) {
        return vtkIds;
    }

    vtkSmartPointer<vtkIdTypeArray> remapped =
            vtkSmartPointer<vtkIdTypeArray>::New();
    remapped->SetNumberOfTuples(vtkIds->GetNumberOfTuples());
    for (vtkIdType i = 0; i < vtkIds->GetNumberOfTuples(); ++i) {
        vtkIdType id = vtkIds->GetValue(i);
        if (id >= 0 && id < origIds->GetNumberOfTuples()) {
            remapped->SetValue(i, origIds->GetValue(id));
        } else {
            remapped->SetValue(i, id);
        }
    }
    return remapped;
}

//-----------------------------------------------------------------------------
// Frustum-based through-selection (ParaView-style)
// Reference: ParaView's vtkSMRenderViewProxy::SelectFrustumInternal()
//-----------------------------------------------------------------------------

cvSelectionData cvSelectionPipeline::performFrustumSelection(
        const int region[4], FieldAssociation fieldAssoc) {
    if (!m_viewer || !m_renderer) {
        CVLog::Warning(
                "[cvSelectionPipeline::performFrustumSelection] "
                "Invalid viewer or renderer");
        return cvSelectionData();
    }

    int x0 = std::min(region[0], region[2]);
    int y0 = std::min(region[1], region[3]);
    int x1 = std::max(region[0], region[2]);
    int y1 = std::max(region[1], region[3]);

    if (x0 == x1) {
        x1 = x0 + 1;
    }
    if (y0 == y1) {
        y1 = y0 + 1;
    }

    // Convert screen rectangle to 8 world-space frustum corners
    // (4 near-plane corners at z=0, 4 far-plane corners at z=1)
    double frustum[32];
    int idx = 0;
    int corners[4][2] = {{x0, y0}, {x0, y1}, {x1, y0}, {x1, y1}};
    for (auto& corner : corners) {
        for (int z = 0; z <= 1; ++z) {
            m_renderer->SetDisplayPoint(corner[0], corner[1], z);
            m_renderer->DisplayToWorld();
            double* wp = m_renderer->GetWorldPoint();
            if (wp[3] != 0.0) {
                frustum[idx * 4 + 0] = wp[0] / wp[3];
                frustum[idx * 4 + 1] = wp[1] / wp[3];
                frustum[idx * 4 + 2] = wp[2] / wp[3];
            } else {
                frustum[idx * 4 + 0] = wp[0];
                frustum[idx * 4 + 1] = wp[1];
                frustum[idx * 4 + 2] = wp[2];
            }
            frustum[idx * 4 + 3] = 1.0;
            ++idx;
        }
    }

    auto extractor = vtkSmartPointer<vtkExtractSelectedFrustum>::New();
    extractor->CreateFrustum(frustum);

    vtkNew<vtkSelection> selection;
    auto selectBlock = [&](vtkActor* actor, vtkPolyData* poly,
                           int compositeIndex) {
        if (!poly) return;
        vtkSmartPointer<vtkPolyData> worldPoly = poly;
        if (!actor->GetIsIdentity()) {
            vtkNew<vtkTransform> transform;
            transform->SetMatrix(actor->GetMatrix());
            vtkNew<vtkTransformPolyDataFilter> toWorld;
            toWorld->SetTransform(transform);
            toWorld->SetInputData(poly);
            toWorld->Update();
            worldPoly = toWorld->GetOutput();
        }
        auto* ds = worldPoly.GetPointer();
        double bounds[6];
        ds->GetBounds(bounds);
        if (!extractor->OverallBoundsTest(bounds)) return;

        // Use the existing frustum extractor's actual cell intersection,
        // not AABB-corner inclusion (which misses a triangle's top vertex
        // and cells crossed by a narrow selection region).
        const bool cells = fieldAssoc == FIELD_ASSOCIATION_CELLS;
        extractor->SetInputData(ds);
        extractor->SetFieldType(cells ? vtkSelectionNode::CELL
                                      : vtkSelectionNode::POINT);
        extractor->PreserveTopologyOn();
        extractor->Update();
        auto* extracted =
                vtkDataSet::SafeDownCast(extractor->GetOutputDataObject(0));
        if (!extracted) return;
        auto* inside =
                cells ? extracted->GetCellData()->GetArray("vtkInsidedness")
                      : extracted->GetPointData()->GetArray("vtkInsidedness");
        if (!inside) return;
        vtkNew<vtkIdTypeArray> ids;
        for (vtkIdType i = 0; i < inside->GetNumberOfTuples(); ++i) {
            if (inside->GetComponent(i, 0) > 0) ids->InsertNextValue(i);
        }

        if (ids->GetNumberOfTuples() == 0) return;
        vtkNew<vtkSelectionNode> node;
        node->SetContentType(vtkSelectionNode::INDICES);
        node->SetFieldType(fieldAssoc == FIELD_ASSOCIATION_CELLS
                                   ? vtkSelectionNode::CELL
                                   : vtkSelectionNode::POINT);
        node->SetSelectionList(ids);
        node->GetProperties()->Set(vtkSelectionNode::PROP(), actor);
        if (compositeIndex >= 1) {
            node->GetProperties()->Set(vtkSelectionNode::COMPOSITE_INDEX(),
                                       compositeIndex);
        }
        selection->AddNode(node);
    };

    const auto selectableProps = dataSelectionProps(m_viewer);
    auto props = m_renderer->GetViewProps();
    props->InitTraversal();
    while (auto* prop = props->GetNextProp()) {
        auto* actor = vtkActor::SafeDownCast(prop);
        if (!actor || !selectableProps.count(actor) || !actor->GetPickable() ||
            !actor->GetVisibility() || !actor->GetMapper())
            continue;
        // The typed GetInput() rejects composites on both mapper generations.
        auto* input = actor->GetMapper()->GetInputDataObject(0, 0);
        if (auto* blocks = vtkMultiBlockDataSet::SafeDownCast(input)) {
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 5, 0)
            auto* mapper = vtkCompositePolyDataMapper::SafeDownCast(
                    actor->GetMapper());
#else
            auto* mapper = vtkCompositePolyDataMapper2::SafeDownCast(
                    actor->GetMapper());
#endif
            auto* attributes =
                    mapper ? mapper->GetCompositeDataDisplayAttributes()
                           : nullptr;
            for (unsigned int b = 0; b < blocks->GetNumberOfBlocks(); ++b) {
                auto* block = blocks->GetBlock(b);
                if (attributes && ((attributes->HasBlockVisibility(block) &&
                                    !attributes->GetBlockVisibility(block)) ||
                                   (attributes->HasBlockPickability(block) &&
                                    !attributes->GetBlockPickability(block))))
                    continue;
                selectBlock(actor, vtkPolyData::SafeDownCast(block),
                            static_cast<int>(b + 1));
            }
        } else {
            selectBlock(actor, vtkPolyData::SafeDownCast(input), -1);
        }
    }
    // Surface and through selections must share the same local/source ID
    // conversion; duplicating it here previously lost remapping and block IDs.
    return convertToCvSelectionData(selection, fieldAssoc, m_viewer);
}

//-----------------------------------------------------------------------------
// Helper method to reduce code duplication
//-----------------------------------------------------------------------------

cvSelectionData cvSelectionPipeline::convertSelectionToData(
        vtkSelection* vtkSel,
        FieldAssociation fieldAssoc,
        const QString& errorContext) {
    if (!vtkSel) {
        CVLog::Warning(
                QString("[cvSelectionPipeline] %1 failed").arg(errorContext));
        return cvSelectionData();
    }

    // Use convertToCvSelectionData to properly extract actor info
    // This ensures source object lookup will work for direct extraction
    // Note: convertToCvSelectionData expects
    // cvSelectionPipeline::FieldAssociation
    return convertToCvSelectionData(vtkSel, fieldAssoc, m_viewer);
}

//-----------------------------------------------------------------------------
// High-level selection API (ParaView-style)
//-----------------------------------------------------------------------------

cvSelectionData cvSelectionPipeline::selectCellsOnSurface(const int region[4]) {
    vtkSmartPointer<vtkSelection> vtkSel =
            executeRectangleSelection(const_cast<int*>(region), SURFACE_CELLS);

    cvSelectionData result = convertSelectionToData(
            vtkSel, FIELD_ASSOCIATION_CELLS, "selectCellsOnSurface");
    return result;
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectPointsOnSurface(
        const int region[4]) {
    vtkSmartPointer<vtkSelection> vtkSel =
            executeRectangleSelection(const_cast<int*>(region), SURFACE_POINTS);

    cvSelectionData result = convertSelectionToData(
            vtkSel, FIELD_ASSOCIATION_POINTS, "selectPointsOnSurface");
    return result;
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectCellsInFrustum(const int region[4]) {
    return performFrustumSelection(region, FIELD_ASSOCIATION_CELLS);
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectPointsInFrustum(
        const int region[4]) {
    return performFrustumSelection(region, FIELD_ASSOCIATION_POINTS);
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectBlocksOnSurface(
        const int region[4]) {
    cvSelectionData cellSel = selectCellsOnSurface(region);
    return expandToBlockSelection(cellSel);
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectBlocksInFrustum(
        const int region[4]) {
    cvSelectionData cellSel = selectCellsInFrustum(region);
    return expandToBlockSelection(cellSel);
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::expandToBlockSelection(
        const cvSelectionData& partialSelection) {
    if (partialSelection.isEmpty() || !partialSelection.hasActorInfo()) {
        return partialSelection;
    }

    // Block selection: select ALL cells of the primary actor
    // (the actor that was partially selected). This matches ParaView's
    // behavior where block selection selects entire blocks/actors.
    vtkActor* primaryActor = partialSelection.primaryActor();
    if (!primaryActor || !primaryActor->GetMapper()) {
        return partialSelection;
    }

    auto* ds = vtkDataSet::SafeDownCast(primaryActor->GetMapper()->GetInput());
    if (!ds) return partialSelection;

    vtkIdType numCells = ds->GetNumberOfCells();
    QVector<qint64> allCellIds;
    allCellIds.reserve(numCells);
    for (vtkIdType i = 0; i < numCells; ++i) {
        allCellIds.append(static_cast<qint64>(i));
    }

    vtkPolyData* polyData = vtkPolyData::SafeDownCast(ds);
    cvSelectionData result(allCellIds, cvSelectionData::CELLS);
    result.setActorInfo(primaryActor, polyData);

    for (const auto& info : partialSelection.actorInfos()) {
        if (info.actor != primaryActor) {
            result.addActorInfo(info);
        }
    }

    return result;
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectCellsInPolygon(
        vtkIntArray* polygon) {
    if (!polygon) {
        CVLog::Warning("[cvSelectionPipeline] Invalid polygon");
        return cvSelectionData();
    }

    vtkSmartPointer<vtkSelection> vtkSel =
            executePolygonSelection(polygon, POLYGON_CELLS);

    return convertSelectionToData(vtkSel, FIELD_ASSOCIATION_CELLS,
                                  "selectCellsInPolygon");
}

//-----------------------------------------------------------------------------
cvSelectionData cvSelectionPipeline::selectPointsInPolygon(
        vtkIntArray* polygon) {
    if (!polygon) {
        CVLog::Warning("[cvSelectionPipeline] Invalid polygon");
        return cvSelectionData();
    }

    vtkSmartPointer<vtkSelection> vtkSel =
            executePolygonSelection(polygon, POLYGON_POINTS);

    return convertSelectionToData(vtkSel, FIELD_ASSOCIATION_POINTS,
                                  "selectPointsInPolygon");
}

//-----------------------------------------------------------------------------
// Selection combination (ParaView-style)
//-----------------------------------------------------------------------------

cvSelectionData cvSelectionPipeline::combineSelections(
        const cvSelectionData& left,
        const cvSelectionData& right,
        CombineOperation operation,
        Visualization::VtkVis* viewer) {
    // An InsideOut operand contributes its effective complement to the algebra,
    // never its base IDs. Materialising here keeps every combination path on
    // the same effective set the highlight, spreadsheet and statistics show. A
    // plain operand is only shared, never deep-copied: the algebra below reads
    // IDs.
    const cvSelectionData sel1 = viewer && left.insideOut()
                                         ? resolveSelectionForView(left, viewer)
                                         : left.sharedCopy();
    const cvSelectionData sel2 =
            viewer && right.insideOut() ? resolveSelectionForView(right, viewer)
                                        : right.sharedCopy();
    if (operation == OPERATION_DEFAULT) return sel2;
    if (sel2.isEmpty()) return sel1;
    if (sel1.isEmpty()) {
        return operation == OPERATION_SUBTRACTION ? cvSelectionData() : sel2;
    }
    if (sel1.fieldAssociation() != sel2.fieldAssociation()) return sel2;

    auto combineIds = [operation](const QVector<qint64>& first,
                                  const QVector<qint64>& second) {
        QSet<qint64> a, b;
        for (auto id : first) a.insert(id);
        for (auto id : second) b.insert(id);
        if (operation == OPERATION_ADDITION)
            a += b;
        else if (operation == OPERATION_SUBTRACTION)
            a -= b;
        else
            a = (a - b) + (b - a);
        auto values = a.values().toVector();
        std::sort(values.begin(), values.end());
        return values;
    };
    if (!sel1.hasActorInfo() && !sel2.hasActorInfo()) {
        return cvSelectionData(combineIds(sel1.ids(), sel2.ids()),
                               sel1.fieldAssociation());
    }
    // Source identity is global; actor/polydata/block are a view-local
    // fallback only for old callers that did not provide a source identity.
    auto records = sel1.actorInfos();
    for (int i = 0; i < records.size(); ++i) {
        if (records[i].sourceIds.isEmpty())
            records[i].sourceIds = i == 0 ? sel1.ids() : records[i].selectedIds;
    }
    for (auto incoming : sel2.actorInfos()) {
        if (incoming.sourceIds.isEmpty()) incoming.sourceIds = sel2.ids();
        auto match = std::find_if(
                records.begin(), records.end(),
                [&](const cvActorSelectionInfo& old) {
                    if (!old.sourceId.isEmpty() || !incoming.sourceId.isEmpty())
                        return !old.sourceId.isEmpty() &&
                               old.sourceId == incoming.sourceId;
                    return old.actor == incoming.actor &&
                           old.polyData == incoming.polyData &&
                           old.blockIndex == incoming.blockIndex;
                });
        if (match == records.end()) {
            if (operation != OPERATION_SUBTRACTION) records.append(incoming);
            continue;
        }
        match->sourceIds = combineIds(match->sourceIds, incoming.sourceIds);
        if (match->actor == incoming.actor &&
            match->polyData == incoming.polyData &&
            match->blockIndex == incoming.blockIndex) {
            match->selectedIds =
                    combineIds(match->selectedIds, incoming.selectedIds);
        } else {
            // The same source may have different filtered/split geometry in
            // another view. Resolve the merged source IDs afresh in each view.
            match->actor = nullptr;
            match->polyData = nullptr;
            match->selectedIds.clear();
        }
    }
    cvSelectionData result;
    for (const auto& info : records) {
        if (info.sourceIds.isEmpty()) continue;
        if (result.isEmpty())
            result = cvSelectionData(info.sourceIds, sel1.fieldAssociation());
        result.addActorInfo(info);
    }
    return result;
}

//-----------------------------------------------------------------------------
bool cvSelectionPipeline::pointInPolygon(const int point[2],
                                         vtkIntArray* polygon,
                                         vtkIdType numPoints) {
    // Ray casting algorithm for point-in-polygon test
    // Reference: ParaView's vtkHardwareSelector::Internals::PixelInsidePolygon
    // http://en.wikipedia.org/wiki/Point_in_polygon

    float px = static_cast<float>(point[0]);
    float py = static_cast<float>(point[1]);
    bool inside = false;

    vtkIdType count = numPoints * 2;  // Total values (x,y pairs)

    for (vtkIdType i = 0; i < count; i += 2) {
        float p1X = static_cast<float>(polygon->GetValue(i));
        float p1Y = static_cast<float>(polygon->GetValue(i + 1));
        float p2X = static_cast<float>(polygon->GetValue((i + 2) % count));
        float p2Y = static_cast<float>(polygon->GetValue((i + 3) % count));

        // Check if ray from point crosses edge (p1X,p1Y)-(p2X,p2Y)
        if (py > std::min(p1Y, p2Y) && py <= std::max(p1Y, p2Y) && p1Y != p2Y) {
            if (px <= std::max(p1X, p2X)) {
                float xintersection =
                        (py - p1Y) * (p2X - p1X) / (p2Y - p1Y) + p1X;
                if (p1X == p2X || px <= xintersection) {
                    // Each time intersect, toggle inside
                    inside = !inside;
                }
            }
        }
    }

    return inside;
}

//-----------------------------------------------------------------------------
vtkSmartPointer<vtkSelection> cvSelectionPipeline::refinePolygonSelection(
        vtkSelection* selection, vtkIntArray* polygon, vtkIdType numPoints) {
    // ParaView-aligned: Refine selection by testing each point against polygon
    // This is a fallback for when vtkHardwareSelector::GeneratePolygonSelection
    // is not available or when additional filtering is needed

    if (!selection || !polygon || numPoints < 3) {
        CVLog::Warning(
                "[cvSelectionPipeline::refinePolygonSelection] Invalid "
                "parameters");
        return {};
    }

    vtkSmartPointer<vtkSelection> refinedSelection =
            vtkSmartPointer<vtkSelection>::New();

    for (unsigned int nodeIdx = 0; nodeIdx < selection->GetNumberOfNodes();
         ++nodeIdx) {
        vtkSelectionNode* node = selection->GetNode(nodeIdx);
        if (!node) continue;

        vtkIdTypeArray* selectionList =
                vtkIdTypeArray::SafeDownCast(node->GetSelectionList());
        if (!selectionList) continue;

        // Get the prop (actor) from selection node for coordinate conversion
        vtkInformation* properties = node->GetProperties();
        if (!properties || !properties->Has(vtkSelectionNode::PROP())) {
            // No prop info, copy the node as-is
            vtkSmartPointer<vtkSelectionNode> newNode =
                    vtkSmartPointer<vtkSelectionNode>::New();
            newNode->DeepCopy(node);
            refinedSelection->AddNode(newNode);
            continue;
        }

        vtkProp* prop = vtkProp::SafeDownCast(
                properties->Get(vtkSelectionNode::PROP()));
        vtkActor* actor = vtkActor::SafeDownCast(prop);

        if (!actor) {
            // Not an actor, copy the node as-is
            vtkSmartPointer<vtkSelectionNode> newNode =
                    vtkSmartPointer<vtkSelectionNode>::New();
            newNode->DeepCopy(node);
            refinedSelection->AddNode(newNode);
            continue;
        }

        // For each selected ID, check if it's inside the polygon
        // This requires world-to-screen coordinate conversion
        vtkSmartPointer<vtkIdTypeArray> filteredList =
                vtkSmartPointer<vtkIdTypeArray>::New();
        filteredList->SetName(selectionList->GetName());

        vtkMapper* mapper = actor->GetMapper();
        if (!mapper) continue;

        vtkDataSet* data = mapper->GetInput();
        if (!data) continue;

        // The node carries a vtkSelectionNode::SelectionField, where CELL == 0
        // and POINT == 1 -- the opposite of vtkDataObject's association enum.
        // Comparing across the two enums projected point IDs as cell centres
        // and cell IDs as points.
        const bool isPointNode =
                node->GetFieldType() == vtkSelectionNode::POINT;

        for (vtkIdType i = 0; i < selectionList->GetNumberOfTuples(); ++i) {
            vtkIdType id = selectionList->GetValue(i);

            // Get world coordinates
            double worldPos[3] = {0, 0, 0};
            if (isPointNode) {
                if (id >= 0 && id < data->GetNumberOfPoints()) {
                    data->GetPoint(id, worldPos);
                } else {
                    continue;
                }
            } else {
                // For cells, use cell center
                if (id >= 0 && id < data->GetNumberOfCells()) {
                    double bounds[6];
                    data->GetCellBounds(id, bounds);
                    worldPos[0] = (bounds[0] + bounds[1]) / 2.0;
                    worldPos[1] = (bounds[2] + bounds[3]) / 2.0;
                    worldPos[2] = (bounds[4] + bounds[5]) / 2.0;
                } else {
                    continue;
                }
            }

            // Convert world to display coordinates
            if (m_renderer) {
                double displayPos[3];
                m_renderer->SetWorldPoint(worldPos[0], worldPos[1], worldPos[2],
                                          1.0);
                m_renderer->WorldToDisplay();
                m_renderer->GetDisplayPoint(displayPos);

                int screenPoint[2] = {static_cast<int>(displayPos[0]),
                                      static_cast<int>(displayPos[1])};

                // Test if point is inside polygon
                if (pointInPolygon(screenPoint, polygon, numPoints)) {
                    filteredList->InsertNextValue(id);
                }
            } else {
                // No renderer, keep all points
                filteredList->InsertNextValue(id);
            }
        }

        // Create new node with filtered list
        if (filteredList->GetNumberOfTuples() > 0) {
            vtkSmartPointer<vtkSelectionNode> newNode =
                    vtkSmartPointer<vtkSelectionNode>::New();
            newNode->DeepCopy(node);
            newNode->SetSelectionList(filteredList);
            refinedSelection->AddNode(newNode);
        }
    }

    return refinedSelection;
}

//-----------------------------------------------------------------------------
// Static Utility Methods (merged from cvSelectionToolHelper)
//-----------------------------------------------------------------------------
bool cvSelectionPipeline::promptUser(const QString& settingsKey,
                                     const QString& title,
                                     const QString& message,
                                     QWidget* parent) {
    // Check if user has disabled this instruction
    QSettings settings;
    QString key = QString("SelectionTools/DontShowAgain/%1").arg(settingsKey);
    bool dontShow = settings.value(key, false).toBool();

    if (dontShow) {
        return false;  // Don't show dialog
    }

    // Create custom dialog (ParaView-style)
    QDialog dialog(parent);
    dialog.setWindowTitle(title);
    dialog.setModal(true);  // Modal - blocks until user responds

    QVBoxLayout* mainLayout = new QVBoxLayout(&dialog);
    mainLayout->setContentsMargins(20, 20, 20, 20);
    mainLayout->setSpacing(15);

    // Icon + message text
    QHBoxLayout* contentLayout = new QHBoxLayout();

    // Information icon
    QLabel* iconLabel = new QLabel(&dialog);
    QIcon infoIcon =
            dialog.style()->standardIcon(QStyle::SP_MessageBoxInformation);
    iconLabel->setPixmap(infoIcon.pixmap(32, 32));
    iconLabel->setAlignment(Qt::AlignTop);
    contentLayout->addWidget(iconLabel);

    // Message text
    QLabel* textLabel = new QLabel(message, &dialog);
    textLabel->setWordWrap(true);
    textLabel->setTextFormat(Qt::RichText);
    textLabel->setMinimumWidth(400);
    contentLayout->addWidget(textLabel, 1);

    mainLayout->addLayout(contentLayout);

    // "Don't show this message again" checkbox (ParaView-style)
    QCheckBox* dontShowAgainCheckBox = new QCheckBox(
            QObject::tr("Do not show this message again"), &dialog);
    mainLayout->addWidget(dontShowAgainCheckBox);

    // OK button
    QDialogButtonBox* buttonBox =
            new QDialogButtonBox(QDialogButtonBox::Ok, &dialog);
    QObject::connect(buttonBox, &QDialogButtonBox::accepted, &dialog,
                     &QDialog::accept);
    mainLayout->addWidget(buttonBox);

    // Show dialog (modal - exec() blocks until user responds)
    dialog.exec();

    // Save preference if user checked "don't show again"
    if (dontShowAgainCheckBox->isChecked()) {
        settings.setValue(key, true);
    }

    return true;
}
