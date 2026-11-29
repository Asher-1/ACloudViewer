// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Shared fixtures for the VtkEngine selection gates.
///
/// The gate is split per topic exactly like upstream VTK, which keeps one
/// subject per .cxx under each module's Testing/Cxx directory. These are the
/// deterministic scenes and ID accessors those files share; upstream sphere /
/// splat ID literals are replaced by explicit geometry because such literals
/// encode a VTK version's tessellation plus a driver's rasterization, not
/// selection logic.
///
/// Not ported, because their subject has no owner in this repo: the QUERY
/// expression language (TestSelectionExpression), vtkConvertSelection,
/// vtkSelectVisiblePoints, vtkLinearSelector, vtkCellDistanceSelector,
/// vtkExtractValues / vtkExtractRows and the HyperTreeGrid / DataAssembly
/// extraction family. Porting them would test VTK, not this module. Pixel
/// baselines (*.png.sha512) and GUI session XML are likewise out of scope.

#pragma once

#include <vtkVersion.h>
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 4, 0)
#include <vtk_glad.h>
#else
#include <vtk_glew.h>
#endif

#include <QVTKOpenGLNativeWidget.h>
#include <ecvMesh.h>
#include <ecvPointCloud.h>
#include <ecvRepresentationManager.h>
#include <ecvViewManager.h>
#include <ecvViewRepresentation.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkActorCollection.h>
#include <vtkCamera.h>
#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkCompositeDataDisplayAttributes.h>
#include <vtkCompositePolyDataMapper.h>
#if VTK_VERSION_NUMBER < VTK_VERSION_CHECK(9, 5, 0)
#include <vtkCompositePolyDataMapper2.h>
#endif
#include <vtkCubeSource.h>
#include <vtkDataObject.h>
#include <vtkDoubleArray.h>
#include <vtkIdTypeArray.h>
#include <vtkInformation.h>
#include <vtkIntArray.h>
#include <vtkLookupTable.h>
#include <vtkMatrix4x4.h>
#include <vtkMultiBlockDataSet.h>
#include <vtkNew.h>
#include <vtkPartitionedDataSet.h>
#include <vtkPartitionedDataSetCollection.h>
#include <vtkPlane.h>
#include <vtkPlaneCollection.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSelection.h>
#include <vtkSelectionNode.h>
#include <vtkSmartPointer.h>
#include <vtkSphereSource.h>
#include <vtkTable.h>
#include <vtkTransform.h>
#include <vtkVersion.h>

#include <QApplication>
#include <QMainWindow>
#include <QSet>
#include <QSurfaceFormat>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "CompositeBlockRegistry.h"
#include "Tools/SelectionTools/cvHardwareSelector.h"
#include "Tools/SelectionTools/cvSelectionAlgebra.h"
#include "Tools/SelectionTools/cvSelectionHighlighter.h"
#include "Tools/SelectionTools/cvSelectionPipeline.h"
#include "Tools/SelectionTools/cvViewSelectionManager.h"
#include "VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h"
#include "Visualization/VtkDisplayTools.h"
#include "Visualization/VtkVis.h"
#include "Visualization/vtkGLView.h"

namespace cvSelectionTest {

inline vtkSmartPointer<vtkPolyData> MakeSingleVertexPolyData(double offset) {
    vtkNew<vtkPoints> points;
    points->InsertNextPoint(offset, 0.0, 0.0);
    vtkNew<vtkIdTypeArray> ids;
    ids->SetNumberOfValues(1);
    ids->SetValue(0, 0);
    vtkNew<vtkCellArray> cells;
    cells->SetCells(1, ids);
    vtkSmartPointer<vtkPolyData> poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetVerts(cells);
    return poly;
}

inline vtkSmartPointer<vtkActor> MakeSelectionActor(int kind, double z) {
    vtkNew<vtkPoints> points;
    points->InsertNextPoint(-0.5, -0.5, z);
    points->InsertNextPoint(0.5, -0.5, z);
    points->InsertNextPoint(0.0, 0.5, z);
    vtkNew<vtkCellArray> cells;
    const vtkIdType ids[] = {0, 1, 2};
    cells->InsertNextCell(kind == 0 ? 1 : 3, ids);
    vtkNew<vtkPolyData> poly;
    poly->SetPoints(points);
    if (kind == 0) {
        poly->SetVerts(cells);
    } else if (kind == 1) {
        poly->SetLines(cells);
    } else {
        poly->SetPolys(cells);
    }
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputData(poly);
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetPointSize(20);
    actor->GetProperty()->SetLineWidth(8);
    return actor;
}

inline cvSelectionData MakeSelection(
        const QVector<qint64>& sourceIds,
        cvSelectionData::FieldAssociation association,
        vtkActor* actor,
        vtkPolyData* polyData,
        unsigned int blockIndex,
        const QVector<qint64>& localIds) {
    cvSelectionData selection(sourceIds, association);
    cvActorSelectionInfo info;
    info.actor = actor;
    info.polyData = polyData;
    info.blockIndex = blockIndex;
    info.selectedIds = localIds;
    selection.addActorInfo(info);
    return selection;
}

inline QSet<qint64> LocalIds(const cvSelectionData& selection,
                             vtkActor* actor,
                             vtkPolyData* polyData,
                             unsigned int blockIndex) {
    for (const cvActorSelectionInfo& info : selection.actorInfos()) {
        if (info.actor == actor && info.polyData == polyData &&
            info.blockIndex == blockIndex) {
            QSet<qint64> ids;
            for (qint64 id : info.selectedIds) ids.insert(id);
            return ids;
        }
    }
    return {};
}

inline cvSelectionData QualifiedSelection(vtkActor* actor,
                                          vtkPolyData* poly,
                                          const QString& source,
                                          qint64 sourceId,
                                          qint64 localId = 0) {
    auto selection = MakeSelection({sourceId}, cvSelectionData::POINTS, actor,
                                   poly, 0, {localId});
    auto info = selection.actorInfo();
    info.sourceId = source;
    info.sourceIds = {sourceId};
    selection.clearActorInfo();
    selection.addActorInfo(info);
    return selection;
}

//=============================================================================
// ParaView selection-alignment gate
//
// Each case pins the transferable invariant of one upstream VTK logic test.
// Pixel baselines (*.png.sha512), GUI session XML, Charts/Chemistry/HTG and
// IO array-enablement tests observe something this module does not own, so
// they are deliberately out of scope. Upstream sphere/splat ID literals are
// replaced by deterministic geometry: those literals encode a VTK version's
// tessellation plus a driver's rasterization, not selection logic.
//
// Upstream tests whose subject has no owner here are NOT ported: the QUERY
// expression language (TestSelectionExpression), vtkConvertSelection,
// vtkSelectVisiblePoints, vtkLinearSelector, vtkCellDistanceSelector,
// vtkExtractValues / vtkExtractRows and the HyperTreeGrid / DataAssembly
// extraction family are unreferenced in this repo. Porting them would test
// VTK, not this module.
//
//   Common/DataModel/TestSelectionSubtract        -> Subtract*
//   Common/DataModel/vtkSelection set algebra     -> BooleanOperators*
//   Filters/Core/TestAppendSelection              -> Append*
//   Filters/Extraction/TestExtractSelection       -> ExtractSelection*
//   Filters/Extraction/TestExpandMarkedElements   -> GrowShrink*
//   Rendering/Core/TestPointSelection[WithCellData]
//   Rendering/OpenGL2/TestPointGaussianSelection  -> AreaPick*
//   Rendering/Core/TestAreaSelections             -> ThroughSelection*
//   Rendering/Core/TestPolygonSelection           -> Polygon*
//   Remoting/Application/PythonSelection.py       -> GrowShrinkRoundTrips*,
//        AttributeFilters*, GeometricFilters*, FilterCombines*, PointLayer*
//        (its CheckSelection counts are numeric assertions, independent of
//        the screenshot baselines in the same script)
//   vtkPVRenderView selection cache / interaction mode, vtkPVHardwareSelector
//        PointPickingRadius, vtkPVRenderView::GetSelectionSource
//        -> SelectionCache*, SelectionMode*, PointPickingRadius*,
//           SelectionAccessors*, IdSpaceConversion*
//   No upstream counterpart (owner-side contracts): OverlayMemo*, Oversized*,
//        ClearHighlights*, and the SelectionPipelineRegression suite above.
//=============================================================================

inline QSet<qint64> IdSet(const cvSelectionData& selection) {
    QSet<qint64> ids;
    for (qint64 id : selection.ids()) ids.insert(id);
    return ids;
}

inline cvSelectionData IdSelection(
        const std::vector<qint64>& ids,
        cvSelectionData::FieldAssociation association) {
    QVector<qint64> vector;
    for (qint64 id : ids) vector.append(id);
    return cvSelectionData(vector, association);
}

// n points, each its own vertex cell: the universe for complement/grow cases.
inline vtkSmartPointer<vtkPolyData> MakeUniversePoly(vtkIdType n) {
    vtkNew<vtkPoints> points;
    vtkNew<vtkCellArray> verts;
    for (vtkIdType i = 0; i < n; ++i) {
        points->InsertNextPoint(i, 0.0, 0.0);
        verts->InsertNextCell(1, &i);
    }
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetVerts(verts);
    return poly;
}

// Upstream TestExpandMarkedElements drives vtkExpandMarkedElements with
// NumberOfLayers / RemoveSeedOn / RemoveIntermediateLayersOn. A triangle chain
// 0-1-2-3 makes every layer boundary explicit.
inline vtkSmartPointer<vtkPolyData> MakeTriangleChain() {
    vtkNew<vtkPoints> points;
    points->InsertNextPoint(0, 0, 0);  // 0
    points->InsertNextPoint(1, 0, 0);  // 1
    points->InsertNextPoint(0, 1, 0);  // 2
    points->InsertNextPoint(1, 1, 0);  // 3
    points->InsertNextPoint(2, 0, 0);  // 4
    points->InsertNextPoint(2, 1, 0);  // 5
    const vtkIdType t0[] = {0, 1, 2};
    const vtkIdType t1[] = {1, 3, 2};
    const vtkIdType t2[] = {1, 4, 3};
    const vtkIdType t3[] = {4, 5, 3};
    vtkNew<vtkCellArray> triangles;
    triangles->InsertNextCell(3, t0);
    triangles->InsertNextCell(3, t1);
    triangles->InsertNextCell(3, t2);
    triangles->InsertNextCell(3, t3);
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetPolys(triangles);
    poly->BuildLinks();
    return poly;
}

// DB-backed vertex grid: display IDs equal source IDs (no mapping array), and
// every cloud is a real DB child so dataSelectionProps admits it. Replaces the
// upstream sphere/splat fixtures whose ID literals depend on tessellation and
// rasterization rather than on selection logic.
struct VertexGridScene {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    ccHObject root{"paraview-alignment"};
    std::vector<std::unique_ptr<ccPointCloud>> clouds;
    Visualization::VtkVis vis;
    ccHObject* previousRoot = ecvViewManager::instance().globalDBRoot();

    VertexGridScene() : vis(renderer, window, style) {
        window->SetSize(200, 200);
        window->SetMultiSamples(0);
        window->SetOffScreenRendering(1);
        window->AddRenderer(renderer);
        auto* camera = renderer->GetActiveCamera();
        camera->SetPosition(0, 0, 5);
        camera->SetFocalPoint(0, 0, 0);
        camera->ParallelProjectionOn();
        camera->SetParallelScale(1.0);
        camera->SetClippingRange(0.1, 10.0);
        ecvViewManager::instance().setGlobalDBRoot(&root);
    }
    ~VertexGridScene() {
        ecvViewManager::instance().setGlobalDBRoot(previousRoot);
        root.removeAllChildren();  // DP_NONE: do not own heap entities.
    }

    // 4x4 grid over [-0.75, 0.75]; id = row * 4 + col, row 0 at y = -0.75.
    // With a 200px viewport and parallel scale 1 the points land on pixels
    // 25 / 75 / 125 / 175, so screen regions map to exact ID sets.
    vtkActor* addGrid(const char* name, double z) {
        auto cloud = std::make_unique<ccPointCloud>(name);
        if (!cloud->reserve(16)) return nullptr;
        vtkNew<vtkPoints> points;
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                const double x = -0.75 + 0.5 * col;
                const double y = -0.75 + 0.5 * row;
                cloud->addPoint(CCVector3(x, y, z));
                points->InsertNextPoint(x, y, z);
            }
        }
        vtkNew<vtkCellArray> verts;
        for (vtkIdType i = 0; i < 16; ++i) verts->InsertNextCell(1, &i);
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        poly->SetPoints(points);
        poly->SetVerts(verts);
        const auto sourceId = cloud->getViewId().toStdString();
        root.addChild(cloud.get(), ccHObject::DP_NONE);
        if (!vis.addPointCloud(poly, sourceId)) return nullptr;
        vis.setCurrentSourceObject(cloud.get(), sourceId);
        clouds.push_back(std::move(cloud));
        return vis.getActorById(sourceId);
    }
};

// A regular triangulated grid: quad (r, c) is split into triangles 2*(r*W+c)
// and 2*(r*W+c)+1. Unlike the open chain, an interior seed's distance rings are
// complete, which is the precondition for the upstream grow/shrink round trip.
inline vtkSmartPointer<vtkPolyData> MakeTriangleGrid(int width, int height) {
    vtkNew<vtkPoints> points;
    for (int r = 0; r <= height; ++r) {
        for (int c = 0; c <= width; ++c) {
            points->InsertNextPoint(c, r, 0.0);
        }
    }
    const auto vertex = [width](int r, int c) -> vtkIdType {
        return r * (width + 1) + c;
    };
    vtkNew<vtkCellArray> triangles;
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const vtkIdType lower[] = {vertex(r, c), vertex(r, c + 1),
                                       vertex(r + 1, c)};
            const vtkIdType upper[] = {vertex(r, c + 1), vertex(r + 1, c + 1),
                                       vertex(r + 1, c)};
            triangles->InsertNextCell(3, lower);
            triangles->InsertNextCell(3, upper);
        }
    }
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetPolys(triangles);
    poly->BuildLinks();
    return poly;
}

inline QSet<qint64> RawIds(vtkSelection* selection,
                           cvSelectionPipeline::FieldAssociation association) {
    QSet<qint64> ids;
    auto array =
            cvSelectionPipeline::extractSelectionIds(selection, association);
    if (array) {
        for (vtkIdType i = 0; i < array->GetNumberOfTuples(); ++i)
            ids.insert(array->GetValue(i));
    }
    return ids;
}

inline vtkSmartPointer<vtkSelectionNode> MakeIdNode(
        const std::vector<vtkIdType>& ids, int fieldType, vtkProp* prop) {
    vtkNew<vtkIdTypeArray> list;
    for (vtkIdType id : ids) list->InsertNextValue(id);
    auto node = vtkSmartPointer<vtkSelectionNode>::New();
    node->SetContentType(vtkSelectionNode::INDICES);
    node->SetFieldType(fieldType);
    node->SetSelectionList(list);
    if (prop) node->GetProperties()->Set(vtkSelectionNode::PROP(), prop);
    return node;
}

inline vtkSmartPointer<vtkIntArray> MakeScreenPolygon(
        const std::vector<int>& xy) {
    auto polygon = vtkSmartPointer<vtkIntArray>::New();
    polygon->SetNumberOfComponents(2);
    for (int value : xy) polygon->InsertNextValue(value);
    return polygon;
}

}  // namespace cvSelectionTest
