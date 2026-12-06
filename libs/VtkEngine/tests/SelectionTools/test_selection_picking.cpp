// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Hardware selection, area/through/polygon picking and picking radius.
///
/// Upstream layout mirrored here:
///   VTK/Rendering/Core/Testing/Cxx/TestPointSelection.cxx
///   VTK/Rendering/Core/Testing/Cxx/TestPointSelectionWithCellData.cxx
///   VTK/Rendering/Core/Testing/Cxx/TestAreaSelections.cxx
///   VTK/Rendering/Core/Testing/Cxx/TestPolygonSelection.cxx
///   VTK/Rendering/OpenGL2/Testing/Cxx/TestPointGaussianSelection.cxx
///   ParaView vtkPVHardwareSelector PointPickingRadius
///
/// Owner: Tools/SelectionTools/cvHardwareSelector + the raster entry points of
/// cvSelectionPipeline. Run under xvfb-run on Linux.

#include "SelectionTestSupport.h"

using namespace cvSelectionTest;

// Real hardware-selection regression: run under Xvfb on headless Linux.
TEST(SelectionPipelineRegression, HardwareSelectionExcludesAuxiliaryProps) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) {
        GTEST_SKIP() << "Hardware selection requires DISPLAY (use xvfb-run)";
    }
#endif
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->SetSize(200, 200);
    window->SetMultiSamples(0);
    window->SetOffScreenRendering(1);
    window->AddRenderer(renderer);

    auto source = MakeSelectionActor(2, 0.0);
    renderer->AddActor(source);
    auto neverPickable = MakeSelectionActor(2, 0.8);
    neverPickable->PickableOff();
    renderer->AddActor(neverPickable);
    auto invisible = MakeSelectionActor(2, 0.9);
    invisible->VisibilityOff();
    renderer->AddActor(invisible);
    auto* camera = renderer->GetActiveCamera();
    camera->SetPosition(0, 0, 5);
    camera->SetFocalPoint(0, 0, 0);
    camera->ParallelProjectionOn();
    camera->SetParallelScale(1.0);
    renderer->ResetCameraClippingRange();
    window->Render();

    vtkNew<cvHardwareSelector> selector;
    selector->SetRenderer(renderer);
    // Inclusion must not make an originally non-pickable prop pickable.
    selector->SetSelectableProps(
            {source.GetPointer(), neverPickable.GetPointer()});
    int region[] = {10, 10, 189, 189};
    int polygon[] = {10, 10, 189, 10, 189, 189, 10, 189};
    auto selectedIds = [&](int association, bool usePolygon) {
        selector->SetFieldAssociation(association);
        selector->InvalidateCachedSelection();
        vtkSmartPointer<vtkSelection> selection;
        selection.TakeReference(usePolygon ? selector->PolygonSelect(polygon, 8)
                                           : selector->Select(region));
        QSet<qint64> ids;
        EXPECT_NE(nullptr, selection.GetPointer());
        if (!selection) return ids;
        for (unsigned int i = 0; i < selection->GetNumberOfNodes(); ++i) {
            auto* node = selection->GetNode(i);
            EXPECT_EQ(source.GetPointer(),
                      node->GetProperties()->Get(vtkSelectionNode::PROP()));
            auto* values =
                    vtkIdTypeArray::SafeDownCast(node->GetSelectionList());
            EXPECT_NE(nullptr, values);
            if (values) {
                for (vtkIdType j = 0; j < values->GetNumberOfTuples(); ++j) {
                    ids.insert(values->GetValue(j));
                }
            }
        }
        EXPECT_EQ(1, source->GetPickable());
        EXPECT_EQ(0, neverPickable->GetPickable());
        EXPECT_EQ(1, source->GetVisibility());
        EXPECT_EQ(1, neverPickable->GetVisibility());
        EXPECT_EQ(0, invisible->GetVisibility());
        return ids;
    };

    for (int association : {vtkDataObject::FIELD_ASSOCIATION_POINTS,
                            vtkDataObject::FIELD_ASSOCIATION_CELLS}) {
        for (bool usePolygon : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "association=" << association
                                              << " polygon=" << usePolygon);
            const auto baseline = selectedIds(association, usePolygon);
            const QSet<qint64> expected =
                    association == vtkDataObject::FIELD_ASSOCIATION_POINTS
                            ? QSet<qint64>{0, 1, 2}
                            : QSet<qint64>{0};
            ASSERT_EQ(expected, baseline);
            for (int kind : {0, 1, 2}) {
                SCOPED_TRACE(::testing::Message() << "helper kind=" << kind);
                auto helper = MakeSelectionActor(kind, 0.5);
                renderer->AddActor(helper);
                EXPECT_EQ(baseline, selectedIds(association, usePolygon));
                EXPECT_EQ(1, helper->GetPickable());
                EXPECT_EQ(1, helper->GetVisibility());
                renderer->RemoveActor(helper);
                EXPECT_EQ(baseline, selectedIds(association, usePolygon));
            }
            selector->SetSelectableProps({});
            EXPECT_TRUE(selectedIds(association, usePolygon).isEmpty());
            selector->SetSelectableProps(
                    {source.GetPointer(), neverPickable.GetPointer()});
        }
    }
}

// The ID buffers belong to a scene state, not to a query: repeated picks, a
// different region, an invert or an appearance change must not recapture, while
// camera/viewport/geometry/transform/visibility/association changes must.
TEST(SelectionPipelineRegression,
     HardwareSelectionReusesBuffersUntilSceneChanges) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) {
        GTEST_SKIP() << "Hardware selection requires DISPLAY (use xvfb-run)";
    }
#endif
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->SetSize(200, 200);
    window->SetMultiSamples(0);
    window->SetOffScreenRendering(1);
    window->AddRenderer(renderer);
    auto source = MakeSelectionActor(2, 0.0);
    renderer->AddActor(source);
    auto* poly = vtkPolyData::SafeDownCast(source->GetMapper()->GetInput());
    auto* camera = renderer->GetActiveCamera();
    camera->SetPosition(0, 0, 5);
    camera->SetFocalPoint(0, 0, 0);
    camera->ParallelProjectionOn();
    camera->SetParallelScale(1.0);
    renderer->ResetCameraClippingRange();
    window->Render();

    vtkNew<cvHardwareSelector> selector;
    selector->SetRenderer(renderer);
    selector->SetSelectableProps({source.GetPointer()});
    selector->SetFieldAssociation(vtkDataObject::FIELD_ASSOCIATION_POINTS);
    int region[] = {10, 10, 189, 189};
    auto capture = [&] {
        vtkSmartPointer<vtkSelection> selection;
        selection.TakeReference(selector->Select(region));
        ASSERT_NE(nullptr, selection.GetPointer());
        EXPECT_FALSE(selector->NeedToRenderForSelection());
    };

    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();
    // Re-publishing the same data props and asking another region are queries.
    selector->SetSelectableProps({source.GetPointer()});
    EXPECT_FALSE(selector->NeedToRenderForSelection());
    int other[] = {20, 20, 100, 100};
    vtkSmartPointer<vtkSelection> second;
    second.TakeReference(selector->Select(other));
    ASSERT_NE(nullptr, second.GetPointer());
    EXPECT_FALSE(selector->NeedToRenderForSelection());
    // A plain redraw of an unchanged scene is not a new ID buffer.
    window->Render();
    EXPECT_FALSE(selector->NeedToRenderForSelection());

    camera->SetParallelScale(0.8);
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();

    window->SetSize(240, 240);
    window->Render();
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();

    source->SetPosition(0.1, 0, 0);
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();

    poly->GetPoints()->SetPoint(0, -0.4, -0.4, 0.0);
    poly->Modified();
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();

    source->PickableOff();
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    source->PickableOn();
    capture();

    selector->SetFieldAssociation(vtkDataObject::FIELD_ASSOCIATION_CELLS);
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();

    // Released buffers are never reusable, even with an unchanged scene.
    selector->ClearBuffers();
    selector->Modified();
    EXPECT_TRUE(selector->NeedToRenderForSelection());
    capture();
}

TEST(SelectionPipelineRegression,
     DbBackedSelectionExcludesRegisteredLabelGeometry) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->SetSize(200, 200);
    window->SetMultiSamples(0);
    window->SetOffScreenRendering(1);
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    ccHObject root("selection-test");
    ccPointCloud cloud("source");
    ASSERT_TRUE(cloud.reserve(13));
    for (int i = 0; i < 13; ++i) {
        cloud.addPoint(i == 2   ? CCVector3(-0.5, -0.5, 0)
                       : i == 7 ? CCVector3(0.5, -0.5, 0)
                                : CCVector3(0, 0.5, 0));
    }
    ccMesh mesh(&cloud);
    ASSERT_TRUE(mesh.reserve(5));
    for (int i = 0; i < 5; ++i) mesh.addTriangle(2, 7, 12);
    root.addChild(&cloud, ccHObject::DP_NONE);
    root.addChild(&mesh, ccHObject::DP_NONE);
    struct RestoreRoot {
        ccHObject& root;
        ccHObject* previous = ecvViewManager::instance().globalDBRoot();
        ~RestoreRoot() {
            ecvViewManager::instance().setGlobalDBRoot(previous);
            root.removeAllChildren();  // DP_NONE: do not own stack entities.
        }
    } restore{root};
    ecvViewManager::instance().setGlobalDBRoot(&root);

    auto geometry = MakeSelectionActor(2, 0.0);
    auto* poly = vtkPolyData::SafeDownCast(geometry->GetMapper()->GetInput());
    vtkNew<vtkIdTypeArray> pointIds;
    pointIds->SetName("vtkOriginalPointIds");
    for (vtkIdType id : {2, 7, 12}) pointIds->InsertNextValue(id);
    poly->GetPointData()->AddArray(pointIds);
    vtkNew<vtkIdTypeArray> cellIds;
    cellIds->SetName("vtkOriginalCellIds");
    cellIds->InsertNextValue(4);
    poly->GetCellData()->AddArray(cellIds);
    const auto sourceId = mesh.getViewId().toStdString();
    ASSERT_TRUE(vis.addPointCloud(poly, sourceId));
    vis.setCurrentSourceObject(&mesh, sourceId);
    auto* source = vis.getActorById(sourceId);
    ASSERT_NE(nullptr, source);
    // Non-identity geometry must be tested in world space by through-selection.
    source->SetPosition(0.1, 0.1, 0.0);
    auto* camera = renderer->GetActiveCamera();
    camera->SetPosition(0, 0, 5);
    camera->SetFocalPoint(0, 0, 0);
    camera->ParallelProjectionOn();
    camera->SetParallelScale(1.0);
    camera->SetClippingRange(0.1, 10.0);
    window->Render();

    // Like a label's facet: ordinary registered mesh, but NOT a DB child.
    ccMesh temporaryMesh(&cloud);
    const auto helperId = temporaryMesh.getViewId().toStdString();
    auto helperGeometry = MakeSelectionActor(2, 0.5);
    auto* helperPoly =
            vtkPolyData::SafeDownCast(helperGeometry->GetMapper()->GetInput());
    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&vis);
    int region[] = {10, 10, 189, 189};
    vtkNew<vtkIntArray> polygon;
    polygon->SetNumberOfComponents(2);
    for (int xy : {10, 10, 189, 10, 189, 189, 10, 189}) {
        polygon->InsertNextValue(xy);
    }
    for (bool attached : {false, true, false}) {
        if (attached) {
            ASSERT_TRUE(vis.addPointCloud(helperPoly, helperId));
            vis.setCurrentSourceObject(&temporaryMesh, helperId);
        } else {
            vis.removePointCloud(helperId);
            vis.removeSourceObject(helperId);
        }
        const auto props = cvSelectionPipeline::dataSelectionProps(&vis);
        ASSERT_EQ(1u, props.size());
        EXPECT_EQ(1u, props.count(source));
        for (bool cells : {false, true}) {
            for (int mode : {0, 1, 2}) {
                SCOPED_TRACE(::testing::Message()
                             << "helper=" << attached << " cells=" << cells
                             << " mode=" << mode);
                cvSelectionData selected;
                if (mode == 0) {
                    selected = cells ? pipeline.selectCellsOnSurface(region)
                                     : pipeline.selectPointsOnSurface(region);
                } else if (mode == 1) {
                    selected = cells ? pipeline.selectCellsInPolygon(polygon)
                                     : pipeline.selectPointsInPolygon(polygon);
                } else {
                    selected = cells ? pipeline.selectCellsInFrustum(region)
                                     : pipeline.selectPointsInFrustum(region);
                }
                ASSERT_EQ(1, selected.actorInfos().size());
                EXPECT_EQ(source, selected.primaryActor());
                EXPECT_EQ((cells ? QSet<qint64>{0} : QSet<qint64>{0, 1, 2}),
                          LocalIds(selected, source, poly, 0));
                QSet<qint64> sourceIds;
                for (qint64 id : selected.ids()) sourceIds.insert(id);
                EXPECT_EQ((cells ? QSet<qint64>{4} : QSet<qint64>{2, 7, 12}),
                          sourceIds);
                if (attached) {
                    EXPECT_EQ(1, vis.getActorById(helperId)->GetVisibility());
                    EXPECT_EQ(1, vis.getActorById(helperId)->GetPickable());
                }
            }
        }
    }
    // Only the translated top vertex is in this small world-space region.
    int translatedVertex[] = {105, 155, 120, 170};
    auto throughPoint = pipeline.selectPointsInFrustum(translatedVertex);
    EXPECT_EQ((QSet<qint64>{2}), LocalIds(throughPoint, source, poly, 0));
    EXPECT_EQ((QVector<qint64>{12}), throughPoint.ids());
    auto throughCell = pipeline.selectCellsInFrustum(translatedVertex);
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(throughCell, source, poly, 0));
    EXPECT_EQ((QVector<qint64>{4}), throughCell.ids());

    // Composite input is a data object, not a dataset. Cover both mapper
    // generations and keep hidden/unpickable blocks out of through-selection.
    vtkNew<vtkMultiBlockDataSet> blocks;
    blocks->SetBlock(0, poly);
    vtkNew<vtkCompositeDataDisplayAttributes> attributes;
#if VTK_VERSION_NUMBER >= VTK_VERSION_CHECK(9, 5, 0)
    vtkNew<vtkCompositePolyDataMapper> composite;
#else
    vtkNew<vtkCompositePolyDataMapper2> composite;
#endif
    composite->SetInputDataObject(blocks);
    composite->SetCompositeDataDisplayAttributes(attributes);
    source->SetMapper(composite);
    for (bool cells : {false, true}) {
        auto select = [&]() {
            return cells ? pipeline.selectCellsInFrustum(region)
                         : pipeline.selectPointsInFrustum(region);
        };
        attributes->SetBlockVisibility(poly, false);
        EXPECT_TRUE(select().isEmpty());
        attributes->SetBlockVisibility(poly, true);
        attributes->SetBlockPickability(poly, false);
        EXPECT_TRUE(select().isEmpty());
        attributes->SetBlockPickability(poly, true);
        const auto selected = select();
        ASSERT_EQ(1, selected.actorInfos().size());
        EXPECT_EQ((cells ? QSet<qint64>{0} : QSet<qint64>{0, 1, 2}),
                  LocalIds(selected, source, poly, 0));
        EXPECT_EQ((cells ? QVector<qint64>{4} : QVector<qint64>{2, 7, 12}),
                  selected.ids());
    }
}

TEST(SelectionPipelineRegression,
     NonPickableWhitelistedPointDoesNotOccludeSource) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->AddRenderer(renderer);
    window->SetSize(200, 200);
    window->SetMultiSamples(0);
    window->SetOffScreenRendering(1);
    auto source = MakeSelectionActor(2, 0);
    auto helper = MakeSelectionActor(0, 0.5);
    renderer->AddActor(source);
    renderer->AddActor(helper);
    helper->PickableOff();
    helper->VisibilityOff();
    auto* camera = renderer->GetActiveCamera();
    camera->SetPosition(0, 0, 5);
    camera->SetFocalPoint(0, 0, 0);
    camera->ParallelProjectionOn();
    camera->SetParallelScale(1);
    camera->SetClippingRange(0.1, 10);
    window->Render();
    vtkNew<cvHardwareSelector> selector;
    selector->SetRenderer(renderer);
    selector->SetFieldAssociation(vtkDataObject::FIELD_ASSOCIATION_POINTS);
    auto pick = [&]() {
        selector->SetSelectableProps(
                {source.GetPointer(), helper.GetPointer()});
        int region[] = {10, 10, 189, 189};
        vtkSmartPointer<vtkSelection> selection;
        selection.TakeReference(selector->Select(region));
        QSet<qint64> result;
        EXPECT_NE(nullptr, selection.GetPointer());
        if (!selection) return result;
        for (unsigned i = 0; i < selection->GetNumberOfNodes(); ++i) {
            auto* node = selection->GetNode(i);
            EXPECT_EQ(source.GetPointer(),
                      node->GetProperties()->Get(vtkSelectionNode::PROP()));
            auto* ids = vtkIdTypeArray::SafeDownCast(node->GetSelectionList());
            if (ids)
                for (vtkIdType j = 0; j < ids->GetNumberOfTuples(); ++j)
                    result.insert(ids->GetValue(j));
        }
        return result;
    };
    const auto baseline = pick();
    ASSERT_EQ((QSet<qint64>{0, 1, 2}), baseline);
    helper->VisibilityOn();
    EXPECT_EQ(baseline, pick());
    EXPECT_EQ(0, helper->GetPickable());
    EXPECT_EQ(1, helper->GetVisibility());
}

TEST(SelectionPipelineRegression,
     HardwarePicksStayInTheirSourceAndRenderWindow) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    vtkNew<vtkRenderer> ra, rb;
    vtkNew<vtkRenderWindow> wa, wb;
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> sa, sb;
    wa->AddRenderer(ra);
    wb->AddRenderer(rb);
    for (auto* window : {wa.GetPointer(), wb.GetPointer()}) {
        window->SetSize(200, 200);
        window->SetMultiSamples(0);
        window->SetOffScreenRendering(1);
    }
    Visualization::VtkVis va(ra, wa, sa), vb(rb, wb, sb);
    ccHObject root("two-window-selection-test");
    ccPointCloud cloudA("cloud-a"), cloudB("mesh-b-vertices");
    ASSERT_TRUE(cloudA.reserve(3));
    ASSERT_TRUE(cloudB.reserve(3));
    cloudA.addPoint(CCVector3(-0.5, -0.5, 0));
    cloudA.addPoint(CCVector3(0.5, -0.5, 0));
    cloudA.addPoint(CCVector3(0, 0.5, 0));
    cloudB.addPoint(CCVector3(0.5, -0.5, 0));
    cloudB.addPoint(CCVector3(0, 0.5, 0));
    cloudB.addPoint(CCVector3(-0.5, -0.5, 0));
    ccMesh meshB(&cloudB);
    ASSERT_TRUE(meshB.reserve(1));
    meshB.addTriangle(2, 0, 1);
    root.addChild(&cloudA, ccHObject::DP_NONE);
    root.addChild(&cloudB, ccHObject::DP_NONE);
    root.addChild(&meshB, ccHObject::DP_NONE);
    struct RestoreRoot {
        ccHObject& root;
        ccHObject* previous = ecvViewManager::instance().globalDBRoot();
        ~RestoreRoot() {
            ecvViewManager::instance().setGlobalDBRoot(previous);
            root.removeAllChildren();
        }
    } restore{root};
    ecvViewManager::instance().setGlobalDBRoot(&root);

    auto geometryA = MakeSelectionActor(2, 0);
    auto geometryB = MakeSelectionActor(2, 0);
    auto* pa = vtkPolyData::SafeDownCast(geometryA->GetMapper()->GetInput());
    auto* pb = vtkPolyData::SafeDownCast(geometryB->GetMapper()->GetInput());
    // Point clouds need one vertex CELL for every point, not triangle topology.
    vtkNew<vtkCellArray> vertices;
    for (vtkIdType i = 0; i < 3; ++i) vertices->InsertNextCell(1, &i);
    pa->SetPolys(nullptr);
    pa->SetVerts(vertices);
    vtkNew<vtkIdTypeArray> originalA, originalB;
    originalA->SetName("vtkOriginalPointIds");
    originalB->SetName("vtkOriginalPointIds");
    for (vtkIdType i : {0, 1, 2}) originalA->InsertNextValue(i);
    for (vtkIdType i : {2, 0, 1}) originalB->InsertNextValue(i);
    pa->GetPointData()->AddArray(originalA);
    pb->GetPointData()->AddArray(originalB);
    const auto sourceA = cloudA.getViewId().toStdString();
    const auto sourceB = meshB.getViewId().toStdString();
    ASSERT_TRUE(va.addPointCloud(pa, sourceA));
    ASSERT_TRUE(vb.addPointCloud(pb, sourceB));
    va.setCurrentSourceObject(&cloudA, sourceA);
    vb.setCurrentSourceObject(&meshB, sourceB);
    auto* actorA = va.getActorById(sourceA);
    auto* actorB = vb.getActorById(sourceB);
    ASSERT_NE(nullptr, actorA);
    ASSERT_NE(nullptr, actorB);
    actorB->SetPosition(0.1, 0.1, 0);
    for (auto* renderer : {ra.GetPointer(), rb.GetPointer()}) {
        auto* camera = renderer->GetActiveCamera();
        camera->SetPosition(0, 0, 5);
        camera->SetFocalPoint(0, 0, 0);
        camera->ParallelProjectionOn();
        camera->SetParallelScale(1);
        camera->SetClippingRange(0.1, 10);
    }
    // A transient label-like marker directly covers B's selected vertex.
    auto helper = MakeSelectionActor(0, 0.5);
    helper->SetPosition(0.1, 0.1, 0);
    rb->AddActor(helper);
    wa->Render();
    wb->Render();
    cvSelectionPipeline pipelineA, pipelineB;
    pipelineA.setVisualizer(&va);
    pipelineB.setVisualizer(&vb);
    int topA[] = {96, 146, 104, 154};
    int bottomLeftB[] = {56, 56, 64, 64};
    const auto pickedA = pipelineA.selectPointsOnSurface(topA);
    const auto pickedB = pipelineB.selectPointsOnSurface(bottomLeftB);
    ASSERT_EQ(1, pickedA.actorCount());
    ASSERT_EQ(1, pickedB.actorCount());
    EXPECT_EQ(QString::fromStdString(sourceA), pickedA.actorInfo().sourceId);
    EXPECT_EQ(QString::fromStdString(sourceB), pickedB.actorInfo().sourceId);
    EXPECT_EQ((QVector<qint64>{2}), pickedA.actorInfo().sourceIds);
    EXPECT_EQ((QVector<qint64>{2}), pickedB.actorInfo().sourceIds);
    EXPECT_EQ((QSet<qint64>{2}), LocalIds(pickedA, actorA, pa, 0));
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(pickedB, actorB, pb, 0));
    EXPECT_EQ(1, helper->GetVisibility());
    EXPECT_EQ(1, helper->GetPickable());
    auto combined = cvSelectionPipeline::combineSelections(
            pickedA, pickedB, cvSelectionPipeline::OPERATION_ADDITION);
    ASSERT_EQ(2, combined.actorCount());
    EXPECT_EQ(2, combined.count());
    auto overlayA =
            cvSelectionHighlighter::renderSelectionForView(&va, combined);
    auto overlayB =
            cvSelectionHighlighter::renderSelectionForView(&vb, combined);
    ASSERT_NE(nullptr, overlayA.GetPointer());
    ASSERT_NE(nullptr, overlayB.GetPointer());
    ASSERT_EQ(1, overlayA->GetNumberOfPoints());
    ASSERT_EQ(1, overlayB->GetNumberOfPoints());
    double pointA[3], pointB[3];
    overlayA->GetPoint(0, pointA);
    overlayB->GetPoint(0, pointB);
    const double expectedA[] = {0, 0.5, 0};
    const double expectedB[] = {-0.4, -0.4, 0};
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_NEAR(expectedA[axis], pointA[axis], 1e-6);
        EXPECT_NEAR(expectedB[axis], pointB[axis], 1e-6);
    }
    const auto faces = pipelineB.selectCellsOnSurface(bottomLeftB);
    ASSERT_EQ(1, faces.actorCount());
    EXPECT_EQ(cvSelectionData::CELLS, faces.fieldAssociation());
    EXPECT_EQ(QString::fromStdString(sourceB), faces.actorInfo().sourceId);
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(faces, actorB, pb, 0));
    cvSelectionHighlighter highlighter;
    highlighter.setVisualizer(&vb);
    vtkSmartPointer<vtkPolyData> faceOverlay;
    int overlayKind = cvSelectionHighlighter::SelectionOverlayNone;
    QObject::connect(&highlighter,
                     &cvSelectionHighlighter::selectionOverlayUpdated,
                     [&](vtkPolyData* poly, int kind) {
                         faceOverlay = poly;
                         overlayKind = kind;
                     });
    ASSERT_TRUE(highlighter.highlightSelection(faces));
    EXPECT_EQ(cvSelectionHighlighter::SelectionOverlaySurface, overlayKind);
    ASSERT_NE(nullptr, faceOverlay.GetPointer());
    EXPECT_EQ(1, faceOverlay->GetNumberOfPolys());
    EXPECT_EQ(0, faceOverlay->GetNumberOfVerts());
    EXPECT_EQ(1, helper->GetVisibility());
    EXPECT_EQ(1, helper->GetPickable());
}

// Upstream TestPointSelection / TestPointSelectionWithCellData pick the lower
// left quarter of a sphere; TestPointGaussianSelection additionally pins PROP
// identity and the POINTS association for a vertex cloud.
TEST(SelectionParaViewAlignment, AreaPickReturnsThePointsInsideTheRegion) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    auto* actor = scene.addGrid("grid", 0.0);
    ASSERT_NE(nullptr, actor);
    auto* poly = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
    ASSERT_NE(nullptr, poly);
    scene.window->Render();

    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);
    int quadrant[] = {0, 0, 99, 99};
    const auto picked = pipeline.selectPointsOnSurface(quadrant);
    ASSERT_EQ(1, picked.actorCount());
    EXPECT_EQ(actor, picked.primaryActor());
    EXPECT_EQ(cvSelectionData::POINTS, picked.fieldAssociation());
    EXPECT_EQ((QSet<qint64>{0, 1, 4, 5}), IdSet(picked));
    EXPECT_EQ((QSet<qint64>{0, 1, 4, 5}), LocalIds(picked, actor, poly, 0));

    int whole[] = {0, 0, 199, 199};
    EXPECT_EQ(16, pipeline.selectPointsOnSurface(whole).count());
    int miss[] = {190, 190, 199, 199};
    EXPECT_TRUE(pipeline.selectPointsOnSurface(miss).isEmpty());

    // The same region on the vertex cells selects one cell per picked point.
    const auto cells = pipeline.selectCellsOnSurface(quadrant);
    EXPECT_EQ(cvSelectionData::CELLS, cells.fieldAssociation());
    EXPECT_EQ((QSet<qint64>{0, 1, 4, 5}), IdSet(cells));
}

// Upstream TestAreaSelections contrasts the visible-element selector with
// vtkExtractSelectedFrustum: through-selection must include occluded geometry.
// Occlusion is asserted on the cell pass only. VTK's point ID pass keeps
// screen-coincident point layers pickable (measured: the same scene, region and
// selectable set return both layers for POINTS and only the near one for
// CELLS), so for points the ownable invariant is surface subset-of frustum.
TEST(SelectionParaViewAlignment, ThroughSelectionIncludesOccludedGeometry) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    auto* front = scene.addGrid("front", 0.0);
    auto* back = scene.addGrid("back", -1.0);
    ASSERT_NE(nullptr, front);
    ASSERT_NE(nullptr, back);
    auto* frontPoly = vtkPolyData::SafeDownCast(front->GetMapper()->GetInput());
    auto* backPoly = vtkPolyData::SafeDownCast(back->GetMapper()->GetInput());
    scene.window->Render();

    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);
    int region[] = {0, 0, 99, 99};
    const QSet<qint64> expected{0, 1, 4, 5};

    const auto surfaceCells = pipeline.selectCellsOnSurface(region);
    ASSERT_EQ(1, surfaceCells.actorCount());
    EXPECT_EQ(front, surfaceCells.primaryActor());
    EXPECT_EQ(expected, LocalIds(surfaceCells, front, frontPoly, 0));
    EXPECT_TRUE(LocalIds(surfaceCells, back, backPoly, 0).isEmpty());

    const auto throughCells = pipeline.selectCellsInFrustum(region);
    ASSERT_EQ(2, throughCells.actorCount());
    EXPECT_EQ(expected, LocalIds(throughCells, front, frontPoly, 0));
    EXPECT_EQ(expected, LocalIds(throughCells, back, backPoly, 0));

    const auto throughPoints = pipeline.selectPointsInFrustum(region);
    ASSERT_EQ(2, throughPoints.actorCount());
    EXPECT_EQ(expected, LocalIds(throughPoints, front, frontPoly, 0));
    EXPECT_EQ(expected, LocalIds(throughPoints, back, backPoly, 0));

    const auto surfacePoints = pipeline.selectPointsOnSurface(region);
    EXPECT_EQ(expected, LocalIds(surfacePoints, front, frontPoly, 0));
    EXPECT_TRUE(IdSet(surfacePoints).subtract(IdSet(throughPoints)).isEmpty());
}

// Upstream TestPolygonSelection replays a drawn polygon and refines the
// hardware result with point-in-polygon tests.
TEST(SelectionParaViewAlignment, PolygonSelectionRefinesByPointInPolygon) {
    vtkNew<vtkIntArray> square;
    square->SetNumberOfComponents(2);
    for (int xy : {10, 10, 90, 10, 90, 90, 10, 90}) {
        square->InsertNextValue(xy);
    }
    const vtkIdType corners = square->GetNumberOfTuples();
    int inside[] = {50, 50};
    int outside[] = {150, 50};
    EXPECT_TRUE(cvSelectionPipeline::pointInPolygon(inside, square, corners));
    EXPECT_FALSE(cvSelectionPipeline::pointInPolygon(outside, square, corners));

#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    auto* actor = scene.addGrid("grid", 0.0);
    ASSERT_NE(nullptr, actor);
    scene.window->Render();
    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);

    vtkNew<vtkIntArray> rectangle;
    rectangle->SetNumberOfComponents(2);
    for (int xy : {0, 0, 100, 0, 100, 100, 0, 100}) {
        rectangle->InsertNextValue(xy);
    }
    EXPECT_EQ((QSet<qint64>{0, 1, 4, 5}),
              IdSet(pipeline.selectPointsInPolygon(rectangle)));

    // Slanted edge: only the (25,25) point satisfies x/110 + y/60 <= 1.
    vtkNew<vtkIntArray> triangle;
    triangle->SetNumberOfComponents(2);
    for (int xy : {0, 0, 110, 0, 0, 60}) triangle->InsertNextValue(xy);
    const auto refined = pipeline.selectPointsInPolygon(triangle);
    EXPECT_EQ((QSet<qint64>{0}), IdSet(refined));

    // A polygon result never exceeds its bounding-box rectangle result.
    int bbox[] = {0, 0, 110, 110};
    const auto rect = pipeline.selectPointsOnSurface(bbox);
    EXPECT_TRUE(IdSet(refined).subtract(IdSet(rect)).isEmpty());
}

// Upstream vtkPVHardwareSelector::Select() only widens a pick when the result
// is empty AND the association is POINTS AND the region is a single pixel AND
// the radius is non-zero. Each gate is pinned separately.
TEST(SelectionParaViewAlignment,
     PointPickingRadiusOnlyWidensAnEmptyPointClick) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    ASSERT_NE(nullptr, scene.addGrid("radius-grid", 0.0));
    scene.window->Render();

    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);
    const auto points = cvSelectionPipeline::FIELD_ASSOCIATION_POINTS;
    const auto cells = cvSelectionPipeline::FIELD_ASSOCIATION_CELLS;
    EXPECT_EQ(50u, pipeline.getPointPickingRadius());

    // Pixel (50, 50) is equidistant from the four lower-left grid points, which
    // rasterize at 25 / 75; no point covers it directly.
    int emptyClick[] = {50, 50, 50, 50};
    pipeline.setPointPickingRadius(0);
    EXPECT_EQ(0u, pipeline.getPointPickingRadius());
    EXPECT_TRUE(RawIds(pipeline.executeRectangleSelection(
                                       emptyClick,
                                       cvSelectionPipeline::SURFACE_POINTS)
                               .GetPointer(),
                       points)
                        .isEmpty());

    pipeline.setPointPickingRadius(40);
    EXPECT_EQ(40u, pipeline.getPointPickingRadius());
    const auto recovered = RawIds(
            pipeline.executeRectangleSelection(
                            emptyClick, cvSelectionPipeline::SURFACE_POINTS)
                    .GetPointer(),
            points);
    EXPECT_EQ(1, recovered.size());
    EXPECT_TRUE(recovered.intersects(QSet<qint64>{0, 1, 4, 5}));

    // A drag rectangle is never widened by the radius, and the cell pass never
    // borrows it: both stay empty over the same gap.
    int emptyDrag[] = {45, 45, 55, 55};
    EXPECT_TRUE(RawIds(pipeline.executeRectangleSelection(
                                       emptyDrag,
                                       cvSelectionPipeline::SURFACE_POINTS)
                               .GetPointer(),
                       points)
                        .isEmpty());
    EXPECT_TRUE(RawIds(pipeline.executeRectangleSelection(
                                       emptyClick,
                                       cvSelectionPipeline::SURFACE_CELLS)
                               .GetPointer(),
                       cells)
                        .isEmpty());

    // A direct hit is returned unchanged: the radius must not pull in the
    // neighbours of an already resolved point.
    int exactClick[] = {25, 25, 25, 25};
    EXPECT_EQ((QSet<qint64>{0}),
              RawIds(pipeline.executeRectangleSelection(
                                     exactClick,
                                     cvSelectionPipeline::SURFACE_POINTS)
                             .GetPointer(),
                     points));
    pipeline.setPointPickingRadius(0);
    EXPECT_EQ((QSet<qint64>{0}),
              RawIds(pipeline.executeRectangleSelection(
                                     exactClick,
                                     cvSelectionPipeline::SURFACE_POINTS)
                             .GetPointer(),
                     points));
}

// Upstream TestPolygonSelection refines a hardware pick with a point-in-polygon
// test. The element's own association decides which position is projected: a
// point node uses the point, a cell node uses the cell centre. A vertex cloud
// hides the difference (one cell per point, same position), so this pins a
// two-triangle quad whose point and cell ID spaces differ.
TEST(SelectionParaViewAlignment, PolygonRefinementUsesTheNodesOwnAssociation) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    scene.window->Render();
    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);
    const auto points = cvSelectionPipeline::FIELD_ASSOCIATION_POINTS;
    const auto cells = cvSelectionPipeline::FIELD_ASSOCIATION_CELLS;

    // Vertices land on pixels (50,50) (150,50) (150,150) (50,150); both cell
    // centres land on (100,100).
    vtkNew<vtkPoints> corners;
    corners->InsertNextPoint(-0.5, -0.5, 0.0);
    corners->InsertNextPoint(0.5, -0.5, 0.0);
    corners->InsertNextPoint(0.5, 0.5, 0.0);
    corners->InsertNextPoint(-0.5, 0.5, 0.0);
    vtkNew<vtkCellArray> triangles;
    const vtkIdType lower[] = {0, 1, 2};
    const vtkIdType upper[] = {0, 2, 3};
    triangles->InsertNextCell(3, lower);
    triangles->InsertNextCell(3, upper);
    vtkNew<vtkPolyData> quad;
    quad->SetPoints(corners);
    quad->SetPolys(triangles);
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputData(quad);
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);

    auto lowerLeft = MakeScreenPolygon({0, 0, 90, 0, 90, 90, 0, 90});
    auto full = MakeScreenPolygon({0, 0, 199, 0, 199, 199, 0, 199});
    auto centre = MakeScreenPolygon({95, 95, 105, 95, 105, 105, 95, 105});

    vtkNew<vtkSelection> pointPick;
    pointPick->AddNode(
            MakeIdNode({0, 1, 2, 3}, vtkSelectionNode::POINT, actor));
    EXPECT_EQ((QSet<qint64>{0}),
              RawIds(pipeline.refinePolygonSelection(
                                     pointPick, lowerLeft,
                                     lowerLeft->GetNumberOfTuples())
                             .GetPointer(),
                     points));
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 3}),
              RawIds(pipeline.refinePolygonSelection(pointPick, full,
                                                     full->GetNumberOfTuples())
                             .GetPointer(),
                     points));

    vtkNew<vtkSelection> cellPick;
    cellPick->AddNode(MakeIdNode({0, 1}, vtkSelectionNode::CELL, actor));
    EXPECT_EQ(
            (QSet<qint64>{0, 1}),
            RawIds(pipeline.refinePolygonSelection(cellPick, centre,
                                                   centre->GetNumberOfTuples())
                           .GetPointer(),
                   cells));
    EXPECT_TRUE(RawIds(pipeline.refinePolygonSelection(
                                       cellPick, lowerLeft,
                                       lowerLeft->GetNumberOfTuples())
                               .GetPointer(),
                       cells)
                        .isEmpty());

    // Out-of-range IDs are dropped, a degenerate polygon yields no result, and
    // a node without PROP identity is passed through untouched.
    vtkNew<vtkSelection> outOfRange;
    outOfRange->AddNode(MakeIdNode({0, 99}, vtkSelectionNode::POINT, actor));
    EXPECT_EQ((QSet<qint64>{0}),
              RawIds(pipeline.refinePolygonSelection(outOfRange, full,
                                                     full->GetNumberOfTuples())
                             .GetPointer(),
                     points));
    EXPECT_EQ(nullptr, pipeline.refinePolygonSelection(pointPick, lowerLeft, 2)
                               .GetPointer());
    vtkNew<vtkSelection> anonymous;
    anonymous->AddNode(
            MakeIdNode({0, 1, 2, 3}, vtkSelectionNode::POINT, nullptr));
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 3}),
              RawIds(pipeline.refinePolygonSelection(
                                     anonymous, lowerLeft,
                                     lowerLeft->GetNumberOfTuples())
                             .GetPointer(),
                     points));
}
