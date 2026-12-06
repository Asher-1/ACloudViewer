// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Selection source resolution, cache, interaction mode and consumer lifetime.
///
/// Upstream layout mirrored here:
///   ParaView vtkPVRenderView selection cache / interaction mode
///   ParaView vtkPVRenderView::GetSelectionSource
///   VTK/Rendering/Core/Testing/Cxx/TestPickingManager.cxx (lifetime contract)
///
/// Owner: Tools/SelectionTools/cvSelectionPipeline + cvViewSelectionManager.

#include "SelectionTestSupport.h"

using namespace cvSelectionTest;

TEST(SelectionPipelineRegression, PublishesCompleteIdentityAwareSelection) {
    auto* manager = cvViewSelectionManager::instance();
    manager->clearSelection();
    vtkNew<vtkActor> a, b;
    auto pa = MakeSingleVertexPolyData(0);
    auto pb = MakeSingleVertexPolyData(1);
    QVector<cvSelectionData> published;
    auto connection = QObject::connect(
            manager,
            QOverload<const cvSelectionData&>::of(
                    &cvViewSelectionManager::selectionChanged),
            [&](const cvSelectionData& value) {
                published.append(value);
                EXPECT_EQ(value.actorCount(),
                          manager->currentSelection().actorCount());
            });
    manager->setCurrentSelection(QualifiedSelection(a, pa, "source-a", 17));
    manager->setCurrentSelection(QualifiedSelection(b, pb, "source-b", 17));
    QObject::disconnect(connection);
    ASSERT_EQ(2, published.size());
    ASSERT_EQ(1, published[0].actorCount());
    EXPECT_EQ(a.GetPointer(), published[0].primaryActor());
    EXPECT_EQ(QString("source-a"), published[0].actorInfo().sourceId);
    EXPECT_EQ((QVector<qint64>{17}), published[0].actorInfo().sourceIds);
    EXPECT_EQ(b.GetPointer(), published[1].primaryActor());
    EXPECT_EQ(QString("source-b"), published[1].actorInfo().sourceId);
    manager->clearCurrentSelection();
    EXPECT_TRUE(manager->currentSelection().isEmpty());
    EXPECT_EQ(nullptr, manager->getSourceObject());
}

TEST(SelectionPipelineRegression, ResolvesSourceIdsInEachViewsRepresentation) {
    vtkNew<vtkRenderer> ra, rb;
    vtkNew<vtkRenderWindow> wa, wb;
    wa->AddRenderer(ra);
    wb->AddRenderer(rb);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> sa, sb;
    Visualization::VtkVis va(ra, wa, sa), vb(rb, wb, sb);
    auto ga = MakeSelectionActor(2, 0);
    auto gb = MakeSelectionActor(2, 2);
    auto* pa = vtkPolyData::SafeDownCast(ga->GetMapper()->GetInput());
    auto* pb = vtkPolyData::SafeDownCast(gb->GetMapper()->GetInput());
    auto originals = [](vtkPolyData* poly, const QVector<qint64>& values) {
        vtkNew<vtkIdTypeArray> ids;
        ids->SetName("vtkOriginalPointIds");
        for (auto value : values) ids->InsertNextValue(value);
        poly->GetPointData()->AddArray(ids);
    };
    originals(pa, {11, 22, 33});
    originals(pb, {33, 22, 11});
    ASSERT_TRUE(va.addPointCloud(pa, "shared-source"));
    ASSERT_TRUE(vb.addPointCloud(pb, "shared-source"));
    auto* a = va.getActorById("shared-source");
    auto* b = vb.getActorById("shared-source");
    a->SetPosition(-9, -8, -7);
    b->SetPosition(4, 5, 6);
    b->SetScale(2, 3, 4);
    auto selected = QualifiedSelection(a, pa, "shared-source", 11);
    const auto resolved =
            cvSelectionPipeline::resolveSelectionForView(selected, &vb);
    ASSERT_EQ(1, resolved.actorCount());
    EXPECT_EQ(b, resolved.primaryActor());
    EXPECT_EQ((QSet<qint64>{2}), LocalIds(resolved, b, pb, 0));
    auto overlay =
            cvSelectionHighlighter::renderSelectionForView(&vb, selected);
    ASSERT_NE(nullptr, overlay.GetPointer());
    ASSERT_EQ(1, overlay->GetNumberOfPoints());
    double local[4] = {0, 0, 0, 1}, expected[4], actual[3];
    pb->GetPoint(2, local);
    b->GetMatrix()->MultiplyPoint(local, expected);
    overlay->GetPoint(0, actual);
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(expected[axis], actual[axis], 1e-6);

    // Faces obey the same source-qualified/world-transform contract.
    for (auto* poly : {pa, pb}) {
        vtkNew<vtkIdTypeArray> cellIds;
        cellIds->SetName("vtkOriginalCellIds");
        cellIds->InsertNextValue(99);
        poly->GetCellData()->AddArray(cellIds);
    }
    auto faces = MakeSelection({99}, cvSelectionData::CELLS, a, pa, 0, {0});
    auto faceInfo = faces.actorInfo();
    faceInfo.sourceId = "shared-source";
    faceInfo.sourceIds = {99};
    faces.clearActorInfo();
    faces.addActorInfo(faceInfo);
    const auto resolvedFaces =
            cvSelectionPipeline::resolveSelectionForView(faces, &vb);
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(resolvedFaces, b, pb, 0));
    auto faceOverlay =
            cvSelectionHighlighter::renderSelectionForView(&vb, faces);
    ASSERT_NE(nullptr, faceOverlay.GetPointer());
    EXPECT_EQ(1, faceOverlay->GetNumberOfCells());
    EXPECT_EQ(3, faceOverlay->GetNumberOfPoints());
    double expectedBounds[6], actualBounds[6];
    b->GetBounds(expectedBounds);
    faceOverlay->GetBounds(actualBounds);
    for (int bound = 0; bound < 6; ++bound)
        EXPECT_NEAR(expectedBounds[bound], actualBounds[bound], 1e-6);

    // HOVER uses a separate overlay and clearing it cannot erase SELECTED.
    auto* selectedActor = vb.getActorById("__highlight_selected_overlay__");
    ASSERT_NE(nullptr, selectedActor);
    auto hovered = QualifiedSelection(a, pa, "shared-source", 22, 1);
    ASSERT_EQ(1, b->GetVisibility());
    ASSERT_EQ(1, b->GetPickable());
    ASSERT_TRUE(rb->HasViewProp(b));
    auto* mapping = pb->GetPointData()->GetArray("vtkOriginalPointIds");
    ASSERT_NE(nullptr, mapping);
    ASSERT_EQ(22, mapping->GetComponent(1, 0));
    const auto resolvedHover =
            cvSelectionPipeline::resolveSelectionForView(hovered, &vb);
    ASSERT_EQ(1, resolvedHover.actorCount());
    EXPECT_EQ((QSet<qint64>{1}), LocalIds(resolvedHover, b, pb, 0));
    ASSERT_NE(nullptr, cvSelectionHighlighter::renderSelectionForView(
                               &vb, hovered, cvSelectionHighlighter::HOVER)
                               .GetPointer());
    EXPECT_EQ(selectedActor, vb.getActorById("__highlight_selected_overlay__"));
    EXPECT_NE(nullptr, vb.getActorById("__highlight_hover_overlay__"));
    auto foreign = QualifiedSelection(a, pa, "absent-source", 11);
    EXPECT_TRUE(cvSelectionPipeline::resolveSelectionForView(foreign, &vb)
                        .isEmpty());
    EXPECT_EQ(nullptr, cvSelectionHighlighter::renderSelectionForView(
                               &vb, foreign, cvSelectionHighlighter::HOVER)
                               .GetPointer());
    EXPECT_EQ(selectedActor, vb.getActorById("__highlight_selected_overlay__"));

    b->VisibilityOff();
    EXPECT_TRUE(cvSelectionPipeline::resolveSelectionForView(selected, &vb)
                        .isEmpty());
    b->VisibilityOn();
    ASSERT_TRUE(vb.removePointCloud("shared-source"));
    EXPECT_TRUE(cvSelectionPipeline::resolveSelectionForView(selected, &vb)
                        .isEmpty());
    // Source-space state survives actor rebuild and a different render order.
    auto rebuilt = MakeSelectionActor(2, 9);
    auto* rebuiltPoly =
            vtkPolyData::SafeDownCast(rebuilt->GetMapper()->GetInput());
    originals(rebuiltPoly, {22, 11, 33});
    ASSERT_TRUE(vb.addPointCloud(rebuiltPoly, "shared-source"));
    const auto rebound =
            cvSelectionPipeline::resolveSelectionForView(selected, &vb);
    ASSERT_EQ(1, rebound.actorCount());
    EXPECT_EQ((QSet<qint64>{1}),
              LocalIds(rebound, vb.getActorById("shared-source"), rebuiltPoly,
                       0));
    EXPECT_EQ((QVector<qint64>{11}), rebound.actorInfo().sourceIds);
}

TEST(SelectionPipelineRegression, ExpiredLegacyActorsFailClosed) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    cvSelectionData legacy;
    {
        auto actor = MakeSelectionActor(2, 0);
        auto* poly = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
        legacy = MakeSelection({0}, cvSelectionData::POINTS, actor, poly, 0,
                               {0});
        renderer->AddActor(actor);
        EXPECT_FALSE(cvSelectionPipeline::resolveSelectionForView(legacy, &vis)
                             .isEmpty());
        renderer->RemoveActor(actor);
    }
    EXPECT_EQ(nullptr, legacy.primaryActor());
    EXPECT_EQ(nullptr, legacy.primaryPolyData());
    EXPECT_TRUE(cvSelectionPipeline::resolveSelectionForView(legacy, &vis)
                        .isEmpty());
    EXPECT_EQ(
            nullptr,
            cvSelectionHighlighter::buildSelectionOverlay(legacy).GetPointer());
}

TEST(SelectionPipelineRegression, ClosingViewUnbindsAllSelectionConsumers) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    auto* manager = cvViewSelectionManager::instance();
    manager->clearSelection();
    manager->setVisualizer(&vis);
    EXPECT_EQ(&vis, manager->getHighlighter()->getVisualizer());
    manager->setVisualizer(nullptr);
    EXPECT_EQ(nullptr, manager->getVisualizer());
    EXPECT_EQ(nullptr, manager->getHighlighter()->getVisualizer());
    int region[] = {0, 0, 10, 10};
    EXPECT_EQ(nullptr,
              manager->getPipeline()
                      ->executeRectangleSelection(
                              region, cvSelectionPipeline::SURFACE_POINTS)
                      .GetPointer());
}

TEST(SelectionPipelineRegression, RemovedSourceIsNotDereferenced) {
    ccHObject root("source-lifetime-test");
    struct RestoreRoot {
        ccHObject* previous = ecvViewManager::instance().globalDBRoot();
        ~RestoreRoot() { ecvViewManager::instance().setGlobalDBRoot(previous); }
    } restore;
    ecvViewManager::instance().setGlobalDBRoot(&root);
    auto* source = new ccPointCloud("removed-source");
    root.addChild(source, ccHObject::DP_NONE);
    cvSelectionData selected(QVector<qint64>{0}, cvSelectionData::POINTS);
    cvActorSelectionInfo info;
    info.sourceId = source->getViewId();
    info.sourceIds = {0};
    selected.addActorInfo(info);
    auto* manager = cvViewSelectionManager::instance();
    manager->clearSelection();
    manager->setSourceObject(source);
    manager->setCurrentSelection(selected);
    EXPECT_EQ(source, manager->getSourcePointCloud());
    root.detachChild(source);
    delete source;
    EXPECT_FALSE(manager->isSourceObjectValid());
    EXPECT_EQ(nullptr, manager->getSourceObject());
    manager->clearCurrentSelection();
}

// Upstream vtkPVRenderView caches the selection per (area, type) and reports
// hit/miss statistics. The transferable contract: caching is opt-in, the key
// covers the selection type, both cache directions hand out copies, and the
// statistics outlive a cache flush.
TEST(SelectionParaViewAlignment, SelectionCacheIsKeyedByRegionAndType) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    ASSERT_NE(nullptr, scene.addGrid("cache-grid", 0.0));
    scene.window->Render();

    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);
    const auto points = cvSelectionPipeline::FIELD_ASSOCIATION_POINTS;
    const auto cells = cvSelectionPipeline::FIELD_ASSOCIATION_CELLS;
    const QSet<qint64> quadrantIds{0, 1, 4, 5};
    int quadrant[] = {0, 0, 99, 99};
    int whole[] = {0, 0, 199, 199};

    // A fresh pipeline re-picks every request and accounts for nothing.
    auto uncached = pipeline.executeRectangleSelection(
            quadrant, cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(quadrantIds, RawIds(uncached.GetPointer(), points));
    EXPECT_EQ(0, pipeline.getCacheSize());
    EXPECT_EQ(0, pipeline.getCacheHits());
    EXPECT_EQ(0, pipeline.getCacheMisses());

    pipeline.setEnableCaching(true);
    auto miss = pipeline.executeRectangleSelection(
            quadrant, cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(quadrantIds, RawIds(miss.GetPointer(), points));
    EXPECT_EQ(1, pipeline.getCacheSize());
    EXPECT_EQ(0, pipeline.getCacheHits());
    EXPECT_EQ(1, pipeline.getCacheMisses());

    auto hit = pipeline.executeRectangleSelection(
            quadrant, cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(quadrantIds, RawIds(hit.GetPointer(), points));
    EXPECT_EQ(1, pipeline.getCacheSize());
    EXPECT_EQ(1, pipeline.getCacheHits());
    EXPECT_EQ(1, pipeline.getCacheMisses());

    // The type is part of the key, so the cell pass over the same rectangle is
    // its own entry instead of a stale point hit.
    auto cellPass = pipeline.executeRectangleSelection(
            quadrant, cvSelectionPipeline::SURFACE_CELLS);
    EXPECT_EQ(quadrantIds, RawIds(cellPass.GetPointer(), cells));
    EXPECT_EQ(2, pipeline.getCacheSize());
    EXPECT_EQ(1, pipeline.getCacheHits());
    EXPECT_EQ(2, pipeline.getCacheMisses());

    auto all = pipeline.executeRectangleSelection(
            whole, cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(16, RawIds(all.GetPointer(), points).size());
    EXPECT_EQ(3, pipeline.getCacheSize());
    EXPECT_EQ(3, pipeline.getCacheMisses());

    // Both directions hand out copies: editing a result must not edit the
    // stored entry, whether it was just captured or served from the cache.
    miss->RemoveAllNodes();
    auto afterEdit = pipeline.executeRectangleSelection(
            quadrant, cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(quadrantIds, RawIds(afterEdit.GetPointer(), points));
    EXPECT_EQ(2, pipeline.getCacheHits());

    // Flushing drops entries but keeps the lifetime statistics.
    pipeline.clearCache();
    EXPECT_EQ(0, pipeline.getCacheSize());
    EXPECT_EQ(2, pipeline.getCacheHits());
    EXPECT_EQ(3, pipeline.getCacheMisses());
    pipeline.executeRectangleSelection(quadrant,
                                       cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(1, pipeline.getCacheSize());
    EXPECT_EQ(4, pipeline.getCacheMisses());

    // Turning caching off empties the cache and stops accounting entirely.
    pipeline.setEnableCaching(false);
    EXPECT_EQ(0, pipeline.getCacheSize());
    pipeline.executeRectangleSelection(quadrant,
                                       cvSelectionPipeline::SURFACE_POINTS);
    pipeline.executeRectangleSelection(whole,
                                       cvSelectionPipeline::SURFACE_POINTS);
    EXPECT_EQ(0, pipeline.getCacheSize());
    EXPECT_EQ(2, pipeline.getCacheHits());
    EXPECT_EQ(4, pipeline.getCacheMisses());
}

// Upstream INTERACTION_MODE_SELECTION keeps viewport-sized buffers alive for
// the duration of a selection gesture; InvalidateCachedSelection drops every
// stale artefact when the scene changes. Neither may corrupt the next pick.
TEST(SelectionParaViewAlignment, SelectionModeAndInvalidationReleaseBuffers) {
#if defined(__linux__)
    if (!std::getenv("DISPLAY")) GTEST_SKIP() << "Use xvfb-run";
#endif
    VertexGridScene scene;
    ASSERT_NE(nullptr, scene.addGrid("mode-grid", 0.0));
    scene.window->Render();

    cvSelectionPipeline pipeline;
    pipeline.setVisualizer(&scene.vis);
    const auto points = cvSelectionPipeline::FIELD_ASSOCIATION_POINTS;
    const QSet<qint64> expected{0, 1, 4, 5};
    int quadrant[] = {0, 0, 99, 99};

    EXPECT_FALSE(pipeline.isInSelectionMode());
    EXPECT_FALSE(pipeline.hasCachedBuffers());
    EXPECT_FALSE(pipeline.isInvalidating());
    EXPECT_EQ(nullptr, pipeline.getLastSelection().GetPointer());

    pipeline.enterSelectionMode();
    pipeline.enterSelectionMode();  // idempotent
    EXPECT_TRUE(pipeline.isInSelectionMode());
    EXPECT_EQ(expected,
              RawIds(pipeline.executeRectangleSelection(
                                     quadrant,
                                     cvSelectionPipeline::SURFACE_POINTS)
                             .GetPointer(),
                     points));
    EXPECT_TRUE(pipeline.hasCachedBuffers());
    EXPECT_NE(nullptr, pipeline.getLastSelection().GetPointer());

    // Leaving the mode releases the pixel buffers but keeps prop identity, so
    // the next query recaptures and still resolves the same elements.
    pipeline.exitSelectionMode();
    pipeline.exitSelectionMode();  // idempotent
    EXPECT_FALSE(pipeline.isInSelectionMode());
    EXPECT_FALSE(pipeline.hasCachedBuffers());
    EXPECT_EQ(expected,
              RawIds(pipeline.executeRectangleSelection(
                                     quadrant,
                                     cvSelectionPipeline::SURFACE_POINTS)
                             .GetPointer(),
                     points));

    pipeline.setEnableCaching(true);
    pipeline.enterSelectionMode();
    pipeline.executeRectangleSelection(quadrant,
                                       cvSelectionPipeline::SURFACE_POINTS);
    ASSERT_EQ(1, pipeline.getCacheSize());
    ASSERT_TRUE(pipeline.hasCachedBuffers());

    pipeline.invalidateCachedSelection();
    EXPECT_FALSE(pipeline.isInvalidating());
    EXPECT_EQ(0, pipeline.getCacheSize());
    EXPECT_EQ(nullptr, pipeline.getLastSelection().GetPointer());
    EXPECT_FALSE(pipeline.hasCachedBuffers());
    // Invalidation is not an exit: the gesture stays in selection mode.
    EXPECT_TRUE(pipeline.isInSelectionMode());
    EXPECT_EQ(expected,
              RawIds(pipeline.executeRectangleSelection(
                                     quadrant,
                                     cvSelectionPipeline::SURFACE_POINTS)
                             .GetPointer(),
                     points));
    EXPECT_EQ(1, pipeline.getCacheSize());
}

// Upstream vtkSelection::Union / vtkPVRenderView::GetSelectionSource resolve a
// selection node by node: IDs merge only within the requested association, and
// the producing dataset comes from the node's PROP. A node that cannot be
// resolved contributes nothing instead of poisoning the merged result.
TEST(SelectionParaViewAlignment, SelectionAccessorsResolvePropsAndMergeNodes) {
    const auto points = cvSelectionPipeline::FIELD_ASSOCIATION_POINTS;
    const auto cells = cvSelectionPipeline::FIELD_ASSOCIATION_CELLS;
    EXPECT_EQ(nullptr, cvSelectionPipeline::extractSelectionIds(nullptr, points)
                               .GetPointer());
    EXPECT_TRUE(
            cvSelectionPipeline::extractDataFromSelection(nullptr).isEmpty());
    EXPECT_EQ(nullptr,
              cvSelectionPipeline::getPrimaryDataFromSelection(nullptr));
    vtkNew<vtkSelection> empty;
    EXPECT_EQ(nullptr, cvSelectionPipeline::extractSelectionIds(empty, points)
                               .GetPointer());

    auto smallActor = MakeSelectionActor(2, 0.0);
    auto* smallPoly =
            vtkPolyData::SafeDownCast(smallActor->GetMapper()->GetInput());
    auto bigPoly = MakeTriangleGrid(2, 2);  // 9 points + 8 cells
    vtkNew<vtkPolyDataMapper> bigMapper;
    bigMapper->SetInputData(bigPoly);
    auto bigActor = vtkSmartPointer<vtkActor>::New();
    bigActor->SetMapper(bigMapper);

    vtkNew<vtkSelection> selection;
    selection->AddNode(MakeIdNode({1, 2}, vtkSelectionNode::POINT, smallActor));
    selection->AddNode(MakeIdNode({0}, vtkSelectionNode::POINT, bigActor));
    selection->AddNode(MakeIdNode({7}, vtkSelectionNode::CELL, smallActor));
    EXPECT_EQ((QSet<qint64>{0, 1, 2}), RawIds(selection, points));
    EXPECT_EQ((QSet<qint64>{7}), RawIds(selection, cells));

    // A selection list that is not an ID array carries no element identities.
    vtkNew<vtkSelection> mixed;
    mixed->AddNode(MakeIdNode({4}, vtkSelectionNode::POINT, nullptr));
    vtkNew<vtkDoubleArray> notIds;
    notIds->InsertNextValue(9.0);
    auto fractional = vtkSmartPointer<vtkSelectionNode>::New();
    fractional->SetContentType(vtkSelectionNode::INDICES);
    fractional->SetFieldType(vtkSelectionNode::POINT);
    fractional->SetSelectionList(notIds);
    mixed->AddNode(fractional);
    EXPECT_EQ((QSet<qint64>{4}), RawIds(mixed, points));

    // A lone node of another field type is read as the requested association;
    // the association filter only discriminates between competing nodes.
    vtkNew<vtkSelection> rowOnly;
    rowOnly->AddNode(MakeIdNode({3, 8}, vtkSelectionNode::ROW, nullptr));
    EXPECT_EQ((QSet<qint64>{3, 8}), RawIds(rowOnly, points));
    EXPECT_EQ((QSet<qint64>{3, 8}), RawIds(rowOnly, cells));

    // Only nodes whose PROP is an actor with mapper input yield a dataset.
    vtkNew<vtkSelection> props;
    props->AddNode(MakeIdNode({0}, vtkSelectionNode::POINT, smallActor));
    props->AddNode(MakeIdNode({1}, vtkSelectionNode::POINT, nullptr));
    auto mapperless = vtkSmartPointer<vtkActor>::New();
    props->AddNode(MakeIdNode({2}, vtkSelectionNode::POINT, mapperless));
    props->AddNode(MakeIdNode({3}, vtkSelectionNode::POINT, bigActor));
    const auto dataMap = cvSelectionPipeline::extractDataFromSelection(props);
    EXPECT_EQ(2, dataMap.size());
    EXPECT_EQ(smallPoly, dataMap.value(smallActor));
    EXPECT_EQ(bigPoly.GetPointer(), dataMap.value(bigActor));
    EXPECT_EQ(bigPoly.GetPointer(),
              cvSelectionPipeline::getPrimaryDataFromSelection(props));
}

namespace {

// A vertex cloud whose display vertices carry vtkOriginalPointIds, like the
// normal-splitting display pipeline produces for a real source dataset. An
// empty mapping models a representation rebuilt without that array.
vtkSmartPointer<vtkPolyData> MakeSplitVertexCloud(
        int pointCount, const QVector<qint64>& originals = {}) {
    vtkNew<vtkPoints> points;
    vtkNew<vtkCellArray> verts;
    for (vtkIdType i = 0; i < pointCount; ++i) {
        points->InsertNextPoint(i, 0.0, 0.0);
        verts->InsertNextCell(1, &i);
    }
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetVerts(verts);
    if (!originals.isEmpty()) {
        vtkNew<vtkIdTypeArray> ids;
        ids->SetName("vtkOriginalPointIds");
        for (auto id : originals) ids->InsertNextValue(id);
        poly->GetPointData()->AddArray(ids);
    }
    return poly;
}

}  // namespace

// Reported: after Find Data selects a subset, ticking Invert selection
// highlights the WHOLE cloud. The Find Data commit carries local display IDs
// in selectedIds and source IDs in sourceIds; the complement must be taken
// against that seed, never against an empty set.
TEST(SelectionPipelineRegression, InvertAfterFindDataComplementsTheSeed) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->SetOffScreenRendering(1);
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    auto poly = MakeSplitVertexCloud(6, {0, 0, 1, 1, 2, 2});
    ASSERT_TRUE(vis.addPointCloud(poly, "find-data-source"));
    auto* actor = vis.getActorById("find-data-source");
    ASSERT_NE(nullptr, actor);

    // Find Data commit shape: the query hit source point 1, displayed as
    // vertices {2, 3}; top-level IDs address the source.
    cvActorSelectionInfo info;
    info.actor = actor;
    info.polyData = poly;
    info.sourceId = "find-data-source";
    info.selectedIds = {2, 3};
    info.sourceIds = {1};
    cvSelectionData qualified(QVector<qint64>{1}, cvSelectionData::POINTS);
    qualified.addActorInfo(info);

    auto* manager = cvViewSelectionManager::instance();
    manager->clearSelection();
    manager->setCurrentSelection(qualified);
    manager->setSelectionInsideOut(true);
    const auto resolved = cvSelectionPipeline::resolveSelectionForView(
            manager->currentSelection(), &vis);
    EXPECT_EQ((QSet<qint64>{0, 1, 4, 5}), LocalIds(resolved, actor, poly, 0));
    EXPECT_EQ((QVector<qint64>{0, 2}), resolved.actorInfo().sourceIds);
    manager->clearSelection();
}

// A seed that cannot be mapped into the current representation (rebuilt
// geometry without vtkOriginalPointIds, source IDs outside the local domain)
// must fail closed. Inverting a lost seed into the whole domain turns every
// such refresh into a silent select-all.
TEST(SelectionPipelineRegression, InvertWithLostSeedFailsClosed) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->SetOffScreenRendering(1);
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    auto poly = MakeSplitVertexCloud(3, {10, 20, 30});
    ASSERT_TRUE(vis.addPointCloud(poly, "rebuilt-source"));
    auto* actor = vis.getActorById("rebuilt-source");
    ASSERT_NE(nullptr, actor);

    // Cross-view record: only source IDs survive, local IDs must be remapped.
    cvActorSelectionInfo info;
    info.actor = actor;
    info.polyData = poly;
    info.sourceId = "rebuilt-source";
    info.sourceIds = {20};
    cvSelectionData qualified(QVector<qint64>{20}, cvSelectionData::POINTS);
    qualified.addActorInfo(info);
    qualified.setInsideOut(true);
    const auto sane =
            cvSelectionPipeline::resolveSelectionForView(qualified, &vis);
    EXPECT_EQ((QSet<qint64>{0, 2}), LocalIds(sane, actor, poly, 0));

    // The representation is rebuilt without the original-ID mapping.
    ASSERT_TRUE(vis.removePointCloud("rebuilt-source"));
    vis.removeSourceObject("rebuilt-source");
    auto rebuilt = MakeSplitVertexCloud(3);
    ASSERT_TRUE(vis.addPointCloud(rebuilt, "rebuilt-source"));
    auto* rebuiltActor = vis.getActorById("rebuilt-source");
    ASSERT_NE(nullptr, rebuiltActor);
    const auto resolved =
            cvSelectionPipeline::resolveSelectionForView(qualified, &vis);
    EXPECT_TRUE(resolved.isEmpty())
            << "a lost seed must not invert into the whole domain";
}
