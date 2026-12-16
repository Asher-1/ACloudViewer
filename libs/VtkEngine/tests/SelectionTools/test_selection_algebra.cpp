// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Selection set algebra, extraction and marked-element expansion.
///
/// Upstream layout mirrored here (one topic per file, per-module CMake entry):
///   VTK/Common/DataModel/Testing/Cxx/TestSelectionSubtract.cxx
///   VTK/Filters/Core/Testing/Cxx/TestAppendSelection.cxx
///   VTK/Filters/Extraction/Testing/Cxx/TestExtractSelection.cxx
///   VTK/Filters/Extraction/Testing/Cxx/TestExpandMarkedElements.cxx
///   ParaView/Remoting/Application/Testing/Python/PythonSelection.py
///
/// Owner: Tools/SelectionTools/cvSelectionAlgebra + cvSelectionPipeline set
/// operations. No renderer is involved: every case is decided by ID sets.

#include "SelectionTestSupport.h"

using namespace cvSelectionTest;

TEST(SelectionPipelineRegression, MergesActorLocalIdsForPointsAndCells) {
    vtkNew<vtkActor> actor;
    vtkSmartPointer<vtkPolyData> poly = MakeSingleVertexPolyData(0.0);

    const cvSelectionData pointFirst =
            MakeSelection({100}, cvSelectionData::POINTS, actor, poly, 0, {5});
    const cvSelectionData pointSecond =
            MakeSelection({200}, cvSelectionData::POINTS, actor, poly, 0, {9});
    const cvSelectionData added = cvSelectionPipeline::combineSelections(
            pointFirst, pointSecond, cvSelectionPipeline::OPERATION_ADDITION);
    EXPECT_EQ((QSet<qint64>{5, 9}), LocalIds(added, actor, poly, 0));

    const cvSelectionData cellFirst =
            MakeSelection({30}, cvSelectionData::CELLS, actor, poly, 0, {3});
    const cvSelectionData cellSecond =
            MakeSelection({80}, cvSelectionData::CELLS, actor, poly, 0, {8});
    const cvSelectionData cellsAdded = cvSelectionPipeline::combineSelections(
            cellFirst, cellSecond, cvSelectionPipeline::OPERATION_ADDITION);
    EXPECT_EQ((QSet<qint64>{3, 8}), LocalIds(cellsAdded, actor, poly, 0));
}

TEST(SelectionPipelineRegression, PreservesActorBlockBoundariesAndModifiers) {
    vtkNew<vtkActor> actor;
    vtkNew<vtkActor> otherActor;
    vtkSmartPointer<vtkPolyData> firstPoly = MakeSingleVertexPolyData(0.0);
    vtkSmartPointer<vtkPolyData> secondPoly = MakeSingleVertexPolyData(1.0);

    const cvSelectionData first = MakeSelection({5, 9}, cvSelectionData::POINTS,
                                                actor, firstPoly, 0, {5, 9});
    const cvSelectionData sameBlock = MakeSelection(
            {9, 11}, cvSelectionData::POINTS, actor, firstPoly, 0, {9, 11});
    const cvSelectionData toggled = cvSelectionPipeline::combineSelections(
            first, sameBlock, cvSelectionPipeline::OPERATION_TOGGLE);
    EXPECT_EQ((QSet<qint64>{5, 11}), LocalIds(toggled, actor, firstPoly, 0));

    const cvSelectionData otherBlock = MakeSelection(
            {22}, cvSelectionData::POINTS, actor, secondPoly, 1, {2});
    const cvSelectionData otherActorSelection = MakeSelection(
            {33}, cvSelectionData::POINTS, otherActor, secondPoly, 0, {7});
    const cvSelectionData withDistinctScopes =
            cvSelectionPipeline::combineSelections(
                    cvSelectionPipeline::combineSelections(
                            first, otherBlock,
                            cvSelectionPipeline::OPERATION_ADDITION),
                    otherActorSelection,
                    cvSelectionPipeline::OPERATION_ADDITION);
    EXPECT_EQ((QSet<qint64>{5, 9}),
              LocalIds(withDistinctScopes, actor, firstPoly, 0));
    EXPECT_EQ((QSet<qint64>{2}),
              LocalIds(withDistinctScopes, actor, secondPoly, 1));
    EXPECT_EQ((QSet<qint64>{7}),
              LocalIds(withDistinctScopes, otherActor, secondPoly, 0));

    const cvSelectionData subtracted = cvSelectionPipeline::combineSelections(
            first,
            MakeSelection({9}, cvSelectionData::POINTS, actor, firstPoly, 0,
                          {9}),
            cvSelectionPipeline::OPERATION_SUBTRACTION);
    EXPECT_EQ((QSet<qint64>{5}), LocalIds(subtracted, actor, firstPoly, 0));
}

// Source IDs, not integer equality or actor pointers, define global selection.
TEST(SelectionPipelineRegression, PrimarySourceIdsMatchTheirActor) {
    vtkNew<vtkSelection> selection;
    vtkNew<vtkActor> actors[2];
    vtkNew<vtkPolyDataMapper> mappers[2];
    for (int i = 0; i < 2; ++i) {
        auto poly = MakeSingleVertexPolyData(i);
        vtkNew<vtkIdTypeArray> original;
        original->SetName("vtkOriginalPointIds");
        original->InsertNextValue(100 + i);
        poly->GetPointData()->AddArray(original);
        mappers[i]->SetInputData(poly);
        actors[i]->SetMapper(mappers[i]);
        vtkNew<vtkSelectionNode> node;
        node->SetContentType(vtkSelectionNode::INDICES);
        node->SetFieldType(vtkSelectionNode::POINT);
        node->GetProperties()->Set(vtkSelectionNode::PROP(), actors[i]);
        vtkNew<vtkIdTypeArray> ids;
        ids->InsertNextValue(0);
        node->SetSelectionList(ids);
        selection->AddNode(node);
    }
    auto result = cvSelectionPipeline::convertToCvSelectionData(
            selection, cvSelectionPipeline::FIELD_ASSOCIATION_POINTS);
    ASSERT_EQ(2, result.actorCount());
    const qint64 expected =
            result.primaryActor() == actors[0].GetPointer() ? 100 : 101;
    ASSERT_FALSE(result.ids().isEmpty());
    EXPECT_EQ(expected, result.ids().front());
    EXPECT_EQ(result.ids(), result.actorInfo().sourceIds);
}

TEST(SelectionPipelineRegression, EqualIdsOnDifferentSourcesRemainIndependent) {
    vtkNew<vtkActor> a, b;
    auto pa = MakeSingleVertexPolyData(0);
    auto pb = MakeSingleVertexPolyData(1);
    auto first = QualifiedSelection(a, pa, "source-a", 7);
    auto second = QualifiedSelection(b, pb, "source-b", 7);
    auto subtracted = cvSelectionPipeline::combineSelections(
            first, second, cvSelectionPipeline::OPERATION_SUBTRACTION);
    EXPECT_FALSE(subtracted.isEmpty());
    EXPECT_EQ(a.GetPointer(), subtracted.primaryActor());
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(subtracted, a, pa, 0));
    auto toggled = cvSelectionPipeline::combineSelections(
            first, second, cvSelectionPipeline::OPERATION_TOGGLE);
    EXPECT_FALSE(toggled.isEmpty());
    EXPECT_EQ(2, toggled.actorCount());
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(toggled, a, pa, 0));
    EXPECT_EQ((QSet<qint64>{0}), LocalIds(toggled, b, pb, 0));
    // A second view of the SAME source is not a second object.
    auto sameSource = QualifiedSelection(b, pb, "source-a", 7);
    EXPECT_TRUE(
            cvSelectionPipeline::combineSelections(
                    first, sameSource, cvSelectionPipeline::OPERATION_TOGGLE)
                    .isEmpty());
}

TEST(SelectionPipelineRegression, InsideOutComplementsItsOwnProducerDomain) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);

    // Four points and four vertex cells, so POINT and CELL share one domain
    // size while staying distinct ID spaces.
    auto makeQuad = [](double z) {
        vtkNew<vtkPoints> points;
        for (int i = 0; i < 4; ++i) points->InsertNextPoint(i * 0.1, 0.0, z);
        vtkNew<vtkCellArray> verts;
        for (vtkIdType i = 0; i < 4; ++i) verts->InsertNextCell(1, &i);
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        poly->SetPoints(points);
        poly->SetVerts(verts);
        return poly;
    };
    auto pa = makeQuad(0.0);
    auto pb = makeQuad(1.0);
    auto originals = [](const char* name, const QVector<qint64>& values) {
        auto ids = vtkSmartPointer<vtkIdTypeArray>::New();
        ids->SetName(name);
        for (auto value : values) ids->InsertNextValue(value);
        return ids;
    };
    pa->GetPointData()->AddArray(
            originals("vtkOriginalPointIds", {100, 101, 102, 103}));
    pa->GetCellData()->AddArray(
            originals("vtkOriginalCellIds", {100, 101, 102, 103}));
    pb->GetPointData()->AddArray(
            originals("vtkOriginalPointIds", {203, 202, 201, 200}));
    pb->GetCellData()->AddArray(
            originals("vtkOriginalCellIds", {203, 202, 201, 200}));
    ASSERT_TRUE(vis.addPointCloud(pa, "producer-a"));
    ASSERT_TRUE(vis.addPointCloud(pb, "producer-b"));
    auto* a = vis.getActorById("producer-a");
    auto* b = vis.getActorById("producer-b");
    ASSERT_NE(nullptr, a);
    ASSERT_NE(nullptr, b);

    auto qualified = [&](const QVector<qint64>& sourceIds,
                         cvSelectionData::FieldAssociation assoc,
                         const QVector<qint64>& localIds) {
        auto selection = MakeSelection(sourceIds, assoc, a, pa, 0, localIds);
        auto info = selection.actorInfo();
        info.sourceId = "producer-a";
        info.sourceIds = sourceIds;
        selection.clearActorInfo();
        selection.addActorInfo(info);
        return selection;
    };

    for (auto assoc : {cvSelectionData::POINTS, cvSelectionData::CELLS}) {
        auto base = qualified({101}, assoc, {1});
        const auto forward =
                cvSelectionPipeline::resolveSelectionForView(base, &vis);
        const QSet<qint64> s = LocalIds(forward, a, pa, 0);
        ASSERT_EQ((QSet<qint64>{1}), s);

        base.setInsideOut(true);
        const auto inverted =
                cvSelectionPipeline::resolveSelectionForView(base, &vis);
        const QSet<qint64> notS = LocalIds(inverted, a, pa, 0);
        EXPECT_TRUE((s & notS).isEmpty());
        EXPECT_EQ(4, (s | notS).size());
        EXPECT_EQ((QSet<qint64>{0, 2, 3}), notS);
        EXPECT_EQ((QVector<qint64>{100, 102, 103}),
                  inverted.actorInfo().sourceIds);
        // Another producer is a different domain: it is not part of U.
        EXPECT_EQ(1, inverted.actorCount());
        EXPECT_TRUE(LocalIds(inverted, b, pb, 0).isEmpty());

        base.setInsideOut(false);
        EXPECT_EQ(s, LocalIds(cvSelectionPipeline::resolveSelectionForView(
                                      base, &vis),
                              a, pa, 0));

        // invert(empty) = U and invert(U) = empty inside the same domain.
        auto empty = qualified({}, assoc, {});
        empty.setInsideOut(true);
        EXPECT_EQ((QSet<qint64>{0, 1, 2, 3}),
                  LocalIds(cvSelectionPipeline::resolveSelectionForView(empty,
                                                                        &vis),
                           a, pa, 0));
        auto full = qualified({100, 101, 102, 103}, assoc, {0, 1, 2, 3});
        full.setInsideOut(true);
        EXPECT_TRUE(LocalIds(cvSelectionPipeline::resolveSelectionForView(full,
                                                                          &vis),
                             a, pa, 0)
                            .isEmpty());
    }

    // The toggle is authoritative but leaves the base condition untouched.
    auto* manager = cvViewSelectionManager::instance();
    manager->clearSelection();
    auto base = qualified({101}, cvSelectionData::POINTS, {1});
    manager->setCurrentSelection(base);
    const auto baseIds = manager->currentSelection().ids();
    manager->setSelectionInsideOut(true);
    EXPECT_TRUE(manager->currentSelection().insideOut());
    EXPECT_EQ(baseIds, manager->currentSelection().ids());
    manager->setSelectionInsideOut(false);
    EXPECT_FALSE(manager->currentSelection().insideOut());
    EXPECT_EQ(baseIds, manager->currentSelection().ids());
    manager->clearSelection();
}

TEST(SelectionPipelineRegression, InsideOutOperandsCombineAsTheirEffectiveSet) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);

    vtkNew<vtkPoints> points;
    for (int i = 0; i < 4; ++i) points->InsertNextPoint(i * 0.1, 0.0, 0.0);
    vtkNew<vtkCellArray> verts;
    for (vtkIdType i = 0; i < 4; ++i) verts->InsertNextCell(1, &i);
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetVerts(verts);
    auto originals = [](const char* name) {
        auto ids = vtkSmartPointer<vtkIdTypeArray>::New();
        ids->SetName(name);
        for (int i = 0; i < 4; ++i) ids->InsertNextValue(100 + i);
        return ids;
    };
    poly->GetPointData()->AddArray(originals("vtkOriginalPointIds"));
    poly->GetCellData()->AddArray(originals("vtkOriginalCellIds"));
    ASSERT_TRUE(vis.addPointCloud(poly, "producer-a"));
    auto* actor = vis.getActorById("producer-a");
    ASSERT_NE(nullptr, actor);

    auto qualified = [&](const QVector<qint64>& sourceIds,
                         cvSelectionData::FieldAssociation assoc,
                         const QVector<qint64>& localIds) {
        auto selection =
                MakeSelection(sourceIds, assoc, actor, poly, 0, localIds);
        auto info = selection.actorInfo();
        info.sourceId = "producer-a";
        info.sourceIds = sourceIds;
        selection.clearActorInfo();
        selection.addActorInfo(info);
        return selection;
    };

    // The modifier algebra must consume the same effective set the highlight,
    // spreadsheet and export show, for both associations.
    for (auto assoc : {cvSelectionData::POINTS, cvSelectionData::CELLS}) {
        auto inverted = qualified({101}, assoc, {1});
        inverted.setInsideOut(true);
        const auto incoming = qualified({103}, assoc, {3});
        const auto materialised =
                cvSelectionPipeline::resolveSelectionForView(inverted, &vis);
        ASSERT_EQ((QSet<qint64>{0, 2, 3}),
                  LocalIds(materialised, actor, poly, 0));

        const struct {
            cvSelectionPipeline::CombineOperation operation;
            QSet<qint64> expected;
        } cases[] = {{cvSelectionPipeline::OPERATION_ADDITION, {0, 2, 3}},
                     {cvSelectionPipeline::OPERATION_SUBTRACTION, {0, 2}},
                     {cvSelectionPipeline::OPERATION_TOGGLE, {0, 2}}};
        for (const auto& item : cases) {
            const auto combined = cvSelectionPipeline::combineSelections(
                    inverted, incoming, item.operation, &vis);
            EXPECT_FALSE(combined.insideOut());
            EXPECT_EQ(item.expected, LocalIds(combined, actor, poly, 0));
            EXPECT_EQ(LocalIds(cvSelectionPipeline::combineSelections(
                                       materialised, incoming, item.operation),
                               actor, poly, 0),
                      LocalIds(combined, actor, poly, 0));
        }
        // Combining reads the condition; it never rewrites it.
        EXPECT_TRUE(inverted.insideOut());
        EXPECT_EQ((QVector<qint64>{101}), inverted.ids());
    }
}

// Upstream TestSelectionSubtract: PEDIGREEIDS {1,2,3} - {3,1} == {2}.
TEST(SelectionParaViewAlignment, SubtractKeepsTheUpstreamPedigreeCase) {
    const auto a = IdSelection({1, 2, 3}, cvSelectionData::CELLS);
    const auto b = IdSelection({3, 1}, cvSelectionData::CELLS);

    const auto algebra = cvSelectionAlgebra::differenceOf(a, b);
    EXPECT_EQ(1, algebra.count());
    EXPECT_EQ((QSet<qint64>{2}), IdSet(algebra));
    EXPECT_EQ(cvSelectionData::CELLS, algebra.fieldAssociation());

    // The modifier path must agree with the algebra path element for element.
    const auto modifier = cvSelectionPipeline::combineSelections(
            a, b, cvSelectionPipeline::OPERATION_SUBTRACTION);
    EXPECT_EQ(IdSet(algebra), IdSet(modifier));

    EXPECT_EQ(IdSet(a), IdSet(cvSelectionAlgebra::differenceOf(
                                a, IdSelection({}, cvSelectionData::CELLS))));
    EXPECT_TRUE(cvSelectionAlgebra::differenceOf(a, a).isEmpty());
    EXPECT_TRUE(cvSelectionAlgebra::differenceOf(
                        IdSelection({}, cvSelectionData::CELLS), b)
                        .isEmpty());
    EXPECT_EQ((QSet<qint64>{1, 2, 3}),
              IdSet(cvSelectionAlgebra::differenceOf(
                      a, IdSelection({7, 8}, cvSelectionData::CELLS))));
}

// Upstream TestSelectionExpression validates a boolean expression per element
// over 1024 rows. The transferable core is the per-element truth table of the
// operators, so four operands whose masks enumerate all 16 combinations are
// checked against an independent std::set reference.
TEST(SelectionParaViewAlignment, BooleanOperatorsMatchPerElementTruthTable) {
    constexpr int kUniverse = 16;
    auto poly = MakeUniversePoly(kUniverse);
    std::vector<std::set<int>> operands(4);
    std::vector<cvSelectionData> selections;
    for (int k = 0; k < 4; ++k) {
        std::vector<qint64> ids;
        for (int i = 0; i < kUniverse; ++i) {
            if ((i >> k) & 1) {
                operands[k].insert(i);
                ids.push_back(i);
                ids.push_back(i);
            }
        }
        std::reverse(ids.begin(), ids.end());
        selections.push_back(IdSelection(ids, cvSelectionData::POINTS));
    }
    const auto& A = selections[0];
    const auto& B = selections[1];
    const auto& C = selections[2];
    const auto& D = selections[3];

    auto reference = [](const std::function<bool(int)>& predicate) {
        QSet<qint64> expected;
        for (int i = 0; i < kUniverse; ++i) {
            if (predicate(i)) expected.insert(i);
        }
        return expected;
    };
    auto member = [](const std::set<int>& set, int i) {
        return set.count(i) != 0;
    };

    EXPECT_EQ(reference([&](int i) {
                  return member(operands[0], i) || member(operands[1], i);
              }),
              IdSet(cvSelectionAlgebra::unionOf(A, B)));
    EXPECT_EQ(reference([&](int i) {
                  return member(operands[0], i) && member(operands[1], i);
              }),
              IdSet(cvSelectionAlgebra::intersectionOf(A, B)));
    EXPECT_EQ(reference([&](int i) {
                  return member(operands[0], i) && !member(operands[1], i);
              }),
              IdSet(cvSelectionAlgebra::differenceOf(A, B)));
    EXPECT_EQ(reference([&](int i) {
                  return member(operands[0], i) != member(operands[1], i);
              }),
              IdSet(cvSelectionAlgebra::symmetricDifferenceOf(A, B)));
    EXPECT_EQ(reference([&](int i) { return !member(operands[0], i); }),
              IdSet(cvSelectionAlgebra::complementOf(poly, A)));
    EXPECT_EQ(4, cvSelectionAlgebra::intersectionOf(A, B).count());
    EXPECT_EQ(4, cvSelectionAlgebra::differenceOf(A, B).count());
    EXPECT_EQ(8, cvSelectionAlgebra::symmetricDifferenceOf(A, B).count());

    // "A & B | (C & D)" and the empty-expression-as-union fold.
    EXPECT_EQ(reference([&](int i) {
                  return (member(operands[0], i) && member(operands[1], i)) ||
                         (member(operands[2], i) && member(operands[3], i));
              }),
              IdSet(cvSelectionAlgebra::unionOf(
                      cvSelectionAlgebra::intersectionOf(A, B),
                      cvSelectionAlgebra::intersectionOf(C, D))));
    auto fold = cvSelectionAlgebra::unionOf(cvSelectionAlgebra::unionOf(A, B),
                                            cvSelectionAlgebra::unionOf(C, D));
    EXPECT_EQ(reference([&](int i) {
                  return member(operands[0], i) || member(operands[1], i) ||
                         member(operands[2], i) || member(operands[3], i);
              }),
              IdSet(fold));

    // performOperation is a dispatch, never a second implementation.
    EXPECT_EQ(IdSet(cvSelectionAlgebra::unionOf(A, B)),
              IdSet(cvSelectionAlgebra::performOperation(
                      cvSelectionAlgebra::Operation::UNION, A, B)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::intersectionOf(A, B)),
              IdSet(cvSelectionAlgebra::performOperation(
                      cvSelectionAlgebra::Operation::INTERSECTION, A, B)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::differenceOf(A, B)),
              IdSet(cvSelectionAlgebra::performOperation(
                      cvSelectionAlgebra::Operation::SUBTRACTION, A, B)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::symmetricDifferenceOf(A, B)),
              IdSet(cvSelectionAlgebra::performOperation(
                      cvSelectionAlgebra::Operation::SYMMETRIC_DIFF, A, B)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::complementOf(poly, A)),
              IdSet(cvSelectionAlgebra::performOperation(
                      cvSelectionAlgebra::Operation::COMPLEMENT, A, B, poly)));

    // Mixed field associations are not operands of one another.
    const auto cells = IdSelection({0, 1}, cvSelectionData::CELLS);
    EXPECT_FALSE(cvSelectionAlgebra::areCompatible(A, cells));
    EXPECT_TRUE(cvSelectionAlgebra::areCompatible(A, B));
    EXPECT_TRUE(cvSelectionAlgebra::unionOf(A, cells).isEmpty());
    EXPECT_TRUE(cvSelectionAlgebra::intersectionOf(A, cells).isEmpty());
}

// Upstream TestAppendSelection: appending keeps content/field type and keeps
// distinct process ids in distinct nodes. Here the node identity is the
// (actor, polyData, blockIndex) scope.
TEST(SelectionParaViewAlignment, AppendKeepsAssociationAndScopes) {
    for (auto association : {cvSelectionData::CELLS, cvSelectionData::POINTS}) {
        SCOPED_TRACE(::testing::Message() << "association=" << association);
        const auto first = IdSelection({0, 1, 2}, association);
        const auto second = IdSelection({3, 4, 5}, association);
        const auto appended = cvSelectionAlgebra::unionOf(first, second);
        EXPECT_EQ(6, appended.count());
        EXPECT_EQ((QSet<qint64>{0, 1, 2, 3, 4, 5}), IdSet(appended));
        EXPECT_EQ(association, appended.fieldAssociation());
        // Union is a set operation: overlapping operands do not duplicate.
        EXPECT_EQ((QSet<qint64>{0, 1, 2, 3}),
                  IdSet(cvSelectionAlgebra::unionOf(
                          first, IdSelection({2, 3}, association))));
    }

    vtkNew<vtkActor> actor;
    vtkNew<vtkActor> otherActor;
    auto firstPoly = MakeSingleVertexPolyData(0.0);
    auto secondPoly = MakeSingleVertexPolyData(1.0);
    const auto left = MakeSelection({0, 1, 2}, cvSelectionData::CELLS, actor,
                                    firstPoly, 0, {0, 1, 2});
    const auto right = MakeSelection({3, 4, 5}, cvSelectionData::CELLS, actor,
                                     firstPoly, 0, {3, 4, 5});
    const auto sameScope = cvSelectionPipeline::combineSelections(
            left, right, cvSelectionPipeline::OPERATION_ADDITION);
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 3, 4, 5}),
              LocalIds(sameScope, actor, firstPoly, 0));

    // Different block / different actor stay separate nodes, as PROCESS_ID
    // does.
    const auto otherBlock = MakeSelection({9}, cvSelectionData::CELLS, actor,
                                          secondPoly, 1, {9});
    const auto otherSource = MakeSelection({8}, cvSelectionData::CELLS,
                                           otherActor, secondPoly, 0, {8});
    const auto distinct = cvSelectionPipeline::combineSelections(
            cvSelectionPipeline::combineSelections(
                    left, otherBlock, cvSelectionPipeline::OPERATION_ADDITION),
            otherSource, cvSelectionPipeline::OPERATION_ADDITION);
    EXPECT_EQ(3, distinct.actorCount());
    EXPECT_EQ((QSet<qint64>{0, 1, 2}), LocalIds(distinct, actor, firstPoly, 0));
    EXPECT_EQ((QSet<qint64>{9}), LocalIds(distinct, actor, secondPoly, 1));
    EXPECT_EQ((QSet<qint64>{8}), LocalIds(distinct, otherActor, secondPoly, 0));
}

// Upstream TestConvertSelection compares content type, field type, tuple count
// and sorted values after ToSelectionType. The equivalent conversion here is
// display-local IDs <-> source IDs, including a representation that splits one
// source vertex into several display vertices.
TEST(SelectionParaViewAlignment, IdSpaceConversionPreservesTheElementSet) {
    auto sourcePoly = MakeUniversePoly(4);
    vtkNew<vtkIdTypeArray> sourcePointIds;
    sourcePointIds->SetName("vtkOriginalPointIds");
    for (vtkIdType id : {10, 20, 30, 40}) sourcePointIds->InsertNextValue(id);
    sourcePoly->GetPointData()->AddArray(sourcePointIds);
    vtkNew<vtkIdTypeArray> sourceCellIds;
    sourceCellIds->SetName("vtkOriginalCellIds");
    for (vtkIdType id : {5, 6, 7, 8}) sourceCellIds->InsertNextValue(id);
    sourcePoly->GetCellData()->AddArray(sourceCellIds);

    // View representation: source 20 and 40 are split by normals/UVs.
    auto viewPoly = MakeUniversePoly(6);
    vtkNew<vtkIdTypeArray> viewPointIds;
    viewPointIds->SetName("vtkOriginalPointIds");
    for (vtkIdType id : {10, 20, 20, 30, 40, 40}) {
        viewPointIds->InsertNextValue(id);
    }
    viewPoly->GetPointData()->AddArray(viewPointIds);
    vtkNew<vtkIdTypeArray> viewCellIds;
    viewCellIds->SetName("vtkOriginalCellIds");
    for (vtkIdType id : {5, 6, 6, 7, 8, 8}) viewCellIds->InsertNextValue(id);
    viewPoly->GetCellData()->AddArray(viewCellIds);

    vtkNew<vtkActor> sourceActor;
    vtkNew<vtkActor> viewActor;
    const QString sourceId = "conversion-source";

    for (bool cells : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "cells=" << cells);
        const auto association =
                cells ? cvSelectionData::CELLS : cvSelectionData::POINTS;
        const QVector<qint64> wanted =
                cells ? QVector<qint64>{6} : QVector<qint64>{20, 40};
        cvSelectionData selection(wanted, association);
        cvActorSelectionInfo info;
        info.actor = sourceActor;
        info.polyData = sourcePoly;
        info.sourceId = sourceId;
        info.sourceIds = wanted;
        selection.addActorInfo(info);

        const auto resolved = cvSelectionPipeline::resolveSelectionForActor(
                selection, sourceId, viewActor, viewPoly, 0);
        ASSERT_EQ(1, resolved.actorCount());
        EXPECT_EQ(association, resolved.fieldAssociation());
        EXPECT_EQ(wanted, resolved.actorInfo().sourceIds);
        EXPECT_EQ((cells ? QSet<qint64>{1, 2} : QSet<qint64>{1, 2, 4, 5}),
                  LocalIds(resolved, viewActor, viewPoly, 0));

        // Converting back must recover exactly the original element set.
        vtkNew<vtkIdTypeArray> localIds;
        for (qint64 id : resolved.actorInfo().selectedIds) {
            localIds->InsertNextValue(static_cast<vtkIdType>(id));
        }
        const auto back = cvSelectionPipeline::remapToSourceIds(
                localIds, viewPoly, cells);
        ASSERT_NE(nullptr, back.GetPointer());
        QSet<qint64> roundTrip;
        for (vtkIdType i = 0; i < back->GetNumberOfTuples(); ++i) {
            roundTrip.insert(back->GetValue(i));
        }
        QSet<qint64> expected;
        for (qint64 id : wanted) expected.insert(id);
        EXPECT_EQ(expected, roundTrip);
    }

    // Without mapping arrays the two ID spaces coincide (identity conversion).
    auto unmapped = MakeUniversePoly(4);
    vtkNew<vtkIdTypeArray> localIds;
    for (vtkIdType id : {0, 2, 3}) localIds->InsertNextValue(id);
    const auto identity =
            cvSelectionPipeline::remapToSourceIds(localIds, unmapped, false);
    ASSERT_NE(nullptr, identity.GetPointer());
    ASSERT_EQ(3, identity->GetNumberOfTuples());
    for (vtkIdType i = 0; i < 3; ++i) {
        EXPECT_EQ(localIds->GetValue(i), identity->GetValue(i));
    }
    // Out-of-range local IDs are passed through, never silently dropped.
    vtkNew<vtkIdTypeArray> outOfRange;
    outOfRange->InsertNextValue(99);
    const auto passthrough = cvSelectionPipeline::remapToSourceIds(
            outOfRange, sourcePoly, false);
    ASSERT_EQ(1, passthrough->GetNumberOfTuples());
    EXPECT_EQ(99, passthrough->GetValue(0));
}

// Upstream TestExtractSelection extracts sphere cells {2,4,5,8}. The invariant
// is that the extracted geometry is exactly the selected cells' geometry, so
// cell signatures (sorted vertex coordinates) are compared instead of pixels.
TEST(SelectionParaViewAlignment, ExtractSelectionYieldsExactlySelectedCells) {
    vtkNew<vtkSphereSource> sphere;
    sphere->SetThetaResolution(8);
    sphere->SetPhiResolution(8);
    sphere->Update();
    auto* poly = sphere->GetOutput();
    ASSERT_GT(poly->GetNumberOfCells(), 8);

    auto signature = [](vtkPolyData* data, vtkIdType cellId) {
        std::vector<std::array<double, 3>> points;
        vtkCell* cell = data->GetCell(cellId);
        for (vtkIdType i = 0; i < cell->GetNumberOfPoints(); ++i) {
            double p[3];
            cell->GetPoints()->GetPoint(i, p);
            points.push_back({p[0], p[1], p[2]});
        }
        std::sort(points.begin(), points.end());
        return points;
    };

    vtkNew<vtkActor> actor;
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputData(poly);
    actor->SetMapper(mapper);

    const std::vector<qint64> cellIds = {2, 4, 5, 8};
    cvSelectionData selection(
            IdSelection(cellIds, cvSelectionData::CELLS).ids(),
            cvSelectionData::CELLS);
    cvActorSelectionInfo info;
    info.actor = actor;
    info.polyData = poly;
    info.selectedIds = selection.ids();
    info.sourceIds = selection.ids();
    selection.addActorInfo(info);

    const auto overlay =
            cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, overlay.GetPointer());
    ASSERT_EQ(static_cast<vtkIdType>(cellIds.size()),
              overlay->GetNumberOfCells());
    std::vector<std::vector<std::array<double, 3>>> expected;
    for (qint64 id : cellIds) expected.push_back(signature(poly, id));
    std::vector<std::vector<std::array<double, 3>>> actual;
    for (vtkIdType i = 0; i < overlay->GetNumberOfCells(); ++i) {
        actual.push_back(signature(overlay, i));
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(expected, actual);

    // Point association extracts vertex markers, one per selected point.
    const std::vector<qint64> pointIds = {1, 3, 7};
    cvSelectionData points(IdSelection(pointIds, cvSelectionData::POINTS).ids(),
                           cvSelectionData::POINTS);
    cvActorSelectionInfo pointInfo;
    pointInfo.actor = actor;
    pointInfo.polyData = poly;
    pointInfo.selectedIds = points.ids();
    pointInfo.sourceIds = points.ids();
    points.addActorInfo(pointInfo);
    const auto markers = cvSelectionHighlighter::buildSelectionOverlay(points);
    ASSERT_NE(nullptr, markers.GetPointer());
    ASSERT_EQ(static_cast<vtkIdType>(pointIds.size()),
              markers->GetNumberOfPoints());
    ASSERT_EQ(static_cast<vtkIdType>(pointIds.size()),
              markers->GetNumberOfCells());
    for (vtkIdType i = 0; i < markers->GetNumberOfPoints(); ++i) {
        double actualPoint[3], expectedPoint[3];
        markers->GetPoint(i, actualPoint);
        poly->GetPoint(pointIds[static_cast<size_t>(i)], expectedPoint);
        for (int k = 0; k < 3; ++k) {
            EXPECT_DOUBLE_EQ(expectedPoint[k], actualPoint[k]);
        }
    }
}

TEST(SelectionParaViewAlignment, GrowShrinkAndBoundaryFollowLayerSemantics) {
    auto poly = MakeTriangleChain();
    const auto seed = IdSelection({1}, cvSelectionData::CELLS);

    EXPECT_EQ((QSet<qint64>{0, 1, 2}),
              IdSet(cvSelectionAlgebra::growSelection(poly, seed, 1)));
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 3}),
              IdSet(cvSelectionAlgebra::growSelection(poly, seed, 2)));
    EXPECT_EQ((QSet<qint64>{0, 2}),
              IdSet(cvSelectionAlgebra::growSelection(poly, seed, 1, true)));
    EXPECT_EQ((QSet<qint64>{3}), IdSet(cvSelectionAlgebra::growSelection(
                                         poly, seed, 2, false, true)));
    EXPECT_EQ((QSet<qint64>{0, 2}), IdSet(cvSelectionAlgebra::growSelection(
                                            poly, seed, 1, true, true)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::growSelection(poly, seed, 2)),
              IdSet(cvSelectionAlgebra::expandSelection(poly, seed, 2)));
    EXPECT_EQ(IdSet(seed),
              IdSet(cvSelectionAlgebra::expandSelection(poly, seed, 0)));

    const auto partial = IdSelection({0, 1, 2}, cvSelectionData::CELLS);
    EXPECT_EQ((QSet<qint64>{0, 1}),
              IdSet(cvSelectionAlgebra::shrinkSelection(poly, partial, 1)));
    EXPECT_EQ((QSet<qint64>{2}),
              IdSet(cvSelectionAlgebra::extractBoundary(poly, partial)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::shrinkSelection(poly, partial, 1)),
              IdSet(cvSelectionAlgebra::expandSelection(poly, partial, -1)));

    // Point growth follows shared cells: point 1 lives in cells 0, 1, 2, and
    // like cell growth the seed stays in the result unless removeSeed is set.
    const auto pointSeed = IdSelection({1}, cvSelectionData::POINTS);
    EXPECT_EQ(
            (QSet<qint64>{0, 1, 2, 3, 4}),
            IdSet(cvSelectionAlgebra::growPointSelection(poly, pointSeed, 1)));
    EXPECT_EQ((QSet<qint64>{0, 2, 3, 4}),
              IdSet(cvSelectionAlgebra::growPointSelection(poly, pointSeed, 1,
                                                           true)));
    // Cell-only operators hand a point selection back untouched.
    EXPECT_EQ(IdSet(pointSeed),
              IdSet(cvSelectionAlgebra::growSelection(poly, pointSeed, 1)));
}

// Upstream PythonSelection.py pins the round trip numerically: after
// GrowSelection(Layers=k), ShrinkSelection(Layers=k) returns the original count
// (7 -> 20 -> 7, 7 -> 32 -> 7 for points; 16 -> 42 -> 16, 16 -> 64 -> 16 for
// cells). That only holds where every distance ring is complete, so the fixture
// is a grid large enough that the seed's rings never touch the mesh border.
TEST(SelectionParaViewAlignment, GrowShrinkRoundTripsOnCompleteRings) {
    auto poly = MakeTriangleGrid(12, 12);
    const auto seed = IdSelection({2 * (6 * 12 + 6)}, cvSelectionData::CELLS);

    for (int layers = 1; layers <= 3; ++layers) {
        const auto grown =
                cvSelectionAlgebra::growSelection(poly, seed, layers);
        EXPECT_GT(grown.count(), seed.count()) << "layers=" << layers;
        EXPECT_EQ(IdSet(seed), IdSet(cvSelectionAlgebra::shrinkSelection(
                                       poly, grown, layers)))
                << "layers=" << layers;
    }

    // Growing is monotone and shrink never invents elements outside its input.
    const auto one = cvSelectionAlgebra::growSelection(poly, seed, 1);
    const auto two = cvSelectionAlgebra::growSelection(poly, seed, 2);
    EXPECT_TRUE(IdSet(one).subtract(IdSet(two)).isEmpty());
    EXPECT_TRUE(IdSet(cvSelectionAlgebra::shrinkSelection(poly, two, 1))
                        .subtract(IdSet(two))
                        .isEmpty());

    // The same round trip on the point layer, whose adjacency is shared cells.
    const auto pointSeed = IdSelection({6 * 13 + 6}, cvSelectionData::POINTS);
    for (int layers = 1; layers <= 2; ++layers) {
        const auto grown =
                cvSelectionAlgebra::growPointSelection(poly, pointSeed, layers);
        EXPECT_GT(grown.count(), pointSeed.count()) << "layers=" << layers;
        EXPECT_EQ(IdSet(pointSeed),
                  IdSet(cvSelectionAlgebra::shrinkPointSelection(poly, grown,
                                                                 layers)))
                << "layers=" << layers;
    }
}

// Point-layer topology: adjacency comes from shared cells, and a pure vertex
// cloud has no topology to shrink along, so it is returned untouched rather
// than emptied. The topology helpers are private, so the contract is observed
// through the public grow/shrink operators that own them.
TEST(SelectionParaViewAlignment, PointLayerOperatorsUseSharedCellTopology) {
    auto chain = MakeTriangleChain();

    // Point 0 only belongs to cell 0 {0,1,2}, so one layer reaches 1 and 2.
    EXPECT_EQ((QSet<qint64>{0, 1, 2}),
              IdSet(cvSelectionAlgebra::growPointSelection(
                      chain, IdSelection({0}, cvSelectionData::POINTS), 1)));
    // Point 1 belongs to cells 0, 1 and 2, reaching 0, 2, 3 and 4.
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 3, 4}),
              IdSet(cvSelectionAlgebra::growPointSelection(
                      chain, IdSelection({1}, cvSelectionData::POINTS), 1)));

    // A point is on the boundary when any cell-mate is unselected. With the
    // whole chain selected nothing is on the boundary, so shrink is a fixed
    // point instead of eroding the mesh border.
    const auto all = IdSelection({0, 1, 2, 3, 4, 5}, cvSelectionData::POINTS);
    EXPECT_EQ(IdSet(all),
              IdSet(cvSelectionAlgebra::shrinkPointSelection(chain, all, 1)));
    EXPECT_EQ(IdSet(all),
              IdSet(cvSelectionAlgebra::shrinkPointSelection(chain, all, 3)));

    // Restricting the selection makes every member a boundary point.
    EXPECT_TRUE(cvSelectionAlgebra::shrinkPointSelection(
                        chain, IdSelection({3}, cvSelectionData::POINTS), 1)
                        .isEmpty());
    EXPECT_TRUE(
            cvSelectionAlgebra::shrinkPointSelection(
                    chain, IdSelection({1, 2, 3}, cvSelectionData::POINTS), 1)
                    .isEmpty());

    // A pure vertex cloud has no shared-cell adjacency: shrink is a no-op and
    // grow leaves the seed alone, instead of silently deleting the selection.
    auto cloud = MakeUniversePoly(6);
    const auto cloudSelection = IdSelection({1, 2, 3}, cvSelectionData::POINTS);
    EXPECT_EQ(IdSet(cloudSelection),
              IdSet(cvSelectionAlgebra::shrinkPointSelection(
                      cloud, cloudSelection, 1)));
    EXPECT_EQ(IdSet(cloudSelection),
              IdSet(cvSelectionAlgebra::growPointSelection(cloud,
                                                           cloudSelection, 1)));

    // Point-only operators hand a cell selection back untouched, mirroring the
    // cell-only operators' behaviour on point input.
    const auto cells = IdSelection({1}, cvSelectionData::CELLS);
    EXPECT_EQ(IdSet(cells),
              IdSet(cvSelectionAlgebra::shrinkPointSelection(chain, cells, 1)));
}
