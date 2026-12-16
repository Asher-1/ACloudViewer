// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Selection overlay geometry, memoisation budget and teardown.
///
/// No upstream counterpart: ParaView highlights through a representation, so
/// these are owner-side contracts of
/// Tools/SelectionTools/cvSelectionHighlighter.

#include "SelectionTestSupport.h"

using namespace cvSelectionTest;

TEST(SelectionPipelineRegression,
     HighlightActorLocalGeometryInWorldCoordinates) {
    vtkNew<vtkRenderer> renderer;
    vtkNew<vtkRenderWindow> window;
    window->AddRenderer(renderer);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> style;
    Visualization::VtkVis vis(renderer, window, style);
    cvSelectionHighlighter highlighter;
    highlighter.setVisualizer(&vis);
    vtkSmartPointer<vtkPolyData> output;
    QObject::connect(&highlighter,
                     &cvSelectionHighlighter::selectionOverlayUpdated,
                     [&](vtkPolyData* poly, int) {
                         output = vtkSmartPointer<vtkPolyData>::New();
                         output->DeepCopy(poly);
                     });
    auto first = MakeSelectionActor(2, 0.0);
    first->SetPosition(3, 4, 5);
    first->SetScale(2, 3, 1);
    auto second = MakeSelectionActor(2, 1.0);
    vtkNew<vtkTransform> transform;
    transform->Translate(-4, 2, 1);
    transform->RotateZ(90);
    second->SetUserTransform(transform);
    // Identity actor stands for a composite block already baked to world space.
    auto world = MakeSelectionActor(2, 7.0);
    for (auto actor : {first, second, world}) renderer->AddActor(actor);
    for (auto association : {cvSelectionData::POINTS, cvSelectionData::CELLS}) {
        cvSelectionData selected({99}, association);
        for (auto actor : {first, second, world}) {
            cvActorSelectionInfo info;
            info.actor = actor;
            info.polyData =
                    vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
            info.selectedIds = association == cvSelectionData::POINTS
                                       ? QVector<qint64>{0, 1, 2}
                                       : QVector<qint64>{0};
            info.sourceIds = info.selectedIds;
            selected.addActorInfo(info);
        }
        output = nullptr;
        ASSERT_TRUE(highlighter.highlightSelection(
                selected, cvSelectionHighlighter::SELECTED));
        ASSERT_NE(nullptr, output.GetPointer());
        ASSERT_EQ(9, output->GetNumberOfPoints());
        // Compare sets rather than depending on vtkExtractSelection point
        // order.
        for (auto actor : {first, second, world}) {
            for (vtkIdType i = 0; i < 3; ++i) {
                double local[4] = {0, 0, 0, 1}, expected[4];
                actor->GetMapper()->GetInput()->GetPoint(i, local);
                actor->GetMatrix()->MultiplyPoint(local, expected);
                bool found = false;
                for (vtkIdType j = 0; j < output->GetNumberOfPoints(); ++j) {
                    double actual[3];
                    output->GetPoint(j, actual);
                    if (std::abs(actual[0] - expected[0]) < 1e-5 &&
                        std::abs(actual[1] - expected[1]) < 1e-5 &&
                        std::abs(actual[2] - expected[2]) < 1e-5)
                        found = true;
                }
                EXPECT_TRUE(found)
                        << "actor=" << actor.GetPointer() << " point=" << i;
            }
        }
    }
}

TEST(SelectionPipelineRegression, OverlayReuseFollowsGeometryTransformAndIds) {
    auto actor = MakeSelectionActor(0, 3);
    auto* poly = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
    const auto selection =
            MakeSelection({0}, cvSelectionData::POINTS, actor, poly, 0, {0});
    const auto first = cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, first.GetPointer());
    ASSERT_EQ(1, first->GetNumberOfPoints());
    // Identical dependencies: the repeated request reuses the merged geometry
    // instead of extracting, baking and appending it again.
    EXPECT_EQ(first.GetPointer(),
              cvSelectionHighlighter::buildSelectionOverlay(selection)
                      .GetPointer());

    // Empty or expired blocks do not change the rendered dependencies.
    auto extended = selection;
    cvActorSelectionInfo ignored;
    ignored.selectedIds = {1};
    extended.addActorInfo(ignored);
    EXPECT_EQ(first.GetPointer(),
              cvSelectionHighlighter::buildSelectionOverlay(extended)
                      .GetPointer());

    // A second valid block must miss even when the first block still matches.
    auto extra = selection.actorInfo(0);
    extra.selectedIds = {1};
    extended.addActorInfo(extra);
    const auto expanded =
            cvSelectionHighlighter::buildSelectionOverlay(extended);
    ASSERT_NE(nullptr, expanded.GetPointer());
    EXPECT_NE(first.GetPointer(), expanded.GetPointer());
    EXPECT_EQ(2, expanded->GetNumberOfPoints());
    EXPECT_EQ(first.GetPointer(),
              cvSelectionHighlighter::buildSelectionOverlay(selection)
                      .GetPointer());

    // The actor transform is a real dependency of the world-space overlay.
    actor->SetPosition(5, 0, 0);
    const auto moved = cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, moved.GetPointer());
    EXPECT_NE(first.GetPointer(), moved.GetPointer());
    double point[3];
    moved->GetPoint(0, point);
    EXPECT_NEAR(4.5, point[0], 1e-6);

    // Geometry edits invalidate through the same data-object version the
    // mapper itself uses.
    poly->GetPoints()->SetPoint(0, 1.0, 2.0, 3.0);
    poly->Modified();
    const auto edited =
            cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, edited.GetPointer());
    EXPECT_NE(moved.GetPointer(), edited.GetPointer());
    edited->GetPoint(0, point);
    EXPECT_NEAR(6.0, point[0], 1e-6);
    EXPECT_NEAR(2.0, point[1], 1e-6);

    // Another element of the same block is another overlay.
    const auto other =
            MakeSelection({1}, cvSelectionData::POINTS, actor, poly, 0, {1});
    const auto otherOverlay =
            cvSelectionHighlighter::buildSelectionOverlay(other);
    ASSERT_NE(nullptr, otherOverlay.GetPointer());
    otherOverlay->GetPoint(0, point);
    EXPECT_NEAR(5.5, point[0], 1e-6);
}

// The overlay memo has no upstream counterpart: it is the highlighter's own
// owner-side cache, so its budget is the contract. It keeps the most recently
// used entry, drops the least recently used one past the entry budget, and
// refuses to retain an overlay larger than the whole point budget.
TEST(SelectionParaViewAlignment, OverlayMemoIsBoundedAndKeepsTheNewestEntry) {
    auto poly = MakeUniversePoly(6);
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputData(poly);
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    const auto overlayFor = [&](qint64 id) {
        return cvSelectionHighlighter::buildSelectionOverlay(MakeSelection(
                {id}, cvSelectionData::POINTS, actor, poly, 0, {id}));
    };

    std::vector<vtkSmartPointer<vtkPolyData>> overlays;
    for (qint64 id = 0; id < 5; ++id) {
        auto overlay = overlayFor(id);
        ASSERT_NE(nullptr, overlay.GetPointer()) << "id=" << id;
        overlays.push_back(overlay);
    }

    // Five distinct keys overflow the four-entry budget: the oldest is gone,
    // the newest is still served from the cache.
    EXPECT_NE(overlays[0].GetPointer(), overlayFor(0).GetPointer());
    EXPECT_EQ(overlays[4].GetPointer(), overlayFor(4).GetPointer());

    // A hit promotes its entry, so the next overflow evicts a colder one.
    EXPECT_EQ(overlays[2].GetPointer(), overlayFor(2).GetPointer());
    EXPECT_NE(nullptr, overlayFor(5).GetPointer());
    EXPECT_EQ(overlays[2].GetPointer(), overlayFor(2).GetPointer());
    EXPECT_NE(overlays[3].GetPointer(), overlayFor(3).GetPointer());
}

TEST(SelectionParaViewAlignment, OversizedOverlayIsNeverRetained) {
    // Mirrors kOverlayMemoPoints: one element past the whole-cache budget.
    constexpr vtkIdType kBudget = 2000000;
    vtkNew<vtkPoints> points;
    points->SetNumberOfPoints(kBudget + 1);
    vtkNew<vtkPolyData> poly;
    poly->SetPoints(points);
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputData(poly);
    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    QVector<qint64> all;
    all.reserve(static_cast<int>(kBudget + 1));
    for (vtkIdType id = 0; id <= kBudget; ++id) all.append(id);
    const auto selection =
            MakeSelection(all, cvSelectionData::POINTS, actor, poly, 0, all);

    const auto first = cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, first.GetPointer());
    ASSERT_EQ(kBudget + 1, first->GetNumberOfPoints());
    const auto second =
            cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, second.GetPointer());
    EXPECT_NE(first.GetPointer(), second.GetPointer());
}

// clearHighlights() is the highlighter's teardown entry point and must empty
// the memo. Its process-exit counterpart runs from ~cvViewSelectionManager
// after namespace-scope statics are destroyed, so this whole binary exiting
// cleanly with a populated memo is the regression for that ownership rule.
TEST(SelectionParaViewAlignment, ClearHighlightsEmptiesTheOverlayMemo) {
    auto* highlighter = cvViewSelectionManager::instance()->getHighlighter();
    ASSERT_NE(nullptr, highlighter);
    auto actor = MakeSelectionActor(0, 0.0);
    auto* poly = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
    const auto selection =
            MakeSelection({0}, cvSelectionData::POINTS, actor, poly, 0, {0});
    const auto first = cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, first.GetPointer());
    EXPECT_EQ(first.GetPointer(),
              cvSelectionHighlighter::buildSelectionOverlay(selection)
                      .GetPointer());

    highlighter->clearHighlights();
    const auto rebuilt =
            cvSelectionHighlighter::buildSelectionOverlay(selection);
    ASSERT_NE(nullptr, rebuilt.GetPointer());
    EXPECT_NE(first.GetPointer(), rebuilt.GetPointer());
}
