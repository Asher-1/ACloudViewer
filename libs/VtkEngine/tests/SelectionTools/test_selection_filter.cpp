// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Selection narrowing predicates and their composition.
///
/// Upstream layout mirrored here:
///   VTK/Filters/Selection/Testing/Cxx/ (one selector per file)
///   ParaView/Remoting/Application/Testing/Python/PythonSelection.py
///
/// Owner: Tools/SelectionTools/cvSelectionPipeline filter entry points.
/// vtkLinearSelector / vtkCellDistanceSelector have no owner in this repo, so
/// their upstream cases are deliberately not ported.

#include "SelectionTestSupport.h"

using namespace cvSelectionTest;

// Upstream PythonSelection.py SelectPointsDataByArrayValue /
// SelectCellsDataByArrayValue pin numeric counts for attribute-driven picks.
// The transferable contract is the predicate itself: which association's array
// is read, that only the input set is narrowed, and the comparison boundaries.
TEST(SelectionParaViewAlignment, AttributeFiltersNarrowTheirInputByPredicate) {
    auto poly = MakeUniversePoly(8);
    vtkNew<vtkDoubleArray> pointValues;
    pointValues->SetName("Result");
    vtkNew<vtkDoubleArray> cellValues;
    cellValues->SetName("Result");
    for (vtkIdType i = 0; i < 8; ++i) {
        pointValues->InsertNextValue(static_cast<double>(i));
        cellValues->InsertNextValue(static_cast<double>(7 - i));
    }
    poly->GetPointData()->AddArray(pointValues);
    poly->GetCellData()->AddArray(cellValues);

    cvSelectionFilter filter;
    const auto allPoints =
            IdSelection({0, 1, 2, 3, 4, 5, 6, 7}, cvSelectionData::POINTS);
    const auto allCells =
            IdSelection({0, 1, 2, 3, 4, 5, 6, 7}, cvSelectionData::CELLS);

    // The association selects the array container: the same name resolves to
    // different values for points and cells.
    EXPECT_EQ((QSet<qint64>{5, 6, 7}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allPoints, "Result",
                      cvSelectionFilter::GREATER_THAN, 4.0)));
    EXPECT_EQ((QSet<qint64>{0, 1, 2}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allCells, "Result", cvSelectionFilter::GREATER_THAN,
                      4.0)));

    // Only the input is narrowed, never the whole domain.
    const auto subset = IdSelection({1, 3, 5}, cvSelectionData::POINTS);
    EXPECT_EQ((QSet<qint64>{3, 5}),
              IdSet(filter.filterByAttributeComparison(
                      poly, subset, "Result", cvSelectionFilter::GREATER_THAN,
                      2.0)));

    // EQUAL / NOT_EQUAL are tolerance-based, the ordering operators are exact.
    EXPECT_EQ((QSet<qint64>{3}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allPoints, "Result", cvSelectionFilter::EQUAL,
                      3.0 + 1e-9)));
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 4, 5, 6, 7}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allPoints, "Result", cvSelectionFilter::NOT_EQUAL,
                      3.0)));
    EXPECT_EQ((QSet<qint64>{0, 1, 2}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allPoints, "Result", cvSelectionFilter::LESS_THAN,
                      3.0)));
    EXPECT_EQ((QSet<qint64>{0, 1, 2, 3}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allPoints, "Result", cvSelectionFilter::LESS_EQUAL,
                      3.0)));
    EXPECT_EQ((QSet<qint64>{3, 4, 5, 6, 7}),
              IdSet(filter.filterByAttributeComparison(
                      poly, allPoints, "Result",
                      cvSelectionFilter::GREATER_EQUAL, 3.0)));

    // ParaView range semantics are strict on both ends: (v > min) & (v < max).
    EXPECT_EQ((QSet<qint64>{3, 4}),
              IdSet(filter.filterByAttributeRange(poly, allPoints, "Result",
                                                  2.0, 5.0)));
    EXPECT_TRUE(
            filter.filterByAttributeRange(poly, allPoints, "Result", 2.0, 2.0)
                    .isEmpty());

    // A missing array and an empty input both fail closed.
    EXPECT_TRUE(
            filter.filterByAttributeComparison(poly, allPoints, "NoSuchArray",
                                               cvSelectionFilter::EQUAL, 1.0)
                    .isEmpty());
    EXPECT_TRUE(filter.filterByAttributeRange(
                              poly, IdSelection({}, cvSelectionData::POINTS),
                              "Result", 0.0, 7.0)
                        .isEmpty());
    EXPECT_EQ((QStringList{"Result"}),
              cvSelectionFilter::getAttributeNames(poly, true));
}

// The geometric filters have no upstream Cxx counterpart (ParaView exposes them
// through the Find Data panel), so each is pinned against its own predicate on
// deterministic geometry rather than against a screenshot.
TEST(SelectionParaViewAlignment, GeometricFiltersApplyTheirOwnPredicate) {
    auto poly = MakeTriangleChain();
    cvSelectionFilter filter;
    const auto allCells = IdSelection({0, 1, 2, 3}, cvSelectionData::CELLS);
    const auto allPoints =
            IdSelection({0, 1, 2, 3, 4, 5}, cvSelectionData::POINTS);

    // Every triangle in the chain has area 0.5.
    EXPECT_EQ(IdSet(allCells),
              IdSet(filter.filterByArea(poly, allCells, 0.4, 0.6)));
    EXPECT_TRUE(filter.filterByArea(poly, allCells, 0.6, 1.0).isEmpty());

    // Points are tested by position, cells by centroid.
    const double leftBox[6] = {-0.1, 0.5, -0.1, 1.1, -0.1, 0.1};
    EXPECT_EQ((QSet<qint64>{0, 2}),
              IdSet(filter.filterByBoundingBox(poly, allPoints, leftBox)));
    // Cell 0 centroid is (1/3, 1/3); cells 1..3 have centroid x >= 2/3.
    EXPECT_EQ((QSet<qint64>{0}),
              IdSet(filter.filterByBoundingBox(poly, allCells, leftBox)));

    // Distance from the origin: points 1/2 are at 1 and point 3 at sqrt(2),
    // while point 0 is at 0 and points 4/5 are beyond 1.5.
    EXPECT_EQ((QSet<qint64>{1, 2, 3}),
              IdSet(filter.filterByDistanceFromPoint(poly, allPoints, 0, 0, 0,
                                                     0.5, 1.5)));
    EXPECT_EQ((QSet<qint64>{0}), IdSet(filter.filterByDistanceFromPoint(
                                         poly, allPoints, 0, 0, 0, 0.0, 0.1)));

    // Cell normals are all +Z, so the angle to +Z is 0 and to +X is 90.
    vtkNew<vtkDoubleArray> normals;
    normals->SetNumberOfComponents(3);
    normals->SetName("Normals");
    for (vtkIdType i = 0; i < 4; ++i) normals->InsertNextTuple3(0, 0, 1);
    poly->GetCellData()->SetNormals(normals);
    EXPECT_EQ(IdSet(allCells), IdSet(filter.filterByNormalAngle(
                                       poly, allCells, 0, 0, 1, -1.0, 1.0)));
    EXPECT_TRUE(filter.filterByNormalAngle(poly, allCells, 0, 0, 1, 45.0, 135.0)
                        .isEmpty());
    EXPECT_EQ(IdSet(allCells), IdSet(filter.filterByNormalAngle(
                                       poly, allCells, 1, 0, 0, 89.0, 91.0)));

    // Edge-neighbor counts in the chain: cells 0 and 3 have one neighbor,
    // cells 1 and 2 have two.
    EXPECT_EQ((QSet<qint64>{0, 3}),
              IdSet(filter.filterByNeighborCount(poly, allCells, 0, 1)));
    EXPECT_EQ((QSet<qint64>{1, 2}),
              IdSet(filter.filterByNeighborCount(poly, allCells, 2, 3)));

    // Cell-only filters reject a point selection instead of silently applying
    // cell predicates to point IDs.
    EXPECT_TRUE(filter.filterByArea(poly, allPoints, 0.0, 1e9).isEmpty());
    EXPECT_TRUE(filter.filterByNeighborCount(poly, allPoints, 0, 99).isEmpty());
    EXPECT_TRUE(filter.filterByNormalAngle(poly, allPoints, 0, 0, 1, 0, 180)
                        .isEmpty());
}

// Upstream PythonSelection.py SelectBlocks(Modifier='SUBTRACT') and the Find
// Data AND/OR buttons. cvSelectionFilter is a second implementation of the same
// set algebra, so it is pinned against cvSelectionAlgebra element for element.
TEST(SelectionParaViewAlignment, FilterCombinesAgreeWithTheAlgebra) {
    auto poly = MakeUniversePoly(8);
    const auto a = IdSelection({1, 2, 3}, cvSelectionData::CELLS);
    const auto b = IdSelection({3, 4}, cvSelectionData::CELLS);
    const auto empty = IdSelection({}, cvSelectionData::CELLS);

    EXPECT_EQ(IdSet(cvSelectionAlgebra::intersectionOf(a, b)),
              IdSet(cvSelectionFilter::combineAND(a, b)));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::unionOf(a, b)),
              IdSet(cvSelectionFilter::combineOR(a, b)));

    // An empty operand is an identity for OR and an annihilator for AND.
    EXPECT_EQ(IdSet(a), IdSet(cvSelectionFilter::combineOR(a, empty)));
    EXPECT_EQ(IdSet(b), IdSet(cvSelectionFilter::combineOR(empty, b)));
    EXPECT_TRUE(cvSelectionFilter::combineAND(a, empty).isEmpty());

    // Mixing associations has no defined element domain, so it fails closed.
    const auto pointB = IdSelection({3, 4}, cvSelectionData::POINTS);
    EXPECT_TRUE(cvSelectionFilter::combineAND(a, pointB).isEmpty());
    EXPECT_TRUE(cvSelectionFilter::combineOR(a, pointB).isEmpty());

    // Invert is complement against the producer's dataset, not the hit list:
    // inverting an empty condition yields the whole domain.
    const auto inverted = cvSelectionFilter::invert(poly, a);
    EXPECT_EQ((QSet<qint64>{0, 4, 5, 6, 7}), IdSet(inverted));
    EXPECT_EQ(IdSet(cvSelectionAlgebra::complementOf(poly, a)),
              IdSet(inverted));
    EXPECT_EQ(IdSet(a), IdSet(cvSelectionFilter::invert(poly, inverted)));
    EXPECT_EQ(8, cvSelectionFilter::invert(poly, empty).count());
    EXPECT_TRUE(cvSelectionFilter::invert(poly,
                                          IdSelection({0, 1, 2, 3, 4, 5, 6, 7},
                                                      cvSelectionData::CELLS))
                        .isEmpty());
}
