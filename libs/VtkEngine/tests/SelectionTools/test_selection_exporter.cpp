// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

/// Selection extraction / export contract.
///
/// Upstream counterparts: ParaView pqExtractSelectionsReaction and
/// VTK/Filters/Extraction/Testing/Cxx/TestExtractSelection.cxx. The owner here
/// adds two rules VTK does not have: selection IDs are validated against the
/// producer's domain before extraction (a stale ID must fail closed, never
/// read out of bounds), and extraction must not rewrite the source
/// representation's vtkOriginal*Ids mapping.
///
/// Owner: Tools/SelectionTools/cvSelectionExporter.

#include <ecvScalarField.h>
#include <vtkFloatArray.h>
#include <vtkUnsignedCharArray.h>

#include <QFile>
#include <QTemporaryDir>

#include "SelectionTestSupport.h"
#include "Tools/SelectionTools/cvSelectionExporter.h"

using namespace cvSelectionTest;

namespace {

// extractSelection hands out an owning raw pointer; TakeReference is the
// caller side of that contract.
vtkSmartPointer<vtkPolyData> Extracted(vtkPolyData* poly,
                                       const cvSelectionData& selection) {
    vtkSmartPointer<vtkPolyData> result;
    result.TakeReference(
            cvSelectionExporter::extractSelection(poly, selection));
    return result;
}

// Four points, each its own vertex cell, with named normals / colors and a
// deliberately unnamed array. Point IDs and source IDs are different domains.
vtkSmartPointer<vtkPolyData> MakeAttributedPointPoly() {
    auto poly = MakeUniversePoly(4);
    vtkNew<vtkFloatArray> normals;
    normals->SetName("Normals");
    normals->SetNumberOfComponents(3);
    vtkNew<vtkUnsignedCharArray> colors;
    colors->SetName("Colors");
    colors->SetNumberOfComponents(3);
    vtkNew<vtkIdTypeArray> originals;
    originals->SetName("vtkOriginalPointIds");
    vtkNew<vtkFloatArray> unnamed;
    unnamed->SetNumberOfComponents(1);
    for (vtkIdType i = 0; i < 4; ++i) {
        normals->InsertNextTuple3(i, 2 * i, 3 * i);
        colors->InsertNextTuple3(10 * i, 20, 30);
        originals->InsertNextValue(100 + i);
        unnamed->InsertNextValue(i);
    }
    poly->GetPointData()->AddArray(normals);
    poly->GetPointData()->AddArray(colors);
    poly->GetPointData()->AddArray(originals);
    poly->GetPointData()->AddArray(unnamed);
    poly->GetPointData()->SetNormals(normals);
    poly->GetPointData()->SetScalars(colors);
    return poly;
}

// A real triangulated grid: 6 points but only 4 cells, so a point/cell mix-up
// cannot hide behind coinciding ID spaces.
vtkSmartPointer<vtkPolyData> MakeAttributedTrianglePoly() {
    auto poly = MakeTriangleGrid(1, 2);
    vtkNew<vtkIdTypeArray> cellIds;
    cellIds->SetName("vtkOriginalCellIds");
    for (vtkIdType i = 0; i < poly->GetNumberOfCells(); ++i)
        cellIds->InsertNextValue(10 + i);
    poly->GetCellData()->AddArray(cellIds);
    vtkNew<vtkIdTypeArray> pointIds;
    pointIds->SetName("vtkOriginalPointIds");
    for (vtkIdType i = 0; i < poly->GetNumberOfPoints(); ++i)
        pointIds->InsertNextValue(200 + i);
    poly->GetPointData()->AddArray(pointIds);
    return poly;
}

std::unique_ptr<ccPointCloud> MakeAttributedCloud() {
    auto cloud = std::make_unique<ccPointCloud>("export-source");
    if (!cloud->reserve(4)) return nullptr;
    for (int i = 0; i < 4; ++i) cloud->addPoint(CCVector3(i, 2 * i, 3 * i));
    if (!cloud->reserveTheRGBTable() || !cloud->resizeTheRGBTable(false))
        return nullptr;
    if (!cloud->reserveTheNormsTable() || !cloud->resizeTheNormsTable())
        return nullptr;
    const int sfIndex = cloud->addScalarField("intensity");
    if (sfIndex < 0) return nullptr;
    auto* sf = cloud->getScalarField(sfIndex);
    for (int i = 0; i < 4; ++i) {
        cloud->setPointColor(i, ecvColor::Rgb(10 * i, 20, 30));
        cloud->setPointNormal(i, CCVector3(0, 0, 1));
        sf->addElement(static_cast<ScalarType>(i * 0.5));
    }
    sf->computeMinAndMax();
    return cloud;
}

void ExpectSameVector(const CCVector3& expected, const CCVector3& actual) {
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_FLOAT_EQ(expected.u[axis], actual.u[axis]);
}

void ExpectSameColor(const ecvColor::Rgb& expected,
                     const ecvColor::Rgb& actual) {
    EXPECT_EQ(expected.r, actual.r);
    EXPECT_EQ(expected.g, actual.g);
    EXPECT_EQ(expected.b, actual.b);
}

}  // namespace

TEST(SelectionExporter, ExtractionKeepsOnlyIdsInsideTheProducersDomain) {
    auto points = MakeAttributedPointPoly();
    const auto mixed = IdSelection({3, 1, 7, -2}, cvSelectionData::POINTS);
    auto extracted = Extracted(points, mixed);
    ASSERT_NE(nullptr, extracted.GetPointer());
    ASSERT_EQ(2, extracted->GetNumberOfPoints());
    EXPECT_EQ(1, extracted->GetReferenceCount());
    // Selection order is preserved, and each kept ID reads its own point.
    const vtkIdType kept[] = {3, 1};
    for (vtkIdType i = 0; i < 2; ++i) {
        double expected[3], actual[3];
        points->GetPoint(kept[i], expected);
        extracted->GetPoint(i, actual);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_DOUBLE_EQ(expected[axis], actual[axis]);
    }

    // Cells are bounded by the cell count, not the point count.
    auto triangles = MakeAttributedTrianglePoly();
    ASSERT_EQ(4, triangles->GetNumberOfCells());
    auto cells = Extracted(triangles,
                           IdSelection({1, 3, 4}, cvSelectionData::CELLS));
    ASSERT_NE(nullptr, cells.GetPointer());
    EXPECT_EQ(2, cells->GetNumberOfCells());

    // Nothing valid left, nothing selected, or no producer: fail closed.
    EXPECT_EQ(nullptr,
              Extracted(points, IdSelection({9, -1}, cvSelectionData::POINTS))
                      .GetPointer());
    EXPECT_EQ(nullptr, Extracted(points, cvSelectionData()).GetPointer());
    EXPECT_EQ(nullptr, Extracted(nullptr, mixed).GetPointer());
}

TEST(SelectionExporter, PointExtractionCarriesNamedArraysAndActiveAttributes) {
    auto poly = MakeAttributedPointPoly();
    auto extracted =
            Extracted(poly, IdSelection({2, 0}, cvSelectionData::POINTS));
    ASSERT_NE(nullptr, extracted.GetPointer());
    auto* data = extracted->GetPointData();
    // The unnamed array is not addressable downstream and is skipped.
    ASSERT_EQ(3, data->GetNumberOfArrays());
    ASSERT_NE(nullptr, data->GetNormals());
    ASSERT_NE(nullptr, data->GetScalars());
    EXPECT_STREQ("Normals", data->GetNormals()->GetName());
    EXPECT_STREQ("Colors", data->GetScalars()->GetName());
    const vtkIdType kept[] = {2, 0};
    for (vtkIdType i = 0; i < 2; ++i) {
        for (int component = 0; component < 3; ++component) {
            EXPECT_DOUBLE_EQ(poly->GetPointData()->GetNormals()->GetComponent(
                                     kept[i], component),
                             data->GetNormals()->GetComponent(i, component));
            EXPECT_DOUBLE_EQ(poly->GetPointData()->GetScalars()->GetComponent(
                                     kept[i], component),
                             data->GetScalars()->GetComponent(i, component));
        }
    }
    auto* originals =
            vtkIdTypeArray::SafeDownCast(data->GetArray("vtkOriginalPointIds"));
    ASSERT_NE(nullptr, originals);
    ASSERT_EQ(2, originals->GetNumberOfTuples());
    EXPECT_EQ(102, originals->GetValue(0));
    EXPECT_EQ(100, originals->GetValue(1));
}

TEST(SelectionExporter, CellExtractionLeavesTheSourceMappingIntact) {
    auto poly = MakeAttributedTrianglePoly();
    const vtkIdType pointCount = poly->GetNumberOfPoints();
    const vtkIdType cellCount = poly->GetNumberOfCells();
    const int pointArrays = poly->GetPointData()->GetNumberOfArrays();
    const int cellArrays = poly->GetCellData()->GetNumberOfArrays();
    QVector<vtkIdType> mapping;
    auto* source = vtkIdTypeArray::SafeDownCast(
            poly->GetPointData()->GetArray("vtkOriginalPointIds"));
    ASSERT_NE(nullptr, source);
    for (vtkIdType i = 0; i < source->GetNumberOfTuples(); ++i)
        mapping.append(source->GetValue(i));

    auto extracted =
            Extracted(poly, IdSelection({0, 2}, cvSelectionData::CELLS));
    ASSERT_NE(nullptr, extracted.GetPointer());
    EXPECT_EQ(2, extracted->GetNumberOfCells());

    // vtkExtractSelection generates its own vtkOriginal*Ids. Running it on the
    // live representation would overwrite the mapping every other view and
    // the exporter itself resolve source IDs through.
    EXPECT_EQ(pointCount, poly->GetNumberOfPoints());
    EXPECT_EQ(cellCount, poly->GetNumberOfCells());
    EXPECT_EQ(pointArrays, poly->GetPointData()->GetNumberOfArrays());
    EXPECT_EQ(cellArrays, poly->GetCellData()->GetNumberOfArrays());
    auto* after = vtkIdTypeArray::SafeDownCast(
            poly->GetPointData()->GetArray("vtkOriginalPointIds"));
    ASSERT_NE(nullptr, after);
    ASSERT_EQ(mapping.size(), after->GetNumberOfTuples());
    for (int i = 0; i < mapping.size(); ++i)
        EXPECT_EQ(mapping[i], after->GetValue(i));
}

TEST(SelectionExporter, ExportRequiresANonEmptyMatchingAssociation) {
    auto poly = MakeAttributedPointPoly();
    const auto points = IdSelection({0}, cvSelectionData::POINTS);
    const auto cells = IdSelection({0}, cvSelectionData::CELLS);
    const cvSelectionData empty;
    auto cloud = MakeAttributedCloud();
    ASSERT_NE(nullptr, cloud);

    EXPECT_EQ(nullptr, cvSelectionExporter::exportToMesh(poly, points));
    EXPECT_EQ(nullptr, cvSelectionExporter::exportToPointCloud(poly, cells));
    EXPECT_EQ(nullptr, cvSelectionExporter::exportToMesh(poly, empty));
    EXPECT_EQ(nullptr, cvSelectionExporter::exportToPointCloud(poly, empty));
    EXPECT_EQ(nullptr, cvSelectionExporter::exportToMesh(nullptr, cells));
    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportToPointCloud(nullptr, points));

    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportFromSourceCloud(cloud.get(), cells));
    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportFromSourceCloud(cloud.get(), empty));
    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportFromSourceCloud(nullptr, points));
    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportFromSourceMesh(nullptr, cells));
}

TEST(SelectionExporter, SourceCloudExportPreservesPerPointAttributes) {
    auto cloud = MakeAttributedCloud();
    ASSERT_NE(nullptr, cloud);
    const auto selection = IdSelection({3, 1}, cvSelectionData::POINTS);
    std::unique_ptr<ccPointCloud> result(
            cvSelectionExporter::exportFromSourceCloud(cloud.get(), selection));
    ASSERT_NE(nullptr, result);
    ASSERT_EQ(2u, result->size());
    EXPECT_EQ(QString("Selection_2_points"), result->getName());
    ASSERT_TRUE(result->hasColors());
    ASSERT_TRUE(result->hasNormals());
    ASSERT_EQ(1, result->getNumberOfScalarFields());
    const auto* sourceSf = cloud->getScalarField(0);
    const auto* resultSf = result->getScalarField(0);
    ASSERT_NE(nullptr, sourceSf);
    ASSERT_NE(nullptr, resultSf);
    const unsigned kept[] = {3, 1};
    for (unsigned i = 0; i < 2; ++i) {
        ExpectSameVector(*cloud->getPoint(kept[i]), *result->getPoint(i));
        ExpectSameColor(cloud->getPointColor(kept[i]),
                        result->getPointColor(i));
        ExpectSameVector(cloud->getPointNormal(kept[i]),
                         result->getPointNormal(i));
        EXPECT_FLOAT_EQ(sourceSf->getValue(kept[i]), resultSf->getValue(i));
    }

    // Out-of-range IDs are dropped, not clamped; an all-invalid set fails.
    cvSelectionExporter::ExportOptions options;
    options.name = "picked";
    std::unique_ptr<ccPointCloud> partial(
            cvSelectionExporter::exportFromSourceCloud(
                    cloud.get(), IdSelection({1, 99}, cvSelectionData::POINTS),
                    options));
    ASSERT_NE(nullptr, partial);
    EXPECT_EQ(1u, partial->size());
    EXPECT_EQ(QString("picked"), partial->getName());
    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportFromSourceCloud(
                      cloud.get(), IdSelection({99}, cvSelectionData::POINTS)));
}

TEST(SelectionExporter, SourceMeshExportKeepsOnlyReferencedVertices) {
    auto vertices = std::make_unique<ccPointCloud>("mesh-vertices");
    ASSERT_TRUE(vertices->reserve(9));
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) vertices->addPoint(CCVector3(c, r, 0));
    auto mesh = std::make_unique<ccMesh>(vertices.get());
    mesh->addChild(vertices.release());
    ASSERT_TRUE(mesh->reserve(4));
    mesh->addTriangle(0, 1, 3);
    mesh->addTriangle(1, 4, 3);
    mesh->addTriangle(3, 4, 6);
    mesh->addTriangle(4, 7, 6);
    ASSERT_EQ(4u, mesh->size());

    std::unique_ptr<ccMesh> result(cvSelectionExporter::exportFromSourceMesh(
            mesh.get(), IdSelection({1}, cvSelectionData::CELLS)));
    ASSERT_NE(nullptr, result);
    EXPECT_EQ(1u, result->size());
    ASSERT_NE(nullptr, result->getAssociatedCloud());
    EXPECT_EQ(3u, result->getAssociatedCloud()->size());
    EXPECT_EQ(QString("Selection_1_triangles"), result->getName());
    const auto* triangle = result->getTriangleVertIndexes(0);
    ASSERT_NE(nullptr, triangle);
    ExpectSameVector(*mesh->getAssociatedCloud()->getPoint(1),
                     *result->getAssociatedCloud()->getPoint(triangle->i1));

    EXPECT_EQ(nullptr,
              cvSelectionExporter::exportFromSourceMesh(
                      mesh.get(), IdSelection({4}, cvSelectionData::CELLS)));
}

TEST(SelectionExporter, BatchExportSkipsEmptyAndForeignAssociations) {
    auto poly = MakeAttributedPointPoly();
    QList<cvSelectionData> selections;
    selections << IdSelection({0, 1}, cvSelectionData::POINTS)
               << cvSelectionData() << IdSelection({0}, cvSelectionData::CELLS);
    const auto clouds =
            cvSelectionExporter::batchExportToPointClouds(poly, selections);
    ASSERT_EQ(1, clouds.size());
    EXPECT_EQ(QString("Selection_001"), clouds.front()->getName());
    EXPECT_EQ(2u, clouds.front()->size());
    qDeleteAll(clouds);

    auto triangles = MakeAttributedTrianglePoly();
    QList<cvSelectionData> cellSelections;
    cellSelections << IdSelection({0}, cvSelectionData::POINTS)
                   << IdSelection({0, 1}, cvSelectionData::CELLS);
    const auto meshes =
            cvSelectionExporter::batchExportToMeshes(triangles, cellSelections);
    ASSERT_EQ(1, meshes.size());
    // The index follows the input position, so skipped rows leave a gap.
    EXPECT_EQ(QString("Selection_002"), meshes.front()->getName());
    qDeleteAll(meshes);

    EXPECT_TRUE(
            cvSelectionExporter::batchExportToPointClouds(poly, {}).isEmpty());
    EXPECT_TRUE(
            cvSelectionExporter::batchExportToMeshes(nullptr, cellSelections)
                    .isEmpty());
}

TEST(SelectionExporter, FileExportWritesTheSelectedSubsetUnderNumberedNames) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    auto poly = MakeAttributedPointPoly();
    const auto selection = IdSelection({0, 2}, cvSelectionData::POINTS);
    const QString path = dir.filePath("subset.bin");
    ASSERT_TRUE(cvSelectionExporter::exportToFile(poly, selection, path));
    EXPECT_TRUE(QFile::exists(path));
    EXPECT_LT(0, QFile(path).size());

    const QString pattern = dir.filePath("part_%1.bin");
    ASSERT_TRUE(
            cvSelectionExporter::exportNumbered(poly, selection, pattern, 7));
    EXPECT_TRUE(QFile::exists(dir.filePath("part_007.bin")));

    EXPECT_FALSE(cvSelectionExporter::exportToFile(poly, selection, QString()));
    EXPECT_FALSE(
            cvSelectionExporter::exportToFile(poly, cvSelectionData(), path));
    EXPECT_FALSE(cvSelectionExporter::exportToFile(nullptr, selection, path));
    EXPECT_FALSE(
            cvSelectionExporter::exportNumbered(poly, selection, QString(), 1));
    EXPECT_FALSE(cvSelectionExporter::exportNumbered(poly, cvSelectionData(),
                                                     pattern, 1));
}