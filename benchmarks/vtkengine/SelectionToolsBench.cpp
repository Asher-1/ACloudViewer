// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <ecvPointCloud.h>
#include <vtkActor.h>
#include <vtkCellArray.h>
#include <vtkDoubleArray.h>
#include <vtkIdTypeArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkRenderer.h>

#include <memory>

#include "BenchmarkMetrics.h"
#include "Tools/SelectionTools/cvSelectionAlgebra.h"
#include "Tools/SelectionTools/cvSelectionExporter.h"
#include "Tools/SelectionTools/cvSelectionHighlighter.h"
#include "Tools/SelectionTools/cvSelectionPipeline.h"
#include "VTKExtensions/InteractionStyle/vtkCustomInteractorStyle.h"
#include "Visualization/VtkVis.h"

namespace cloudViewer::benchmarks::vtkengine {
namespace {
vtkSmartPointer<vtkPolyData> MakePointCloudPoly(int count) {
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    vtkNew<vtkPoints> points;
    vtkNew<vtkCellArray> vertices;
    vtkNew<vtkDoubleArray> values;
    vtkNew<vtkIdTypeArray> originals;
    values->SetName("intensity");
    originals->SetName("vtkOriginalPointIds");
    for (vtkIdType i = 0; i < count; ++i) {
        points->InsertNextPoint(i % 100, (i / 100) % 100, i / 10000);
        vertices->InsertNextCell(1, &i);
        values->InsertNextValue(i % 100);
        originals->InsertNextValue(i);
    }
    poly->SetPoints(points);
    poly->SetVerts(vertices);
    poly->GetPointData()->AddArray(values);
    poly->GetPointData()->AddArray(originals);
    return poly;
}
vtkSmartPointer<vtkPolyData> MakeTriangleGrid(int side) {
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    vtkNew<vtkPoints> points;
    vtkNew<vtkCellArray> cells;
    for (int y = 0; y <= side; ++y)
        for (int x = 0; x <= side; ++x) points->InsertNextPoint(x, y, 0);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            vtkIdType a = y * (side + 1) + x;
            vtkIdType first[] = {a, a + 1, a + side + 1};
            vtkIdType second[] = {a + 1, a + side + 2, a + side + 1};
            cells->InsertNextCell(3, first);
            cells->InsertNextCell(3, second);
        }
    }
    poly->SetPoints(points);
    poly->SetPolys(cells);
    poly->BuildLinks();
    return poly;
}
std::unique_ptr<ccPointCloud> MakeAttributedCloud(int count) {
    auto cloud = std::make_unique<ccPointCloud>("benchmark source");
    if (!cloud->reserve(count) || !cloud->reserveTheRGBTable() ||
        !cloud->reserveTheNormsTable())
        throw std::runtime_error("Cannot allocate attributed benchmark cloud");
    for (int i = 0; i < count; ++i) {
        cloud->addPoint(CCVector3(i % 100, (i / 100) % 100, i / 10000));
        cloud->addRGBColor(i % 256, (i * 3) % 256, (i * 7) % 256);
        cloud->addNorm(CCVector3(0, 0, 1));
    }
    const int field = cloud->addScalarField("intensity");
    if (field < 0) throw std::runtime_error("Cannot allocate scalar field");
    cloud->setCurrentScalarField(field);
    for (int i = 0; i < count; ++i) cloud->setPointScalarValue(i, i % 100);
    return cloud;
}
cvSelectionData MakeIdSelection(int count,
                                int offset = 0,
                                cvSelectionData::FieldAssociation association =
                                        cvSelectionData::POINTS) {
    QVector<qint64> ids;
    ids.reserve(count);
    for (int i = 0; i < count; ++i) ids.append(i + offset);
    return cvSelectionData(ids, association);
}
cvSelectionData Qualify(cvSelectionData selection,
                        vtkActor* actor,
                        vtkPolyData* poly) {
    cvActorSelectionInfo info;
    info.actor = actor;
    info.polyData = poly;
    info.sourceId = "benchmark-source";
    info.sourceIds = selection.ids();
    info.selectedIds = info.sourceIds;
    selection.addActorInfo(info);
    return selection;
}
using Algebra = cvSelectionData (*)(const cvSelectionData&,
                                    const cvSelectionData&);
void MeasureAlgebra(benchmark::State& state, Algebra operation) {
    const int count = state.range(0);
    const auto a = MakeIdSelection(count);
    const auto b = MakeIdSelection(count, count / 2);
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        {
            auto result = operation(a, b);
            benchmark::DoNotOptimize(result);
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Selection_Union(benchmark::State& state) {
    MeasureAlgebra(state, cvSelectionAlgebra::unionOf);
}
void BM_Selection_Intersection(benchmark::State& state) {
    MeasureAlgebra(state, cvSelectionAlgebra::intersectionOf);
}
void BM_Selection_Difference(benchmark::State& state) {
    MeasureAlgebra(state, cvSelectionAlgebra::differenceOf);
}
void BM_Selection_SymmetricDifference(benchmark::State& state) {
    MeasureAlgebra(state, cvSelectionAlgebra::symmetricDifferenceOf);
}
void BM_Selection_Complement(benchmark::State& state) {
    const int count = state.range(0);
    auto poly = MakePointCloudPoly(count);
    auto selection = MakeIdSelection(count / 4);
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        {
            auto result = cvSelectionAlgebra::complementOf(poly, selection);
            benchmark::DoNotOptimize(result);
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Selection_GrowShrink(benchmark::State& state) {
    auto poly = MakeTriangleGrid(state.range(0));
    auto selection = MakeIdSelection(800, 800, cvSelectionData::CELLS);
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        {
            auto grown = cvSelectionAlgebra::growSelection(poly, selection,
                                                           state.range(1));
            auto result = cvSelectionAlgebra::shrinkSelection(poly, grown,
                                                              state.range(1));
            benchmark::DoNotOptimize(result);
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, poly->GetNumberOfCells());
}
enum class Filter { Attribute, Bounds, Distance, Extract, Export };
void MeasureFilter(benchmark::State& state, Filter operation) {
    const int count = state.range(0);
    auto poly = MakePointCloudPoly(count);
    auto selection = MakeIdSelection(operation == Filter::Extract ||
                                                     operation == Filter::Export
                                             ? count / 4
                                             : count);
    auto cloud =
            operation == Filter::Export ? MakeAttributedCloud(count) : nullptr;
    cvSelectionFilter filter;
    const double bounds[] = {20, 80, 20, 80, 0, 10};
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        switch (operation) {
            case Filter::Attribute: {
                auto result = filter.filterByAttributeRange(
                        poly, selection, "intensity", 25, 75);
                benchmark::DoNotOptimize(result);
                break;
            }
            case Filter::Bounds: {
                auto result =
                        filter.filterByBoundingBox(poly, selection, bounds);
                benchmark::DoNotOptimize(result);
                break;
            }
            case Filter::Distance: {
                auto result = filter.filterByDistanceFromPoint(
                        poly, selection, 50, 50, 0, 10, 40);
                benchmark::DoNotOptimize(result);
                break;
            }
            case Filter::Extract: {
                vtkSmartPointer<vtkPolyData> result;
                result.TakeReference(
                        cvSelectionExporter::extractSelection(poly, selection));
                benchmark::DoNotOptimize(result);
                if (!result) state.SkipWithError("Selection extraction failed");
                break;
            }
            case Filter::Export: {
                std::unique_ptr<ccPointCloud> result(
                        cvSelectionExporter::exportFromSourceCloud(cloud.get(),
                                                                   selection));
                benchmark::DoNotOptimize(result);
                if (!result) state.SkipWithError("Source cloud export failed");
                break;
            }
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Selection_FilterAttributeRange(benchmark::State& state) {
    MeasureFilter(state, Filter::Attribute);
}
void BM_Selection_FilterBoundingBox(benchmark::State& state) {
    MeasureFilter(state, Filter::Bounds);
}
void BM_Selection_FilterDistance(benchmark::State& state) {
    MeasureFilter(state, Filter::Distance);
}
void BM_Selection_ExtractPolyData(benchmark::State& state) {
    MeasureFilter(state, Filter::Extract);
}
void BM_Selection_ExportFromSourceCloud(benchmark::State& state) {
    MeasureFilter(state, Filter::Export);
}
void BM_Selection_HighlightOverlayBuild(benchmark::State& state,
                                        bool cacheHit) {
    const int count = state.range(0);
    auto poly = MakePointCloudPoly(count * 2);
    vtkNew<vtkActor> actor;
    auto selection = Qualify(MakeIdSelection(count), actor, poly);
    cvSelectionHighlighter::buildSelectionOverlay(selection);
    std::vector<double> samples;
    int offset = 1;
    for (auto _ : state) {
        const auto start = Clock::now();
        // Changing the selected IDs avoids the owner's bounded overlay cache.
        if (!cacheHit)
            selection = Qualify(MakeIdSelection(count, offset++ % count), actor,
                                poly);
        {
            auto result =
                    cvSelectionHighlighter::buildSelectionOverlay(selection);
            benchmark::DoNotOptimize(result);
            if (!result || result->GetNumberOfPoints() == 0)
                state.SkipWithError("Selection overlay is empty");
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Selection_ResolveAcrossViews(benchmark::State& state) {
    const int count = state.range(0);
    vtkNew<vtkRenderer> ra, rb;
    vtkNew<vtkRenderWindow> wa, wb;
    wa->AddRenderer(ra);
    wb->AddRenderer(rb);
    vtkNew<VTKExtensions::vtkCustomInteractorStyle> sa, sb;
    Visualization::VtkVis va(ra, wa, sa), vb(rb, wb, sb);
    auto pa = MakePointCloudPoly(count);
    auto pb = MakePointCloudPoly(count);
    va.addPointCloud(pa, "benchmark-source");
    vb.addPointCloud(pb, "benchmark-source");
    auto selection = Qualify(MakeIdSelection(count),
                             va.getActorById("benchmark-source"), pa);
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        {
            auto a = cvSelectionPipeline::resolveSelectionForView(selection,
                                                                  &va);
            auto b = cvSelectionPipeline::resolveSelectionForView(selection,
                                                                  &vb);
            benchmark::DoNotOptimize(a);
            benchmark::DoNotOptimize(b);
            if (a.isEmpty() || b.isEmpty())
                state.SkipWithError("Cross-view selection resolution failed");
        }
        samples.push_back(Milliseconds(start));
    }
    state.counters["views"] = 2;
    RecordSamples(state, samples, count * 2);
}

BENCHMARK(BM_Selection_Union)->Arg(10000)->Arg(100000)->UseRealTime();
BENCHMARK(BM_Selection_Intersection)->Arg(10000)->Arg(100000)->UseRealTime();
BENCHMARK(BM_Selection_Difference)->Arg(10000)->Arg(100000)->UseRealTime();
BENCHMARK(BM_Selection_SymmetricDifference)
        ->Arg(10000)
        ->Arg(100000)
        ->UseRealTime();
BENCHMARK(BM_Selection_Complement)->Arg(10000)->Arg(100000)->UseRealTime();
BENCHMARK(BM_Selection_GrowShrink)->Args({40, 1})->Args({40, 2})->UseRealTime();
BENCHMARK(BM_Selection_FilterAttributeRange)
        ->Arg(10000)
        ->Arg(100000)
        ->UseRealTime();
BENCHMARK(BM_Selection_FilterBoundingBox)
        ->Arg(10000)
        ->Arg(100000)
        ->UseRealTime();
BENCHMARK(BM_Selection_FilterDistance)->Arg(10000)->Arg(100000)->UseRealTime();
BENCHMARK(BM_Selection_ExtractPolyData)->Arg(10000)->Arg(100000)->UseRealTime();
BENCHMARK(BM_Selection_ExportFromSourceCloud)
        ->Arg(10000)
        ->Arg(100000)
        ->UseRealTime();
BENCHMARK_CAPTURE(BM_Selection_HighlightOverlayBuild, CacheMiss, false)
        ->Arg(1000)
        ->Arg(10000)
        ->UseRealTime();
BENCHMARK_CAPTURE(BM_Selection_HighlightOverlayBuild, CacheHit, true)
        ->Arg(1000)
        ->Arg(10000)
        ->UseRealTime();
BENCHMARK(BM_Selection_ResolveAcrossViews)
        ->Arg(1000)
        ->Arg(10000)
        ->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::vtkengine
