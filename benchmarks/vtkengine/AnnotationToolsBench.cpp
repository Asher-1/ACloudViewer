// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkTransform.h>

#include <QTemporaryDir>
#include <algorithm>
#include <numeric>

#include "BenchmarkMetrics.h"
#include "Tools/AnnotationTools/Annotaion.h"
#include "Tools/Common/ecvTools.h"

namespace cloudViewer::benchmarks::vtkengine {
namespace {
vtkSmartPointer<vtkPoints> MakeAnnotationPoints(int count) {
    auto points = vtkSmartPointer<vtkPoints>::New();
    for (int i = 0; i < count; ++i)
        points->InsertNextPoint((i * 17 % 101) * .1, (i * 31 % 103) * .1,
                                (i * 13 % 107) * .1);
    return points;
}
void BM_Annotation3D_ComputeOBB(benchmark::State& state) {
    const int count = state.range(0);
    auto points = MakeAnnotationPoints(count);
    std::vector<int> slice(count);
    std::iota(slice.begin(), slice.end(), 0);
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        double p1[3], p2[3];
        Annotation::ComputeOBB(points, slice, p1, p2);
        benchmark::DoNotOptimize(p1);
        benchmark::DoNotOptimize(p2);
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Annotation3D_CreateTransformBoxLabel(benchmark::State& state) {
    const int count = state.range(0);
    auto points = MakeAnnotationPoints(count);
    std::vector<int> slice(count);
    std::iota(slice.begin(), slice.end(), 0);
    vtkNew<vtkTransform> transform;
    transform->PostMultiply();
    transform->RotateY(20);
    transform->Translate(1, 2, 3);
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        {
            Annotation annotation(points, slice, "car");
            annotation.applyTransform(transform);
            auto label = annotation.getBoxLabel();
            benchmark::DoNotOptimize(label);
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Annotation3D_CollectionSaveLoad(benchmark::State& state) {
    QTemporaryDir directory;
    if (!directory.isValid()) {
        state.SkipWithError("Cannot create annotation temporary directory");
        return;
    }
    const int count = state.range(0);
    const auto filename = directory.filePath("boxes.txt").toStdString();
    Annotaions annotations;
    for (int i = 0; i < count; ++i) {
        const double p1[] = {double(i), 0, 0};
        const double p2[] = {double(i + 1), 2, 3};
        annotations.add(new Annotation(BoxLabel(p1, p2, "car")));
    }
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        annotations.saveAnnotations(filename, 1);
        annotations.loadAnnotations(filename, 1);
        if (annotations.getSize() != size_t(count))
            state.SkipWithError("Annotation round trip changed the box count");
        benchmark::DoNotOptimize(annotations);
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
void BM_Annotation3D_PickSliceAlgebra(benchmark::State& state) {
    const int count = state.range(0);
    std::vector<int> first(count), second(count);
    // Reverse and rotate give deterministic unsorted, overlapping slices.
    std::iota(first.rbegin(), first.rend(), 0);
    std::iota(second.begin(), second.end(), count / 2);
    std::rotate(second.begin(), second.begin() + count / 3, second.end());
    std::vector<double> samples;
    for (auto _ : state) {
        const auto start = Clock::now();
        {
            auto a = first;
            auto b = second;
            auto joined = ecvTools::UnionVector(a, b);
            a = first;
            b = second;
            auto intersection = ecvTools::IntersectionVector(a, b);
            a = first;
            b = second;
            auto difference = ecvTools::DiffVector(a, b);
            benchmark::DoNotOptimize(joined);
            benchmark::DoNotOptimize(intersection);
            benchmark::DoNotOptimize(difference);
        }
        samples.push_back(Milliseconds(start));
    }
    RecordSamples(state, samples, count);
}
BENCHMARK(BM_Annotation3D_ComputeOBB)->Arg(1000)->Arg(50000)->UseRealTime();
BENCHMARK(BM_Annotation3D_CreateTransformBoxLabel)
        ->Arg(1000)
        ->Arg(10000)
        ->UseRealTime();
BENCHMARK(BM_Annotation3D_CollectionSaveLoad)->Arg(50)->Arg(250)->UseRealTime();
BENCHMARK(BM_Annotation3D_PickSliceAlgebra)
        ->Arg(10000)
        ->Arg(100000)
        ->UseRealTime();
}  // namespace
}  // namespace cloudViewer::benchmarks::vtkengine
