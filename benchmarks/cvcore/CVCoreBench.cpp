// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <cmath>
#include <cstdint>
#include <memory>

#include "CVPointCloud.h"
#include "CloudSamplingTools.h"
#include "DgmOctree.h"
#include "DgmOctreeReferenceCloud.h"
#include "DistanceComputationTools.h"
#include "GeometricalAnalysisTools.h"
#include "Neighbourhood.h"
#include "ReferenceCloud.h"

namespace cloudViewer {
namespace benchmarks {
namespace {

// Exact planar z keeps the translated-cloud distance independently verifiable.
// A fixed integer sequence jitters the regular grid without library RNG drift.
std::unique_ptr<PointCloud> Plane(unsigned count, float z = 0) {
    auto cloud = std::make_unique<PointCloud>();
    if (!cloud->reserve(count)) return nullptr;
    const unsigned side = static_cast<unsigned>(std::ceil(std::sqrt(count)));
    uint32_t seed = 42;
    for (unsigned i = 0; i < count; ++i) {
        seed = 1664525u * seed + 1013904223u;
        const float jitter = (seed & 1023) / 1024.0f * 0.1f;
        cloud->addPoint(CCVector3((i % side + jitter) / side,
                                  (i / side + jitter) / side, z));
    }
    return cloud;
}

std::unique_ptr<PointCloud> TiltedPlane(unsigned count,
                                        float normal_offset = 0.0f) {
    auto cloud = Plane(count);
    if (!cloud) return nullptr;
    const float shift = normal_offset / std::sqrt(1.5f);
    for (unsigned i = 0; i < count; ++i) {
        const CCVector3 point = *cloud->getPoint(i);
        cloud->setPoint(
                i, CCVector3(point.x - 0.5f * shift, point.y - 0.5f * shift,
                             0.5f * point.x + 0.5f * point.y + shift));
    }
    return cloud;
}

bool Build(benchmark::State& state, DgmOctree& octree, unsigned count) {
    if (octree.build() <= 0 || octree.getNumberOfProjectedPoints() != count) {
        state.SkipWithError("Octree did not project every input point");
        return false;
    }
    return true;
}

int Neighbors(DgmOctree& octree,
              const CCVector3& point,
              DgmOctree::NearestNeighboursSearchStruct& search) {
    search = DgmOctree::NearestNeighboursSearchStruct();
    search.queryPoint = point;
    search.level =
            octree.findBestLevelForAGivenNeighbourhoodSizeExtraction(.025f);
    octree.getTheCellPosWhichIncludesThePoint(&point, search.cellPos,
                                              search.level);
    octree.computeCellCenter(search.cellPos, search.level, search.cellCenter);
    return octree.findNeighborsInASphereStartingFromCell(search, .025);
}

void BM_CVCore_OctreeBuild(benchmark::State& state) {
    auto cloud = Plane(state.range(0));
    if (!cloud) {
        state.SkipWithError("Point allocation failed");
        return;
    }
    {
        DgmOctree warmup(cloud.get());
        if (!Build(state, warmup, cloud->size())) return;
    }
    for (auto _ : state) {
        DgmOctree octree(cloud.get());
        benchmark::DoNotOptimize(octree.build());
    }
    state.SetItemsProcessed(state.iterations() * cloud->size());
}

void BM_CVCore_OctreeRadiusSearch(benchmark::State& state) {
    auto cloud = Plane(state.range(0));
    if (!cloud) {
        state.SkipWithError("Point allocation failed");
        return;
    }
    DgmOctree octree(cloud.get());
    if (!Build(state, octree, cloud->size())) return;
    auto query = [&]() {
        int total = 0;
        for (unsigned i = 0; i < 256; ++i) {
            DgmOctree::NearestNeighboursSearchStruct search;
            total += Neighbors(
                    octree, *cloud->getPoint(i * 193 % cloud->size()), search);
        }
        return total;
    };
    if (query() <= 0) {
        state.SkipWithError("Radius search returned no neighbors");
        return;
    }
    for (auto _ : state) benchmark::DoNotOptimize(query());
    state.SetItemsProcessed(state.iterations() * 256);
}

void Subsample(benchmark::State& state, bool spatial) {
    auto cloud = Plane(state.range(0));
    if (!cloud) {
        state.SkipWithError("Point allocation failed");
        return;
    }
    DgmOctree octree(cloud.get());
    if (!Build(state, octree, cloud->size())) return;
    auto sample = [&]() {
        return std::unique_ptr<ReferenceCloud>(
                spatial ? CloudSamplingTools::resampleCloudSpatially(
                                  cloud.get(), .01f,
                                  CloudSamplingTools::SFModulationParams(),
                                  &octree)
                        : CloudSamplingTools::subsampleCloudWithOctreeAtLevel(
                                  cloud.get(), 6,
                                  CloudSamplingTools::
                                          NEAREST_POINT_TO_CELL_CENTER,
                                  nullptr, &octree));
    };
    {
        auto out = sample();
        if (!out || out->size() == 0 || out->size() > cloud->size()) {
            state.SkipWithError("Invalid subsample size");
            return;
        }
    }
    for (auto _ : state) {
        auto out = sample();
        benchmark::DoNotOptimize(out.get());
    }
    state.SetItemsProcessed(state.iterations() * cloud->size());
}
void BM_CVCore_SubsampleOctree(benchmark::State& state) {
    Subsample(state, false);
}
void BM_CVCore_SubsampleSpatial(benchmark::State& state) {
    Subsample(state, true);
}

void BM_CVCore_LocalPlaneNormals(benchmark::State& state) {
    auto cloud = Plane(state.range(0));
    if (!cloud) {
        state.SkipWithError("Point allocation failed");
        return;
    }
    DgmOctree octree(cloud.get());
    if (!Build(state, octree, cloud->size())) return;
    auto normals = [&](bool verify) {
        for (unsigned i = 0; i < 2000; ++i) {
            DgmOctree::NearestNeighboursSearchStruct search;
            const int count = Neighbors(
                    octree, *cloud->getPoint(i * 193 % cloud->size()), search);
            if (count < 3) return false;
            DgmOctreeReferenceCloud neighbors(&search.pointsInNeighbourhood,
                                              count);
            Neighbourhood neighborhood(&neighbors);
            const auto* plane = neighborhood.getLSPlane();
            if (!plane) return false;
            if (verify) {
                const double norm =
                        std::sqrt(plane[0] * plane[0] + plane[1] * plane[1] +
                                  plane[2] * plane[2]);
                if (!std::isfinite(norm) || std::abs(norm - 1) > 1e-4 ||
                    std::abs(plane[2]) <= .5)
                    return false;
            }
            benchmark::DoNotOptimize(plane);
        }
        return true;
    };
    if (!normals(true)) {
        state.SkipWithError("Invalid local plane normal");
        return;
    }
    for (auto _ : state) benchmark::DoNotOptimize(normals(false));
    state.SetItemsProcessed(state.iterations() * 2000);
}

void BM_CVCore_GeometricalCurvature(benchmark::State& state) {
    auto cloud = Plane(state.range(0));
    if (!cloud || !cloud->enableScalarField()) {
        state.SkipWithError("Point/scalar allocation failed");
        return;
    }
    DgmOctree octree(cloud.get());
    if (!Build(state, octree, cloud->size())) return;
    auto compute = [&]() {
        return GeometricalAnalysisTools::ComputeCharactersitic(
                GeometricalAnalysisTools::Curvature, Neighbourhood::MEAN_CURV,
                cloud.get(), .025f, nullptr, nullptr, &octree);
    };
    if (compute() != GeometricalAnalysisTools::NoError) {
        state.SkipWithError("Curvature computation failed");
        return;
    }
    for (unsigned i = 0; i < cloud->size(); ++i) {
        if (!std::isfinite(cloud->getPointScalarValue(i))) {
            state.SkipWithError("Non-finite curvature");
            return;
        }
    }
    for (auto _ : state) benchmark::DoNotOptimize(compute());
    state.SetItemsProcessed(state.iterations() * cloud->size());
}

void BM_CVCore_Cloud2CloudDistance(benchmark::State& state) {
    auto cloud = TiltedPlane(state.range(0), 0.0f);
    auto reference = TiltedPlane(state.range(0), 0.05f);
    if (!cloud || !reference || !cloud->enableScalarField()) {
        state.SkipWithError("Point/scalar allocation failed");
        return;
    }
    DistanceComputationTools::Cloud2CloudDistancesComputationParams params;
    params.multiThread = false;
    auto compute = [&]() {
        return DistanceComputationTools::computeCloud2CloudDistances(
                cloud.get(), reference.get(), params);
    };
    if (compute() !=
        DistanceComputationTools::DISTANCE_COMPUTATION_RESULTS::SUCCESS) {
        state.SkipWithError("Cloud distance computation failed");
        return;
    }
    double mean = 0;
    for (unsigned i = 0; i < cloud->size(); ++i)
        mean += cloud->getPointScalarValue(i);
    mean /= cloud->size();
    if (!std::isfinite(mean) || std::abs(mean - 0.05) > 0.002) {
        state.SkipWithError("Mean distance differs from 0.05");
        return;
    }
    for (auto _ : state) benchmark::DoNotOptimize(compute());
    state.SetItemsProcessed(state.iterations() * cloud->size());
}

BENCHMARK(BM_CVCore_OctreeBuild)->Arg(50000)->Arg(200000)->UseRealTime();
BENCHMARK(BM_CVCore_OctreeRadiusSearch)->Arg(50000)->Arg(200000)->UseRealTime();
BENCHMARK(BM_CVCore_SubsampleOctree)->Arg(50000)->Arg(200000)->UseRealTime();
BENCHMARK(BM_CVCore_SubsampleSpatial)->Arg(50000)->UseRealTime();
BENCHMARK(BM_CVCore_LocalPlaneNormals)->Arg(50000)->UseRealTime();
BENCHMARK(BM_CVCore_GeometricalCurvature)->Arg(50000)->UseRealTime();
BENCHMARK(BM_CVCore_Cloud2CloudDistance)->Arg(20000)->Arg(50000)->UseRealTime();
}  // namespace
}  // namespace benchmarks
}  // namespace cloudViewer
