// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/core/nns/NearestNeighborSearch.h"

#include <benchmark/benchmark.h>

#include <cmath>
#include <tuple>

#include "benchmarks/benchmark_utilities/Rand.h"
#include "cloudViewer/core/CUDAUtils.h"
#include "cloudViewer/core/Dtype.h"
#include "cloudViewer/core/Tensor.h"

namespace cloudViewer {
namespace benchmarks {
namespace nns {

namespace {

void DeviceSync(const core::Device& device) { core::cuda::Synchronize(device); }

/// Ball radius in [0,1]^3 with roughly k points expected inside (uniform).
double RadiusForExpectedK(int64_t num_points, int k) {
    constexpr double kPi = 3.14159265358979323846;
    if (num_points <= 0 || k <= 0) {
        return 0.1;
    }
    const double frac =
            static_cast<double>(k) / static_cast<double>(num_points);
    return std::cbrt((3.0 * frac) / (4.0 * kPi));
}

}  // namespace

void NNS_KnnBuild(benchmark::State& state,
                  int64_t num_points,
                  const core::Device& device) {
    const core::Tensor points = benchmarks::Rand(
            {num_points, 3}, 42, {0.0, 1.0}, core::Float32, device);
    {
        core::nns::NearestNeighborSearch nns(points);
        if (!nns.KnnIndex()) {
            state.SkipWithError("Nearest-neighbor index build failed");
            return;
        }
        DeviceSync(device);
    }

    for (auto _ : state) {
        core::nns::NearestNeighborSearch nns(points);
        nns.KnnIndex();
        DeviceSync(device);
    }
    state.SetItemsProcessed(state.iterations() * num_points);
}

void NNS_KnnSearch(benchmark::State& state,
                   int64_t num_points,
                   int64_t num_queries,
                   int knn,
                   const core::Device& device) {
    const core::Tensor points = benchmarks::Rand(
            {num_points, 3}, 42, {0.0, 1.0}, core::Float32, device);
    const core::Tensor queries = benchmarks::Rand(
            {num_queries, 3}, 43, {0.0, 1.0}, core::Float32, device);
    core::nns::NearestNeighborSearch nns(points);
    if (!nns.KnnIndex()) {
        state.SkipWithError("Nearest-neighbor index build failed");
        return;
    }
    {
        auto result = nns.KnnSearch(queries, knn);
        DeviceSync(device);
        const auto& indices = std::get<0>(result);
        const auto& distances = std::get<1>(result);
        if (indices.GetShape() != core::SizeVector{num_queries, knn} ||
            indices.NumElements() != distances.NumElements() ||
            !distances.IsFinite().All().Item<bool>()) {
            state.SkipWithError("Invalid nearest-neighbor search output");
            return;
        }
    }
    for (auto _ : state) {
        auto result = nns.KnnSearch(queries, knn);
        benchmark::DoNotOptimize(result);
        DeviceSync(device);
    }
    state.SetItemsProcessed(state.iterations() * num_queries);
}

void NNS_FrsBuild(benchmark::State& state,
                  int64_t num_points,
                  int knn_hint,
                  const core::Device& device) {
    const core::Tensor points = benchmarks::Rand(
            {num_points, 3}, 44, {0.0, 1.0}, core::Float32, device);
    const double radius = RadiusForExpectedK(num_points, knn_hint);
    {
        core::nns::NearestNeighborSearch nns(points);
        if (!nns.FixedRadiusIndex(radius)) {
            state.SkipWithError("Nearest-neighbor index build failed");
            return;
        }
        DeviceSync(device);
    }

    for (auto _ : state) {
        core::nns::NearestNeighborSearch nns(points);
        nns.FixedRadiusIndex(radius);
        DeviceSync(device);
    }
    state.SetItemsProcessed(state.iterations() * num_points);
}

void NNS_FrsSearch(benchmark::State& state,
                   int64_t num_points,
                   int64_t num_queries,
                   int knn_hint,
                   const core::Device& device) {
    const core::Tensor points = benchmarks::Rand(
            {num_points, 3}, 45, {0.0, 1.0}, core::Float32, device);
    const core::Tensor queries = benchmarks::Rand(
            {num_queries, 3}, 46, {0.0, 1.0}, core::Float32, device);
    const double radius = RadiusForExpectedK(num_points, knn_hint);
    core::nns::NearestNeighborSearch nns(points);
    if (!nns.FixedRadiusIndex(radius)) {
        state.SkipWithError("Nearest-neighbor index build failed");
        return;
    }
    {
        auto result = nns.FixedRadiusSearch(queries, radius);
        DeviceSync(device);
        const auto& indices = std::get<0>(result);
        const auto& distances = std::get<1>(result);
        if (std::get<2>(result).NumElements() != num_queries + 1 ||
            indices.NumElements() != distances.NumElements() ||
            !distances.IsFinite().All().Item<bool>()) {
            state.SkipWithError("Invalid nearest-neighbor search output");
            return;
        }
    }
    for (auto _ : state) {
        auto result = nns.FixedRadiusSearch(queries, radius);
        benchmark::DoNotOptimize(result);
        DeviceSync(device);
    }
    state.SetItemsProcessed(state.iterations() * num_queries);
}

void NNS_HybridBuild(benchmark::State& state,
                     int64_t num_points,
                     int max_knn,
                     const core::Device& device) {
    const core::Tensor points = benchmarks::Rand(
            {num_points, 3}, 47, {0.0, 1.0}, core::Float32, device);
    const double radius = RadiusForExpectedK(num_points, max_knn);
    {
        core::nns::NearestNeighborSearch nns(points);
        if (!nns.HybridIndex(radius)) {
            state.SkipWithError("Nearest-neighbor index build failed");
            return;
        }
        DeviceSync(device);
    }

    for (auto _ : state) {
        core::nns::NearestNeighborSearch nns(points);
        nns.HybridIndex(radius);
        DeviceSync(device);
    }
    state.SetItemsProcessed(state.iterations() * num_points);
}

void NNS_HybridSearch(benchmark::State& state,
                      int64_t num_points,
                      int64_t num_queries,
                      int max_knn,
                      const core::Device& device) {
    const core::Tensor points = benchmarks::Rand(
            {num_points, 3}, 48, {0.0, 1.0}, core::Float32, device);
    const core::Tensor queries = benchmarks::Rand(
            {num_queries, 3}, 49, {0.0, 1.0}, core::Float32, device);
    const double radius = RadiusForExpectedK(num_points, max_knn);
    core::nns::NearestNeighborSearch nns(points);
    if (!nns.HybridIndex(radius)) {
        state.SkipWithError("Nearest-neighbor index build failed");
        return;
    }
    {
        auto result = nns.HybridSearch(queries, radius, max_knn);
        DeviceSync(device);
        const auto& indices = std::get<0>(result);
        const auto& distances = std::get<1>(result);
        if (std::get<2>(result).NumElements() != num_queries ||
            indices.GetShape() != core::SizeVector{num_queries, max_knn} ||
            indices.NumElements() != distances.NumElements() ||
            !distances.IsFinite().All().Item<bool>()) {
            state.SkipWithError("Invalid nearest-neighbor search output");
            return;
        }
    }
    for (auto _ : state) {
        auto result = nns.HybridSearch(queries, radius, max_knn);
        benchmark::DoNotOptimize(result);
        DeviceSync(device);
    }
    state.SetItemsProcessed(state.iterations() * num_queries);
}

#define ENUM_NNS_DEVICE(DEVICE, TAG)                                           \
    BENCHMARK_CAPTURE(NNS_KnnBuild, TAG##_10000, 10000, DEVICE)                \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_KnnSearch, TAG##_10000_k8, 10000, 1000, 8, DEVICE)   \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_KnnSearch, TAG##_10000_k32, 10000, 1000, 32, DEVICE) \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_FrsBuild, TAG##_10000, 10000, 8, DEVICE)             \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_FrsSearch, TAG##_10000_k8, 10000, 1000, 8, DEVICE)   \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_FrsSearch, TAG##_10000_k32, 10000, 1000, 32, DEVICE) \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_HybridBuild, TAG##_10000, 10000, 8, DEVICE)          \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_HybridSearch, TAG##_10000_k8, 10000, 1000, 8,        \
                      DEVICE)                                                  \
            ->UseRealTime();                                                   \
    BENCHMARK_CAPTURE(NNS_HybridSearch, TAG##_10000_k32, 10000, 1000, 32,      \
                      DEVICE)                                                  \
            ->UseRealTime();

ENUM_NNS_DEVICE(core::Device("CPU:0"), CPU)
#ifdef BUILD_CUDA_MODULE
ENUM_NNS_DEVICE(core::Device("CUDA:0"), CUDA)
#endif
}  // namespace nns
}  // namespace benchmarks
}  // namespace cloudViewer
