// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <Eigen/Geometry>
#include <vector>

#include "geometry/triangulation.h"

namespace cloudViewer::benchmarks {
namespace {

void BM_TriangulateTwoView(benchmark::State& state) {
    Eigen::Matrix3x4d first = Eigen::Matrix3x4d::Identity();
    Eigen::Matrix3x4d second = first;
    second(0, 3) = -1;
    std::vector<Eigen::Vector2d> points1, points2;
    std::vector<Eigen::Vector3d> truth;
    for (int64_t i = 0; i < state.range(0); ++i) {
        truth.emplace_back(0.1 + i * 0.001, 0.2, 4.0);
        const Eigen::Vector3d p1 = first * truth.back().homogeneous();
        const Eigen::Vector3d p2 = second * truth.back().homogeneous();
        points1.emplace_back(p1.hnormalized());
        points2.emplace_back(p2.hnormalized());
    }
    const auto check =
            colmap::TriangulatePoints(first, second, points1, points2);
    for (size_t i = 0; i < truth.size(); ++i) {
        if (!check[i].allFinite() || (check[i] - truth[i]).norm() > 1e-9) {
            state.SkipWithError("Two-view triangulation changed geometry");
            return;
        }
    }
    for (auto _ : state) {
        const auto points =
                colmap::TriangulatePoints(first, second, points1, points2);
        benchmark::DoNotOptimize(points.data());
    }
    state.SetItemsProcessed(state.iterations() * state.range(0));
}

void BM_TriangulateMultiView(benchmark::State& state) {
    std::vector<Eigen::Matrix3x4d> poses;
    std::vector<Eigen::Vector2d> observations;
    const Eigen::Vector3d truth(0.1, 0.2, 4.0);
    for (int64_t i = 0; i < state.range(0); ++i) {
        Eigen::Matrix3x4d pose = Eigen::Matrix3x4d::Identity();
        pose(0, 3) = -0.2 * i;
        poses.push_back(pose);
        const Eigen::Vector3d projected = pose * truth.homogeneous();
        observations.emplace_back(projected.hnormalized());
    }
    Eigen::Vector3d point;
    if (!colmap::TriangulateMultiViewPoint(poses, observations, &point) ||
        !point.allFinite() || (point - truth).norm() > 1e-9) {
        state.SkipWithError("Multi-view triangulation changed geometry");
        return;
    }
    for (auto _ : state) {
        const bool valid =
                colmap::TriangulateMultiViewPoint(poses, observations, &point);
        benchmark::DoNotOptimize(valid);
        benchmark::DoNotOptimize(point.data());
    }
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_TriangulateTwoView)->Arg(64)->Arg(1024);
BENCHMARK(BM_TriangulateMultiView)->Arg(2)->Arg(8);

}  // namespace
}  // namespace cloudViewer::benchmarks

BENCHMARK_MAIN();
