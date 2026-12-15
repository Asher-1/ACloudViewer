// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <Logging.h>
#include <benchmark/benchmark.h>
#include <ecvKDTreeFlann.h>
#include <ecvMesh.h>
#include <ecvPointCloud.h>

namespace cloudViewer {
namespace benchmarks {

class TestKDTreeLine0 {
    constexpr static double step = 0.125;
    ccPointCloud pc_;
    geometry::KDTreeFlann kdtree_;

    int pos_ = 0;
    int size_ = 0;

public:
    void setup(int size) {
        if (this->size_ == size) return;
        utility::LogInfo("setup KDTree size={:d}", size);
        pc_.clear();

        this->size_ = size;
        for (int i = 0; i < size; ++i) {
            pc_.addEigenPoint({double(i) * step, 0., 0.});
        }

        kdtree_.SetGeometry(pc_);  // eigen
        pos_ = size / 2;
    }

    std::string search(int radiusInSteps) {
        pos_ += 2 * radiusInSteps;
        if (pos_ >= size_ - radiusInSteps) {
            pos_ = radiusInSteps;
        }

        Eigen::Vector3d query = {(pos_ + 0.1) * step, 0., 0.};
        double radius = radiusInSteps * step;
        std::vector<int> indices;
        std::vector<double> distance2;

        int result = kdtree_.SearchRadius<Eigen::Vector3d>(query, radius,
                                                           indices, distance2);
        if (result != radiusInSteps * 2) {
            return fmt::format(
                    "error! size={:d} radiusInSteps={:d} pos={:d} num={:d}",
                    size_, radiusInSteps, pos_, result);
        }
        return {};
    }
};

static void BM_TestKDTreeLine0(benchmark::State& state) {
    static TestKDTreeLine0 testKDTreeLine0;
    // state.range(n) are arguments that are passed to us
    int radius = state.range(0);
    int size = state.range(1);
    testKDTreeLine0.setup(size);
    for (auto _ : state) {
        const auto error = testKDTreeLine0.search(radius);
        if (!error.empty()) {
            state.SkipWithError(error.c_str());
            break;
        }
    }
}
// a few specific sized tests, each ->Args({params}) will be a test
BENCHMARK(BM_TestKDTreeLine0)->Args({1 << 5, 1 << 10})->Args({1 << 9, 1 << 11});
// let benchmark vary parameters for us; run each test only for 0.1sec so it
// doesn't take too long
BENCHMARK(BM_TestKDTreeLine0)
        ->MinTime(0.1)
        ->Ranges({{1 << 0, 1 << 14}, {1 << 16, 1 << 22}});

}  // namespace benchmarks
}  // namespace cloudViewer
