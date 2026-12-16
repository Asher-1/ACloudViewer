// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "estimators/cost_functions/reprojection_error.h"
#include "geometry/rigid3.h"
#include "sensor/models.h"

namespace cloudViewer::benchmarks {
namespace {

template <typename Model>
std::vector<double> CameraParams();

template <>
std::vector<double> CameraParams<colmap::PinholeCameraModel>() {
    return {1000, 1000, 320, 240};
}

template <>
std::vector<double> CameraParams<colmap::SimpleRadialCameraModel>() {
    return {1000, 320, 240, 0.01};
}

template <>
std::vector<double> CameraParams<colmap::OpenCVCameraModel>() {
    return {1000, 1000, 320, 240, 0.01, 0.001, 0.0001, 0.0001};
}

template <typename Model, bool Analytic>
void BM_ReprojectionCost(benchmark::State& state) {
    const colmap::Rigid3d pose(
            Eigen::Quaterniond(0.9, 0.1, 0.1, 0.1).normalized(),
            Eigen::Vector3d(0.1, 0.2, 0.3));
    const Eigen::Vector3d point(1, 2, 10);
    const Eigen::Vector2d observation(320.1, 240.2);
    const auto camera = CameraParams<Model>();
    const double* parameters[] = {point.data(), pose.params.data(),
                                  camera.data()};
    std::unique_ptr<ceres::CostFunction> autodiff(
            colmap::ReprojErrorCostFunctor<Model>::Create(observation));
    colmap::AnalyticalReprojErrorCostFunction<Model> analytical(observation);
    constexpr size_t num_derivatives = 2 * (3 + 7 + Model::num_params);
    std::array<double, 2> auto_residuals{}, analytic_residuals{};
    std::array<double, num_derivatives> auto_jacobian{}, analytic_jacobian{};
    double* auto_blocks[] = {auto_jacobian.data(), auto_jacobian.data() + 6,
                             auto_jacobian.data() + 20};
    double* analytic_blocks[] = {analytic_jacobian.data(),
                                 analytic_jacobian.data() + 6,
                                 analytic_jacobian.data() + 20};
    if (!autodiff->Evaluate(parameters, auto_residuals.data(), auto_blocks) ||
        !analytical.Evaluate(parameters, analytic_residuals.data(),
                             analytic_blocks)) {
        state.SkipWithError("Reprojection cost evaluation failed");
        return;
    }
    const auto matches = [](const auto& a, const auto& b) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
                std::abs(a[i] - b[i]) > 1e-9) {
                return false;
            }
        }
        return true;
    };
    if (!matches(auto_residuals, analytic_residuals) ||
        !matches(auto_jacobian, analytic_jacobian)) {
        state.SkipWithError("Analytic and AutoDiff residual/Jacobian mismatch");
        return;
    }
    const ceres::CostFunction* cost = Analytic ? &analytical : autodiff.get();
    for (auto _ : state) {
        benchmark::DoNotOptimize(
                cost->Evaluate(parameters, auto_residuals.data(), auto_blocks));
        benchmark::ClobberMemory();
    }
}

#define REGISTER_MODEL(Model)                                     \
    BENCHMARK_TEMPLATE(BM_ReprojectionCost, colmap::Model, false) \
            ->Name("BM_ReprojectionCost/" #Model "/AutoDiff");    \
    BENCHMARK_TEMPLATE(BM_ReprojectionCost, colmap::Model, true)  \
            ->Name("BM_ReprojectionCost/" #Model "/Analytic")

REGISTER_MODEL(PinholeCameraModel);
REGISTER_MODEL(SimpleRadialCameraModel);
REGISTER_MODEL(OpenCVCameraModel);

#undef REGISTER_MODEL

}  // namespace
}  // namespace cloudViewer::benchmarks
