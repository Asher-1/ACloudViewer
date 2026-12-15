// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <benchmark/benchmark.h>

#include <cmath>

#include "estimators/bundle_adjustment.h"
#include "estimators/bundle_adjustment_ceres.h"
#include "math/random.h"
#include "scene/reconstruction.h"
#include "scene/synthetic.h"

namespace cloudViewer::benchmarks {
namespace {

void BM_BundleAdjustment(benchmark::State& state) {
    colmap::SetPRNGSeed(0);
    colmap::SyntheticDatasetOptions dataset;
    dataset.num_rigs = 2;
    dataset.num_cameras_per_rig = 1;
    dataset.num_frames_per_rig = 4;
    dataset.num_points3D = state.range(0);
    colmap::Reconstruction scene;
    colmap::SynthesizeDataset(dataset, &scene);
    colmap::SyntheticNoiseOptions noise;
    noise.point2D_stddev = 1.0;
    noise.point3D_stddev = 0.05;
    noise.rig_from_world_translation_stddev = 0.01;
    noise.rig_from_world_rotation_stddev = 1.0;
    colmap::SynthesizeNoise(noise, &scene);

    colmap::BundleAdjustmentConfig config;
    for (const auto image_id : scene.RegImageIds()) {
        config.AddImage(image_id);
    }
    config.FixGauge(colmap::BundleAdjustmentGauge::TWO_CAMS_FROM_WORLD);
    colmap::BundleAdjustmentOptions options;
    options.backend = colmap::BundleAdjustmentBackend::CERES;
    options.print_summary = false;
    options.ceres->use_gpu = false;
    options.ceres->solver_options.max_num_iterations = 20;
    options.ceres->solver_options.num_threads = 1;
    options.ceres->solver_options.minimizer_progress_to_stdout = false;

    const double before = scene.ComputeMeanReprojectionError();
    {
        auto check = scene;
        auto adjuster = colmap::CreateDefaultBundleAdjuster(options, config);
        const bool solved = adjuster->Solve(&check);
        check.UpdatePoint3DErrors();
        const double after = check.ComputeMeanReprojectionError();
        if (!solved || !adjuster->Summary().IsSolutionUsable() ||
            !std::isfinite(before) || !std::isfinite(after) ||
            after >= before) {
            state.SkipWithError(
                    "Bundle adjustment failed to reduce mean reprojection "
                    "error");
            return;
        }
    }
    state.counters["num_images"] = scene.NumRegImages();
    state.counters["num_points3D"] = scene.NumPoints3D();
    state.counters["num_residuals"] = config.NumResiduals(scene);
    for (auto _ : state) {
        state.PauseTiming();
        {
            auto copy = scene;
            state.ResumeTiming();
            auto adjuster =
                    colmap::CreateDefaultBundleAdjuster(options, config);
            const bool solved = adjuster->Solve(&copy);
            benchmark::DoNotOptimize(solved);
            state.PauseTiming();
            if (!solved || !adjuster->Summary().IsSolutionUsable()) {
                state.SkipWithError("Bundle adjustment solve failed");
                break;
            }
        }
        state.ResumeTiming();
    }
}

BENCHMARK(BM_BundleAdjustment)->Arg(60)->Arg(120)->UseRealTime();

}  // namespace
}  // namespace cloudViewer::benchmarks
