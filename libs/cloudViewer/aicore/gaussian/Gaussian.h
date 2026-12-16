// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "aicore/gaussian_capi.h"
#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct GaussianParallax {
    double tri_angle_deg = 0, lateral_angle_deg = 0, baseline_over_depth = 0,
           baseline = 0, median_depth = 0, focal = 0;
    int n_points = 0;
};

class CLOUDVIEWER_API GaussianCloud {
public:
    explicit GaussianCloud(std::vector<aicore_gaussian_point> points = {});
    ~GaussianCloud();
    GaussianCloud(GaussianCloud&&) noexcept;
    std::vector<float> GetPositions() const;
    std::vector<float> GetColors() const;
    std::vector<float> GetOpacities() const;
    std::vector<float> GetScales() const;
    std::vector<float> GetRotations() const;
    std::vector<int32_t> GetFrames() const;
    void ExportSplat(const std::string& path,
                     size_t max_splats = 0,
                     float scale_multiplier = 1.0f) const;
    double Refine(float voxel_frac, int iters, float alpha);
    GaussianCloud Fuse(float voxel_frac, int fuse_k, int fuse_mode) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct GaussianResult {
    int views = 0, width = 0, height = 0, channels = 0, sh_degree = 0;
    std::vector<float> values;
    aicore_pipeline_timings timings{};
    void ExportSplat(const std::string& path,
                     float opacity_threshold = 0.01f,
                     size_t max_splats = 0) const;
    GaussianParallax PairParallax(float opacity_threshold = 0.01f) const;
    std::pair<std::vector<float>, float> EstimatePoses(
            float opacity_threshold = 0.01f) const;
    void ExportPly(const std::string& path,
                   float opacity_threshold = 0.01f) const;
};

class CLOUDVIEWER_API GaussianAccumulator {
public:
    GaussianAccumulator(int height,
                        int width,
                        int channels,
                        int sh_degree,
                        float opacity_threshold = 0.01f);
    ~GaussianAccumulator();
    void Close();
    void AddPair(const GaussianResult& result);
    int GetFrameCount() const;
    GaussianCloud Cloud() const;
    void Refine(float voxel_frac, int iters, float alpha);
    GaussianCloud Fuse(float voxel_frac, int fuse_k, int fuse_mode) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class CLOUDVIEWER_API GaussianSession {
public:
    GaussianSession(const std::string& model_path,
                    const std::string& device = "auto",
                    int threads = 0);
    ~GaussianSession();
    GaussianResult Infer(const std::vector<aicore_image_view>& images);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
