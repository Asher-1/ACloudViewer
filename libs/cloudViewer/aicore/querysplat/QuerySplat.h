// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/MultiViewResult.h"

namespace cloudViewer {
namespace aicore {

struct QuerySplatTtoStep {
    double l1 = 0.0, ssim = 0.0, lpips = 0.0;
};

struct QuerySplatTtoResult {
    std::vector<QuerySplatTtoStep> losses;
    std::vector<float> gaussians;
    int64_t gaussian_count = 0;
    int gaussian_stride = 0;
};

class CLOUDVIEWER_API QuerySplatSession {
public:
    QuerySplatSession(const std::string& encoder_path,
                      const std::string& decoder_path,
                      const std::string& device = "auto",
                      int threads = 0,
                      bool f32_accuracy = true,
                      const std::string& lpips_path = "",
                      double tto_lr = 5e-3,
                      double tto_lpips_weight = 0.05,
                      const std::array<int, 2>& image_size = {0, 0},
                      const std::array<float, 3>& background = {0.5f, 0.5f,
                                                                0.5f},
                      float opacity_threshold = 0.05f,
                      int tto_steps = 0,
                      const std::vector<int32_t>& tto_snapshot_steps = {},
                      const std::string& tto_snapshot_dir = "");
    ~QuerySplatSession();
    MultiViewResult Infer(const std::vector<aicore_image_view>& images);
    std::vector<float> Render(int view);
    QuerySplatTtoResult RunTTO(int steps = 0);
    void ExportPly(const std::string& path);
    std::string ExportCamerasJson();
    void ExportCamerasNpz(const std::string& path);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
