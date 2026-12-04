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

#include "aicore/openpcdet_capi.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct PointDetectionResult {
    std::vector<std::array<float, 8>> boxes;
    std::vector<int32_t> labels;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API OpenPCDetSession {
public:
    OpenPCDetSession(const std::string& model_path,
                     const std::string& device = "auto",
                     int threads = 0);
    ~OpenPCDetSession();
    PointDetectionResult Detect(const float* points, int count, int dimension);
    PointDetectionResult DetectScene(const aicore_openpcdet_scene& scene);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
