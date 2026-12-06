// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct CalibrationResult {
    std::vector<float> rays, tangent;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API AnyCalibSession {
public:
    AnyCalibSession(const std::string& model_path,
                    const std::string& device = "auto",
                    int threads = 0);
    ~AnyCalibSession();
    CalibrationResult Run(const float* input, size_t count);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
