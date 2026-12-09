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

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct GaussianResult {
    int views = 0, width = 0, height = 0, channels = 0, sh_degree = 0;
    std::vector<float> values;
    aicore_pipeline_timings timings{};
    std::pair<std::vector<float>, float> EstimatePoses(
            float opacity_threshold = 0.01f) const;
    void ExportPly(const std::string& path,
                   float opacity_threshold = 0.01f) const;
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
