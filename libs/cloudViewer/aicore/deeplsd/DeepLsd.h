// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct LineResult {
    int width = 0, height = 0;
    std::vector<float> distance, angle;
    std::vector<std::array<float, 5>> segments;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API DeepLsdSession {
public:
    DeepLsdSession(const std::string& model_path,
                   const std::string& device = "auto",
                   int threads = 0);
    ~DeepLsdSession();
    LineResult Extract(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
