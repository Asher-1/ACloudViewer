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
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct PromptKeypoint {
    std::array<float, 2> normalized{}, pixel{};
    float score = 0;
    std::string prompt;
};

struct KeypointRegion {
    std::array<float, 4> box{};
    std::vector<PromptKeypoint> keypoints;
};

struct GkdResult {
    std::vector<KeypointRegion> regions;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API GkdSession {
public:
    GkdSession(const std::string& model_path,
               const std::string& device = "auto",
               int threads = 0);
    ~GkdSession();
    GkdResult Detect(
            const aicore_image_view& image,
            const std::vector<std::string>& prompts,
            const std::vector<std::array<float, 4>>& boxes = {},
            const aicore_image_view* support = nullptr,
            const std::vector<std::array<float, 2>>& support_points = {},
            const std::vector<uint8_t>& support_visibility = {});
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
