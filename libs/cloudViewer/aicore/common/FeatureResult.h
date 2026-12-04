// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace aicore {

struct FeatureResult {
    int width = 0, height = 0, descriptor_dim = 0;
    std::vector<std::array<float, 4>> keypoints;
    std::vector<float> descriptors;
    aicore_pipeline_timings timings{};
};

struct MatchResult {
    std::vector<std::array<int32_t, 2>> indices;
    std::vector<float> scores;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
