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

struct DepthResult {
    int width = 0;
    int height = 0;
    bool metric = false;
    std::vector<float> depth, confidence, sky;
    std::array<float, 12> extrinsics{};
    std::array<float, 9> intrinsics{};
    aicore_pipeline_timings timings{};
};

struct MatteResult {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> alpha;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
