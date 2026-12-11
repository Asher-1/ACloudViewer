// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <string>
#include <vector>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace aicore {

struct ReferringItem {
    std::array<float, 4> box{};
    std::string label;
    bool point = false, has_object = false;
};

struct ReferringResult {
    std::string answer;
    std::vector<ReferringItem> items;
    int prompt_tokens = 0, completion_tokens = 0, proposal_count = 0;
    int matte_count = 0, width = 0, height = 0;
    std::vector<float> matte;
    std::vector<std::vector<float>> masks;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
