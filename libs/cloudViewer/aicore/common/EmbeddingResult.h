// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <vector>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace aicore {

struct EmbeddingResult {
    int count = 0, dimension = 0;
    std::vector<float> embeddings;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
