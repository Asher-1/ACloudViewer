// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace aicore {

struct MultiViewResult {
    int views = 0, width = 0, height = 0, pose_stride = 0, gaussian_stride = 0,
        sh_degree = 0;
    std::string architecture;
    std::vector<std::array<int32_t, 2>> valid_sizes;
    std::vector<float> depth, confidence, display_confidence, pose, points,
            local_points, mask, normal, scale, embedding;
    std::vector<float> w2c, cam2world, intrinsics, gaussians;
    int query_frame = 0;
    std::vector<float> tracks, visibility, track_confidence, dynamic_mask,
            tracks_3d;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
