// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <vector>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace aicore {

struct MeshResult {
    std::vector<float> vertices, normals, colors, uv, pbr, grid_features;
    std::vector<int32_t> triangles, grid_coordinates;
    int texture_width = 0, texture_height = 0, texture_channels = 0,
        grid_resolution = 0;
    int rmbg_width = 0, rmbg_height = 0, views_width = 0, views_height = 0;
    std::vector<uint8_t> rmbg_rgba, views_rgb;
    std::vector<uint8_t> texture;
    std::vector<uint8_t> pbr_glb;
    std::vector<float> centers, rgb, sh0, log_scale, opacity_logit, rotation,
            pose;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
