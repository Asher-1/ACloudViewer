// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "aicore/pipeline_timing.h"
#include "aicore/yolo_capi.h"
#include "cloudViewer/aicore/common/ImageResult.h"

namespace cloudViewer {
namespace aicore {

struct YoloResult {
    std::vector<aicore_yolo_detection> detections;
    std::vector<std::string> labels;
    aicore_pipeline_timings timings{};
};

struct SegmentationResult : YoloResult {
    std::vector<MatteResult> masks;
};

struct PoseResult : YoloResult {
    std::vector<std::vector<aicore_yolo_keypoint>> keypoints;
};

struct OrientedDetectionResult {
    std::vector<aicore_yolo_obb_box> boxes;
    std::vector<std::string> labels;
    aicore_pipeline_timings timings{};
};

struct SemanticResult {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> classes;
    std::vector<std::string> labels;
    aicore_pipeline_timings timings{};
};

struct ClassificationResult {
    std::vector<float> probabilities;
    std::vector<std::string> labels;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
