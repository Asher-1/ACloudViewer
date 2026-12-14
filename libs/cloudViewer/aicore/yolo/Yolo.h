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
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/DetectionResult.h"
#include "cloudViewer/aicore/common/ImageResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API YoloSession {
public:
    YoloSession(const std::string& model_path,
                const std::string& device = "auto",
                int threads = 0,
                float confidence = 0.25f,
                float iou = 0.7f,
                const std::string& text_model_path = "",
                const std::vector<std::string>& classes = {},
                const std::vector<std::array<float, 4>>& visual_prompts = {},
                bool letterbox_auto = true,
                int mask_policy = 0,
                const std::string& attention_accumulation = "upstream",
                uint32_t top_k = 0,
                const std::array<int, 2>& input_size = {0, 0},
                const std::vector<int32_t>& visual_prompt_classes = {});
    ~YoloSession();
    std::string GetAttentionAccumulation() const;
    YoloResult Detect(const aicore_image_view& image);
    SegmentationResult Segment(const aicore_image_view& image);
    PoseResult Pose(const aicore_image_view& image);
    OrientedDetectionResult DetectOriented(const aicore_image_view& image);
    SemanticResult Semantic(const aicore_image_view& image);
    ClassificationResult Classify(const aicore_image_view& image);
    DepthResult Depth(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
