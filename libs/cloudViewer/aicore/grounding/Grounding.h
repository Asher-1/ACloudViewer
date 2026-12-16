// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/DetectionResult.h"
#include "cloudViewer/aicore/sam3/Sam.h"

namespace cloudViewer {
namespace aicore {

struct GroundingResult {
    YoloResult detections;
    size_t query_count = 0;
    std::vector<int32_t> token_ids;
    std::vector<float> raw_boxes, token_logits;
    aicore_pipeline_timings timings{};
};

struct GroundingSegmentResult {
    YoloResult detections;
    std::vector<float> mask_scores;
    std::vector<MatteResult> masks;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API GroundingSession {
public:
    GroundingSession(const std::string& model_path,
                     const std::string& device = "auto",
                     int threads = 0);
    ~GroundingSession();
    GroundingResult Infer(
            const aicore_image_view& image,
            const std::string& text,
            const std::string& keywords = "",
            float box_threshold = 0.3f,
            float text_threshold = 0.25f,
            const std::vector<std::array<float, 4>>& exemplars = {});
    GroundingResult Propose(const aicore_image_view& image,
                            const std::string& mode = "coarse",
                            float score_threshold = 0.45f,
                            float iou_threshold = 0.25f);
    std::string GetDevice() const;
    std::string GetFamily() const;
    GroundingSegmentResult Segment(
            SamSession& segmenter,
            const aicore_image_view& image,
            const std::string& text = "",
            const std::string& keywords = "",
            float box_threshold = 0.3f,
            float text_threshold = 0.25f,
            const std::vector<std::array<float, 4>>& exemplars = {},
            const std::vector<std::array<float, 2>>& positive_points = {},
            const std::vector<std::array<float, 2>>& negative_points = {},
            const std::vector<float>& box = {},
            bool multimask = false,
            bool crop_to_box = false,
            double crop_padding_ratio = 0.2);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
