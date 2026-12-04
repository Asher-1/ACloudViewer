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

namespace cloudViewer {
namespace aicore {

struct GroundingResult {
    YoloResult detections;
    size_t query_count = 0;
    std::vector<int32_t> token_ids;
    std::vector<float> raw_boxes, token_logits;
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
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
