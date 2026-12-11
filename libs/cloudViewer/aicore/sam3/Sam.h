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
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/ImageResult.h"

namespace cloudViewer {
namespace aicore {

struct PromptSegmentationResult {
    std::vector<std::array<float, 4>> boxes;
    std::vector<float> scores, iou;
    std::vector<int32_t> instance_ids;
    std::vector<MatteResult> masks;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API SamSession {
public:
    SamSession(const std::string& model_path,
               const std::string& device = "auto",
               int threads = 0,
               int image_size = 0,
               int sam2_profile = 0,
               float score_threshold = 0.5f,
               float nms_threshold = 0.1f,
               float assoc_iou_threshold = 0.1f,
               int hotstart_delay = 15,
               int max_keep_alive = 30,
               int recondition_every = 16,
               int fill_hole_area = 16,
               int original_sam_input_height = 684);
    ~SamSession();
    PromptSegmentationResult Segment(
            const aicore_image_view& image,
            const std::string& text = "",
            const std::vector<std::array<float, 2>>& positive_points = {},
            const std::vector<std::array<float, 2>>& negative_points = {},
            const std::vector<std::array<float, 4>>& boxes = {},
            const std::vector<std::array<float, 4>>& negative_boxes = {},
            bool multimask = false,
            float score_threshold = 0,
            float nms_threshold = 0);
    PromptSegmentationResult Track(const aicore_image_view& image,
                                   const std::string& text = "",
                                   bool propagate = false);
    int AddInstance(
            const std::vector<std::array<float, 2>>& positive_points,
            const std::vector<std::array<float, 2>>& negative_points = {},
            const std::vector<float>& box = {});
    PromptSegmentationResult SegmentTrackedFrame(
            const std::vector<std::array<float, 2>>& positive_points = {},
            const std::vector<std::array<float, 2>>& negative_points = {},
            const std::vector<float>& box = {},
            bool multimask = false);
    int AddInstanceFromMask(const aicore_image_view& mask);
    void RefineInstance(
            int instance_id,
            const std::vector<std::array<float, 2>>& positive_points,
            const std::vector<std::array<float, 2>>& negative_points = {});
    int GetTrackerFrameIndex() const;
    void ResetTracker();
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
