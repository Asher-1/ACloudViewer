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

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/DetectionResult.h"
#include "cloudViewer/aicore/common/EmbeddingResult.h"

namespace cloudViewer {
namespace aicore {

struct DfinePoseResult : PoseResult {
    std::vector<std::vector<std::string>> keypoint_labels;
};

struct DfineLane {
    float score = 0;
    std::vector<std::array<float, 2>> points;
    std::vector<std::array<float, 2>> spline_points;
};

struct DfineLaneResult {
    std::vector<DfineLane> lanes;
    aicore_pipeline_timings timings{};
};

struct DfineClassificationResult : ClassificationResult {
    // Empty for CLIP, whose public API returns probabilities only.
    std::vector<float> logits;
};

class CLOUDVIEWER_API DfineSession {
public:
    DfineSession(const std::string& model_path,
                 const std::string& device = "auto",
                 int threads = 0);
    DfineSession(const std::string& model_path,
                 const std::string& device,
                 int threads,
                 bool pose_pipeline,
                 const std::string& text_model_path);
    ~DfineSession();
    SegmentationResult Detect(const aicore_image_view& image,
                              float threshold = 0,
                              uint32_t top_k = 0);
    OrientedDetectionResult DetectOriented(
            const aicore_image_view& image,
            float threshold = 0,
            uint32_t top_k = 0,
            const std::vector<uint32_t>& class_ids = {},
            float iou_threshold = 0);
    DfinePoseResult DetectPose(const aicore_image_view& image,
                               float threshold = 0,
                               uint32_t top_k = 0);
    DfinePoseResult Pose(const aicore_image_view& image,
                         const std::array<float, 4>& person_box);
    DfineLaneResult DetectLanes(const aicore_image_view& image);
    DfineClassificationResult Classify(const aicore_image_view& image);
    void SetClasses(const std::vector<std::string>& labels);
    EmbeddingResult EncodeImage(const aicore_image_view& image,
                                bool normalized = true);
    EmbeddingResult EncodeText(const std::string& text, bool normalized = true);
    std::vector<int32_t> Tokens() const;
    std::string Device() const;
    std::string StageBackend(int stage) const;
    void SetClassFilter(const std::vector<uint32_t>& class_ids);
    void SetIoUThreshold(float iou_threshold);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
