// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/DetectionResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API DfineSession {
public:
    DfineSession(const std::string& model_path,
                 const std::string& device = "auto",
                 int threads = 0);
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
    void SetClassFilter(const std::vector<uint32_t>& class_ids);
    void SetIoUThreshold(float iou_threshold);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
