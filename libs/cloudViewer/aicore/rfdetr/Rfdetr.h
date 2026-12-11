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
#include <vector>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/DetectionResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API RfdetrSession {
public:
    RfdetrSession(const std::string& model_path,
                  const std::string& device = "auto",
                  int threads = 0,
                  const std::vector<uint32_t>& class_ids = {});
    ~RfdetrSession();
    SegmentationResult Detect(const aicore_image_view& image,
                              float threshold = 0.5f,
                              uint32_t top_k = 300);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
