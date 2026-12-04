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
#include "cloudViewer/aicore/common/ReferringResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API VlxSeekSession {
public:
    VlxSeekSession(const std::string& detector_path,
                   const std::string& vision_path,
                   const std::string& llm_path,
                   const std::string& device = "auto",
                   int threads = 0,
                   int maximum_tokens = 2048);
    ~VlxSeekSession();
    ReferringResult Infer(const aicore_image_view& image,
                          const std::string& task,
                          const std::string& text,
                          const std::string& language = "en",
                          const std::vector<std::array<float, 4>>& boxes = {},
                          const std::vector<int32_t>& targets = {});
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
