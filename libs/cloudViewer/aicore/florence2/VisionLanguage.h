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

namespace cloudViewer {
namespace aicore {

struct VisionRegion {
    uint32_t geometry = 0, group_index = 0;
    std::string label;
    std::vector<std::array<float, 2>> points;
};

struct VisionLanguageResult {
    std::string text, raw_text;
    std::vector<VisionRegion> regions;
    std::vector<int32_t> token_ids;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API VisionLanguageSession {
public:
    VisionLanguageSession(const std::string& model_path,
                          const std::string& device = "auto",
                          int threads = 0);
    ~VisionLanguageSession();
    VisionLanguageResult Infer(const aicore_image_view& image,
                               const std::string& task = "<CAPTION>",
                               const std::string& text = "",
                               int maximum_tokens = 1024,
                               int beams = 3,
                               const std::vector<float>& region = {});
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
