// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct Tag {
    int index = 0;
    std::string name;
    float logit = 0, probability = 0, threshold = 0;
    bool selected = false;
};

struct TaggingResult {
    std::vector<Tag> tags;
    std::string caption;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API TaggingSession {
public:
    TaggingSession(const std::string& model_path,
                   const std::string& device = "auto",
                   int threads = 0,
                   bool generate_caption = false);
    ~TaggingSession();
    std::string GetDevice() const;
    TaggingResult Infer(const aicore_image_view& image,
                        float threshold = -1,
                        const std::string& specified_tags = "",
                        float threshold_epsilon = 0,
                        bool opencv_resize = false);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
