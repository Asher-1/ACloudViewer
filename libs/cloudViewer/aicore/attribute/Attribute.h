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

struct Attribute {
    std::string name, value;
    float score = 0;
    int probability_index = 0;
};

struct AttributeResult {
    std::string label;
    int width = 0, height = 0;
    std::vector<Attribute> attributes;
    std::vector<float> probabilities;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API AttributeSession {
public:
    AttributeSession(const std::string& model_path,
                     const std::string& device = "auto",
                     int threads = 0);
    ~AttributeSession();
    AttributeResult Infer(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
