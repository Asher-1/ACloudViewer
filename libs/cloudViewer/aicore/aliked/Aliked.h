// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <memory>
#include <string>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/FeatureResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API AlikedSession {
public:
    AlikedSession(const std::string& model_path,
                  const std::string& device = "auto",
                  int threads = 0,
                  int maximum_keypoints = 1024,
                  int resize_long_edge = 1024,
                  float detection_threshold = 0.2f);
    ~AlikedSession();
    FeatureResult Extract(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
