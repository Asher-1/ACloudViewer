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
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/MultiViewResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API LingbotSession {
public:
    LingbotSession(const std::string& model_path,
                   const std::string& device = "auto",
                   int threads = 0,
                   int image_size = 518,
                   int scale_frames = 8,
                   int window_frames = 64,
                   int keyframe_interval = 1,
                   const std::string& skyseg_path = "");
    ~LingbotSession();
    std::vector<MultiViewResult> Infer(
            const std::vector<aicore_image_view>& images);
    void Reset();
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
