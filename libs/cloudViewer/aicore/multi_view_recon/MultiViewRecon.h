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

class CLOUDVIEWER_API MultiViewReconSession {
public:
    MultiViewReconSession(const std::string& model_path,
                          const std::string& device = "auto",
                          int threads = 0,
                          int image_size = 0,
                          const std::string& resize_mode = "balanced",
                          bool tracking = false,
                          int query_frame = 0,
                          int out_height = 0,
                          int out_width = 0);
    ~MultiViewReconSession();
    MultiViewResult Infer(const std::vector<aicore_image_view>& images);
    std::string GetDevice() const;
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
