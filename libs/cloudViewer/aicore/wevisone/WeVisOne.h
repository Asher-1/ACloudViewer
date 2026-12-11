// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/ReferringResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API WeVisOneSession {
public:
    WeVisOneSession(const std::string& vlm_path,
                    const std::string& projector_path,
                    const std::string& decoder_path,
                    const std::string& device = "auto",
                    int threads = 0,
                    int maximum_tokens = 4096,
                    bool decode_masks = true,
                    const std::string& mkl_log_lib = "");
    ~WeVisOneSession();
    std::vector<ReferringResult> Infer(
            const std::vector<aicore_image_view>& images,
            const std::string& task,
            const std::string& query,
            const std::vector<std::array<float, 4>>& boxes = {});
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
