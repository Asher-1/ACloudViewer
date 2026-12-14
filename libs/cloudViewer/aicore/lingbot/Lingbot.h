// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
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
                   const std::string& skyseg_path = "",
                   int stream_capacity = 0);
    ~LingbotSession();
    std::pair<int, int> ProcessedSize(const aicore_image_view& image);
    std::vector<MultiViewResult> Infer(
            const std::vector<aicore_image_view>& images,
            const std::vector<uint8_t>& sky_masks = {},
            int mask_width = 0,
            int mask_height = 0,
            const std::function<void(const MultiViewResult&)>& frame_callback =
                    {});
    void Reset();
    std::string GetDevice() const;
    static uint64_t DeviceTotalMemory(const std::string& device);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
