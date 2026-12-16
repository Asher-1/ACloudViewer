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
#include "aicore/pipeline_timing.h"
#include "cloudViewer/Macro.h"

namespace cloudViewer {
namespace aicore {

struct TextResult {
    std::string text;
    uint32_t finish_reason = 0, prompt_tokens = 0, generated_tokens = 0;
    std::vector<int32_t> token_ids;
    double prefill_ms = 0, decode_ms = 0;
    aicore_pipeline_timings timings{};
};

class CLOUDVIEWER_API LlmSession {
public:
    LlmSession(const std::string& model_path,
               const std::string& device = "auto",
               int threads = 0,
               const std::string& mmproj_path = "",
               uint32_t context_tokens = 0,
               uint32_t batch_tokens = 0,
               int flash_attn = -1,
               int image_max_tokens = 0);
    ~LlmSession();
    TextResult Generate(
            const std::vector<std::pair<std::string, std::string>>& messages,
            const std::vector<aicore_image_view>& images = {},
            uint32_t max_tokens = 512,
            float temperature = 0,
            float top_p = 0.95f,
            uint32_t seed = 0,
            const std::vector<std::string>& stop_sequences = {},
            const std::function<bool(const std::string&)>& stream_callback =
                    {});
    std::string GetDevice() const;
    bool SupportsVision() const;
    static std::string MediaMarker();
    void Cancel();
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
