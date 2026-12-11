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
#include "cloudViewer/aicore/common/EmbeddingResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API ReidSession {
public:
    ReidSession(const std::string& model_path,
                const std::string& device = "auto",
                int threads = 0);
    ~ReidSession();
    /// Actual inference backend; throws after Close().
    std::string Device() const;
    EmbeddingResult Embed(const aicore_image_view& image,
                          const std::vector<std::array<float, 4>>& boxes);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
