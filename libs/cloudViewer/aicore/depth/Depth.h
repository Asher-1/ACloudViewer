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
#include "cloudViewer/aicore/common/ImageResult.h"

namespace cloudViewer {
namespace aicore {

// Local session constructors never download assets. Each session serializes
// inference/close; results own their data independently of the native context.
class CLOUDVIEWER_API DepthSession {
public:
    DepthSession(const std::string& model_path,
                 const std::string& device = "auto",
                 int threads = 0,
                 const std::string& metric_model_path = "");
    ~DepthSession();
    DepthResult Infer(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
