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
#include "cloudViewer/aicore/common/MultiViewResult.h"

namespace cloudViewer {
namespace aicore {

// Local session constructors never download assets. Each session serializes
// inference/close; results own their data independently of the native context.
class CLOUDVIEWER_API DepthSession {
public:
    DepthSession(const std::string& model_path,
                 const std::string& device = "auto",
                 int threads = 0,
                 const std::string& metric_model_path = "",
                 bool force_joint_multiview = false,
                 bool fused_graph = true,
                 bool keep_graph_buffers = false);
    ~DepthSession();
    DepthResult Infer(const aicore_image_view& image);
    MultiViewResult InferMulti(const std::vector<aicore_image_view>& images);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
