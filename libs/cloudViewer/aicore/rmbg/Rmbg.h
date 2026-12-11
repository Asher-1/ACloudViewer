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

class CLOUDVIEWER_API RmbgSession {
public:
    RmbgSession(const std::string& model_path,
                const std::string& device = "auto",
                int threads = 0,
                const std::string& math_profile = "optimized",
                bool normalized_linear_matting = false,
                bool cuda_f16_gemm = false,
                int cuda_f16_min_stage = 2,
                bool cuda_nn_gemm = false,
                bool vulkan_qkv_layout = true,
                const std::string& vulkan_deform_project = "off",
                const std::string& vulkan_flash_attn = "scalar");
    ~RmbgSession();
    MatteResult Infer(const aicore_image_view& image);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
