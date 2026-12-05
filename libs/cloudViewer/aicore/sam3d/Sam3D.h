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
#include "cloudViewer/aicore/common/MeshResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API Sam3DSession {
public:
    Sam3DSession(const std::string& models_dir,
                 const std::string& device = "auto",
                 int threads = 0,
                 const std::string& precision = "f16",
                 const std::string& moge_path = "",
                 int seed = 42,
                 int ss_steps = 25,
                 int slat_steps = 25);
    ~Sam3DSession();
    MeshResult Generate(const aicore_image_view& image,
                        const aicore_image_view* mask = nullptr,
                        bool decode_mesh = true,
                        const std::string& output_ply = "");
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
