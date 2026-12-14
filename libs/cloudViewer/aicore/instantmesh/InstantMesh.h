// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/MeshResult.h"

namespace cloudViewer {
namespace aicore {

class CLOUDVIEWER_API InstantMeshSession {
public:
    InstantMeshSession(const std::map<std::string, std::string>& paths,
                       const std::string& device = "auto",
                       int threads = 0,
                       const std::string& rmbg_path = "");
    ~InstantMeshSession();
    MeshResult Generate(const aicore_image_view& image,
                        int steps = 0,
                        uint64_t seed = 42,
                        float guidance = 0,
                        int grid_resolution = 0,
                        int texture_resolution = 0,
                        bool bake_texture = false,
                        float grid_scale = 0);
    static std::vector<uint8_t> BakeGlb(const MeshResult& mesh);
    static std::vector<uint8_t> PreprocessImage(const aicore_image_view& image,
                                                int out_size);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
