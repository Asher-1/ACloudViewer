// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/MeshResult.h"

namespace cloudViewer {
namespace aicore {

struct Sam3DSceneResult {
    int64_t splat_count = 0;
    std::vector<float> positions, sh0, opacities, scales, rotations;
};

class CLOUDVIEWER_API Sam3DSession {
public:
    Sam3DSession(const std::string& models_dir,
                 const std::string& device = "auto",
                 int threads = 0,
                 const std::string& precision = "f16",
                 const std::string& moge_path = "",
                 int seed = 42,
                 int ss_steps = 25,
                 int slat_steps = 25,
                 bool scene_attributes = false,
                 bool pbr = false,
                 int pbr_texture_size = 0,
                 int pbr_steps = 0,
                 bool strict_ss_attention = false,
                 bool gs_portable_attention = false,
                 uint32_t philox_blocks = 0,
                 bool disable_moge_cache = false);
    ~Sam3DSession();
    int GetCapabilities() const;
    MeshResult Generate(const aicore_image_view& image,
                        const aicore_image_view* mask = nullptr,
                        bool decode_mesh = true,
                        const std::string& output_ply = "");
    static Sam3DSceneResult AssembleScene(
            const std::vector<MeshResult>& objects, bool normalize = true);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
