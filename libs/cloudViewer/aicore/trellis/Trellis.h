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

class CLOUDVIEWER_API TrellisSession {
public:
    TrellisSession(const std::map<std::string, std::string>& paths,
                   const std::string& device = "auto",
                   int threads = 0,
                   const std::string& rmbg_path = "",
                   const std::string& shape_dec_placement = "auto",
                   bool sdpa_exact = false,
                   bool sdpa_flash = false);
    ~TrellisSession();
    MeshResult Generate(const aicore_image_view& image,
                        int pipeline = 0,
                        int background = 0,
                        uint64_t seed = 42,
                        int steps = 12,
                        float guidance = 7.5,
                        int texture_steps = 12);
    std::string GetDevice() const;
    int GetCapabilities() const;
    std::string GetBackendNote() const;
    MeshResult TextureMesh(const MeshResult& mesh,
                           const std::string& image_bytes,
                           int pipeline = 0,
                           int background = 0,
                           uint64_t seed = 42,
                           int texture_steps = 12);
    static MeshResult PrepareMesh(const MeshResult& mesh,
                                  int component_filter = 0);
    static std::vector<uint8_t> BakeGlb(const MeshResult& mesh,
                                        int texture_size = 2048,
                                        int component_filter = 0);
    static bool PrintRemeshAvailable();
    static MeshResult PreparePrintMesh(const MeshResult& mesh,
                                       int component_filter = 0,
                                       float alpha_ratio = 0.01f,
                                       float offset_ratio = 0.01f / 30.0f);
    static std::vector<uint8_t> BakeProjectedGlb(
            const MeshResult& target,
            const MeshResult& source,
            int texture_size = 2048,
            int source_component_filter = 0);
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
