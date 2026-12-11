// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/trellis/Trellis.h"

#include "aicore/trellis_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct TrellisSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_trellis_ctx, aicore_trellis_free> context{
            nullptr, aicore_trellis_free};
};

TrellisSession::~TrellisSession() = default;

void TrellisSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

TrellisSession::TrellisSession(const std::map<std::string, std::string>& paths,
                               const std::string& device,
                               int threads,
                               const std::string& rmbg_path,
                               const std::string& shape_dec_placement,
                               bool sdpa_exact,
                               bool sdpa_flash)
    : impl_(new Impl) {
    if (shape_dec_placement != "auto" && shape_dec_placement != "cpu" &&
        shape_dec_placement != "gpu")
        throw std::invalid_argument(
                "shape_dec_placement must be auto, cpu or gpu");
    if (sdpa_exact && sdpa_flash)
        throw std::invalid_argument(
                "sdpa_exact and sdpa_flash are mutually exclusive");
    requireDevice(device);
    if (!rmbg_path.empty()) requireLocalModel(rmbg_path);
    for (const auto& path : paths) {
        const std::vector<std::string> roles{
                "dino",         "ss_flow",    "ss_dec",    "slat_flow",
                "slat_hr_flow", "shape_dec",  "shape_enc", "tex_dec",
                "tex_flow",     "tex_flow_hr"};
        if (std::find(roles.begin(), roles.end(), path.first) == roles.end())
            throw std::invalid_argument("unknown model role: " + path.first);
    }
    aicore_trellis_model_paths native{};
    native.dino_gguf = modelPath(paths, "dino", true);
    native.ss_flow_gguf = modelPath(paths, "ss_flow", true);
    native.ss_dec_gguf = modelPath(paths, "ss_dec", true);
    native.slat_flow_gguf = modelPath(paths, "slat_flow", false);
    native.slat_hr_flow_gguf = modelPath(paths, "slat_hr_flow", false);
    native.shape_dec_gguf = modelPath(paths, "shape_dec", false);
    native.shape_enc_gguf = modelPath(paths, "shape_enc", false);
    native.tex_dec_gguf = modelPath(paths, "tex_dec", false);
    native.tex_flow_gguf = modelPath(paths, "tex_flow", false);
    native.tex_flow_hr_gguf = modelPath(paths, "tex_flow_hr", false);
    NativeOwner<aicore_trellis_options, aicore_trellis_options_free> options(
            aicore_trellis_options_new(), aicore_trellis_options_free);
    if (!options) throw std::bad_alloc();
    aicore_trellis_options_set_device(options.get(), device.c_str());
    aicore_trellis_options_set_threads(options.get(), threads);
    aicore_trellis_options_set_shape_dec_placement(options.get(),
                                                   shape_dec_placement.c_str());
    aicore_trellis_options_set_sdpa_exact(options.get(), sdpa_exact);
    aicore_trellis_options_set_sdpa_flash(options.get(), sdpa_flash);
    if (!rmbg_path.empty())
        aicore_trellis_options_set_rmbg_gguf(options.get(), rmbg_path.c_str());
    impl_->context.reset(aicore_trellis_load_opts(&native, options.get()));
    if (!aicore_trellis_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_trellis_last_error(impl_->context.get())));
}

MeshResult TrellisSession::Generate(const aicore_image_view& image,
                                    int pipeline,
                                    int background,
                                    uint64_t seed,
                                    int steps,
                                    float guidance,
                                    int texture_steps) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TrellisSession is closed");
    requireRgb(image);
    aicore_trellis_generate_params params{pipeline, background,    seed, steps,
                                          guidance, texture_steps, 0,    0};
    char error[2048]{};
    NativeOwner<aicore_trellis_mesh, aicore_trellis_mesh_free> mesh(
            aicore_trellis_generate_image_view(impl_->context.get(), &image,
                                               &params, nullptr, nullptr, error,
                                               sizeof(error)),
            aicore_trellis_mesh_free);
    if (!mesh) throw std::runtime_error(nativeError(error));
    auto* raw = mesh.get();
    MeshResult r;
    const int vertices = aicore_trellis_mesh_n_verts(raw),
              triangles = aicore_trellis_mesh_n_tris(raw),
              voxels = aicore_trellis_mesh_grid_nvox(raw);
    if (vertices < 0 || triangles < 0 || voxels < 0)
        throw std::runtime_error("invalid mesh dimensions");
    r.vertices = copyTensor(aicore_trellis_mesh_verts(raw),
                            static_cast<size_t>(vertices) * 3);
    r.normals = copyTensor(aicore_trellis_mesh_normals(raw),
                           static_cast<size_t>(vertices) * 3);
    r.triangles = copyIndices(aicore_trellis_mesh_tris(raw), triangles);
    r.pbr = copyTensor(aicore_trellis_mesh_pbr(raw),
                       static_cast<size_t>(vertices) * 6);
    r.grid_resolution = aicore_trellis_mesh_grid_res(raw);
    r.grid_features = copyTensor(aicore_trellis_mesh_grid_feats(raw),
                                 static_cast<size_t>(voxels) * 7);
    r.grid_coordinates =
            copyIndices(aicore_trellis_mesh_grid_coords(raw), voxels);
    aicore_trellis_last_pipeline_timings(impl_->context.get(), &r.timings);
    return r;
}

}  // namespace aicore
}  // namespace cloudViewer
