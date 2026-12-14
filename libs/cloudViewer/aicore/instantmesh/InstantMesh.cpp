// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/instantmesh/InstantMesh.h"

#include "aicore/instantmesh_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

// namespace

struct InstantMeshSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_instantmesh_ctx, aicore_instantmesh_free> context{
            nullptr, aicore_instantmesh_free};
};

InstantMeshSession::~InstantMeshSession() = default;

void InstantMeshSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

InstantMeshSession::InstantMeshSession(
        const std::map<std::string, std::string>& paths,
        const std::string& device,
        int threads,
        const std::string& rmbg_path)
    : impl_(new Impl) {
    requireDevice(device);
    if (!rmbg_path.empty()) requireLocalModel(rmbg_path);
    for (const auto& path : paths) {
        const std::vector<std::string> roles{
                "cond", "unet", "vae", "dino", "transformer", "synthesizer"};
        if (std::find(roles.begin(), roles.end(), path.first) == roles.end())
            throw std::invalid_argument("unknown model role: " + path.first);
    }
    aicore_instantmesh_model_paths native = AICORE_INSTANTMESH_MODEL_PATHS_INIT;
    native.cond_gguf = modelPath(paths, "cond", false);
    native.unet_gguf = modelPath(paths, "unet", false);
    native.vae_gguf = modelPath(paths, "vae", false);
    native.dino_gguf = modelPath(paths, "dino", true);
    native.transformer_gguf = modelPath(paths, "transformer", true);
    native.synthesizer_gguf = modelPath(paths, "synthesizer", true);
    NativeOwner<aicore_instantmesh_options, aicore_instantmesh_options_free>
            options(aicore_instantmesh_options_new(),
                    aicore_instantmesh_options_free);
    if (!options) throw std::bad_alloc();
    aicore_instantmesh_options_set_device(options.get(), device.c_str());
    aicore_instantmesh_options_set_threads(options.get(), threads);
    if (!rmbg_path.empty())
        aicore_instantmesh_options_set_rmbg_gguf(options.get(),
                                                 rmbg_path.c_str());
    impl_->context.reset(aicore_instantmesh_load_opts(&native, options.get()));
    if (!aicore_instantmesh_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_instantmesh_last_error(impl_->context.get())));
}

MeshResult InstantMeshSession::Generate(const aicore_image_view& image,
                                        int steps,
                                        uint64_t seed,
                                        float guidance,
                                        int grid_resolution,
                                        int texture_resolution,
                                        bool bake_texture,
                                        float grid_scale) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("InstantMeshSession is closed");
    aicore_instantmesh_generate_params params =
            AICORE_INSTANTMESH_GENERATE_PARAMS_INIT;
    params.steps = steps;
    params.seed = seed;
    params.guidance = guidance;
    params.grid_res = grid_resolution;
    params.grid_scale = grid_scale;
    params.texture_res = texture_resolution;
    params.bake_texture = bake_texture;
    char error[2048]{};
    NativeOwner<aicore_instantmesh_mesh, aicore_instantmesh_mesh_free> mesh(
            aicore_instantmesh_generate_image_view(impl_->context.get(), &image,
                                                   &params, nullptr, nullptr,
                                                   error, sizeof(error)),
            aicore_instantmesh_mesh_free);
    if (!mesh) throw std::runtime_error(nativeError(error));
    auto* raw = mesh.get();
    MeshResult r;
    r.rmbg_width = aicore_instantmesh_mesh_rmbg_w(raw);
    r.rmbg_height = aicore_instantmesh_mesh_rmbg_h(raw);
    r.rmbg_rgba = copyPlane(aicore_instantmesh_mesh_rmbg_rgba(raw),
                            r.rmbg_width * 4, r.rmbg_height);
    r.views_width = aicore_instantmesh_mesh_views_w(raw);
    r.views_height = aicore_instantmesh_mesh_views_h(raw);
    r.views_rgb = copyPlane(aicore_instantmesh_mesh_views_rgb(raw),
                            r.views_width * 3, r.views_height);
    const int vertices = aicore_instantmesh_mesh_n_verts(raw),
              triangles = aicore_instantmesh_mesh_n_tris(raw);
    if (vertices < 0 || triangles < 0)
        throw std::runtime_error("invalid mesh dimensions");
    r.vertices = copyTensor(aicore_instantmesh_mesh_verts(raw),
                            static_cast<size_t>(vertices) * 3);
    r.triangles = copyIndices(aicore_instantmesh_mesh_tris(raw), triangles);
    r.colors = copyTensor(aicore_instantmesh_mesh_vcolors(raw),
                          static_cast<size_t>(vertices) * 3);
    r.uv = copyTensor(aicore_instantmesh_mesh_uvs(raw),
                      static_cast<size_t>(triangles) * 6);
    r.texture_width = aicore_instantmesh_mesh_texture_w(raw);
    r.texture_height = aicore_instantmesh_mesh_texture_h(raw);
    r.texture_channels = 4;
    if (const auto* texture = aicore_instantmesh_mesh_texture(raw)) {
        size_t n = multiViewElements(1, r.texture_height, r.texture_width) * 4;
        r.texture.assign(texture, texture + n);
    }
    aicore_instantmesh_last_pipeline_timings(impl_->context.get(), &r.timings);
    return r;
}

std::vector<uint8_t> InstantMeshSession::BakeGlb(const MeshResult& mesh) {
    if (mesh.vertices.empty() || mesh.vertices.size() % 3 ||
        mesh.vertices.size() / 3 > INT32_MAX || mesh.triangles.empty() ||
        mesh.triangles.size() % 3 || mesh.triangles.size() / 3 > INT32_MAX ||
        (!mesh.uv.empty() && mesh.uv.size() != mesh.vertices.size() / 3 * 2))
        throw std::invalid_argument("invalid mesh arrays");
    for (int32_t index : mesh.triangles)
        if (index < 0 || static_cast<size_t>(index) >= mesh.vertices.size() / 3)
            throw std::invalid_argument("triangle index out of range");
    if (!mesh.texture.empty() &&
        (mesh.uv.empty() || mesh.texture_width <= 0 ||
         mesh.texture_height <= 0 ||
         mesh.texture.size() != static_cast<size_t>(mesh.texture_width) *
                                        mesh.texture_height * 4))
        throw std::invalid_argument("texture must be RGBA with UV coordinates");
    char error[2048]{};
    int length = 0;
    std::unique_ptr<void, decltype(&aicore_instantmesh_free_buffer)> bytes(
            aicore_instantmesh_bake_glb(
                    mesh.vertices.data(), mesh.vertices.size() / 3,
                    mesh.triangles.data(), mesh.triangles.size() / 3,
                    mesh.uv.empty() ? nullptr : mesh.uv.data(),
                    mesh.texture.empty() ? nullptr : mesh.texture.data(),
                    mesh.texture_width, mesh.texture_height, &length, error,
                    sizeof(error)),
            aicore_instantmesh_free_buffer);
    if (!bytes || length <= 0) throw std::runtime_error(nativeError(error));
    const auto* data = static_cast<const uint8_t*>(bytes.get());
    return std::vector<uint8_t>(data, data + length);
}
std::vector<uint8_t> InstantMeshSession::PreprocessImage(
        const aicore_image_view& image, int out_size) {
    if (out_size < 1 || out_size > 4096)
        throw std::invalid_argument("out_size must be in [1,4096]");
    std::vector<uint8_t> rgb(static_cast<size_t>(out_size) * out_size * 3);
    char error[2048]{};
    if (aicore_instantmesh_preprocess_image_view(&image, out_size, rgb.data(),
                                                 error, sizeof(error)))
        throw std::runtime_error(nativeError(error));
    return rgb;
}

}  // namespace aicore
}  // namespace cloudViewer
