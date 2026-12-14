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

namespace {
MeshResult copyTrellis(aicore_trellis_mesh* raw) {
    MeshResult r;
    r.rmbg_width = aicore_trellis_mesh_rmbg_w(raw);
    r.rmbg_height = aicore_trellis_mesh_rmbg_h(raw);
    r.rmbg_rgba = copyPlane(aicore_trellis_mesh_rmbg_rgba(raw),
                            r.rmbg_width * 4, r.rmbg_height);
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
    return r;
}
void requireMesh(const MeshResult& mesh) {
    if (mesh.vertices.empty() || mesh.vertices.size() % 3 ||
        mesh.vertices.size() / 3 > INT32_MAX || mesh.triangles.empty() ||
        mesh.triangles.size() % 3 || mesh.triangles.size() / 3 > INT32_MAX ||
        (!mesh.pbr.empty() && mesh.pbr.size() != mesh.vertices.size() * 2))
        throw std::invalid_argument("invalid mesh arrays");
    for (int32_t index : mesh.triangles)
        if (index < 0 || static_cast<size_t>(index) >= mesh.vertices.size() / 3)
            throw std::invalid_argument("triangle index out of range");
}
}  // namespace

struct TrellisSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_trellis_ctx, aicore_trellis_free> context{
            nullptr, aicore_trellis_free};
};

TrellisSession::~TrellisSession() = default;

std::string TrellisSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TrellisSession is closed");
    return aicore_trellis_backend(impl_->context.get());
}

int TrellisSession::GetCapabilities() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TrellisSession is closed");
    return aicore_trellis_caps(impl_->context.get());
}

std::string TrellisSession::GetBackendNote() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TrellisSession is closed");
    return aicore_trellis_backend_note(impl_->context.get());
}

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
    MeshResult r = copyTrellis(mesh.get());
    aicore_trellis_last_pipeline_timings(impl_->context.get(), &r.timings);
    return r;
}

MeshResult TrellisSession::TextureMesh(const MeshResult& input,
                                       const std::string& image_bytes,
                                       int pipeline,
                                       int background,
                                       uint64_t seed,
                                       int texture_steps) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TrellisSession is closed");
    requireMesh(input);
    if (image_bytes.empty() || image_bytes.size() > INT32_MAX)
        throw std::invalid_argument(
                "image_bytes must contain encoded image data");
    if (pipeline == AICORE_TRELLIS_PIPE_AUTO)
        pipeline = input.grid_resolution == 1024 ? AICORE_TRELLIS_PIPE_1024
                                                 : AICORE_TRELLIS_PIPE_512;
    if (pipeline != AICORE_TRELLIS_PIPE_512 &&
        pipeline != AICORE_TRELLIS_PIPE_1024)
        throw std::invalid_argument(
                "texture pipeline must be auto, 512 or 1024");
    if (input.grid_features.size() % 7 ||
        input.grid_features.size() / 7 > INT32_MAX ||
        input.grid_coordinates.size() != input.grid_features.size() / 7 * 3)
        throw std::invalid_argument("invalid mesh grid arrays");
    char error[2048]{};
    NativeOwner<aicore_trellis_mesh, aicore_trellis_mesh_free> mesh(
            aicore_trellis_texture_mesh(
                    impl_->context.get(), input.vertices.data(),
                    input.vertices.size() / 3, input.triangles.data(),
                    input.triangles.size() / 3,
                    input.grid_features.empty() ? nullptr
                                                : input.grid_features.data(),
                    input.grid_features.size() / 7,
                    input.grid_coordinates.empty()
                            ? nullptr
                            : input.grid_coordinates.data(),
                    input.grid_resolution, pipeline, image_bytes.data(),
                    image_bytes.size(), background, seed, texture_steps,
                    nullptr, nullptr, error, sizeof(error)),
            aicore_trellis_mesh_free);
    if (!mesh) throw std::runtime_error(nativeError(error));
    auto result = copyTrellis(mesh.get());
    aicore_trellis_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}
bool TrellisSession::PrintRemeshAvailable() {
    return aicore_trellis_print_remesh_available() != 0;
}
MeshResult TrellisSession::PrepareMesh(const MeshResult& input,
                                       int component_filter) {
    requireMesh(input);
    char error[2048]{};
    NativeOwner<aicore_trellis_mesh, aicore_trellis_mesh_free> mesh(
            aicore_trellis_prepare_mesh(
                    input.vertices.data(), input.vertices.size() / 3,
                    input.triangles.data(), input.triangles.size() / 3,
                    input.pbr.empty() ? nullptr : input.pbr.data(),
                    component_filter, error, sizeof(error)),
            aicore_trellis_mesh_free);
    if (!mesh) throw std::runtime_error(nativeError(error));
    return copyTrellis(mesh.get());
}
MeshResult TrellisSession::PreparePrintMesh(const MeshResult& input,
                                            int component_filter,
                                            float alpha_ratio,
                                            float offset_ratio) {
    requireMesh(input);
    char error[2048]{};
    NativeOwner<aicore_trellis_mesh, aicore_trellis_mesh_free> mesh(
            aicore_trellis_prepare_print_mesh(
                    input.vertices.data(), input.vertices.size() / 3,
                    input.triangles.data(), input.triangles.size() / 3,
                    input.pbr.empty() ? nullptr : input.pbr.data(),
                    component_filter, alpha_ratio, offset_ratio, error,
                    sizeof(error)),
            aicore_trellis_mesh_free);
    if (!mesh) throw std::runtime_error(nativeError(error));
    return copyTrellis(mesh.get());
}
std::vector<uint8_t> TrellisSession::BakeGlb(const MeshResult& input,
                                             int texture_size,
                                             int component_filter) {
    requireMesh(input);

    char error[2048]{};
    int length = 0;
    std::unique_ptr<void, decltype(&aicore_trellis_free_buffer)> bytes(
            aicore_trellis_bake_glb(
                    input.vertices.data(), input.vertices.size() / 3,
                    input.triangles.data(), input.triangles.size() / 3,
                    input.pbr.empty() ? nullptr : input.pbr.data(),
                    texture_size, component_filter, &length, error,
                    sizeof(error)),
            aicore_trellis_free_buffer);
    if (!bytes || length <= 0) throw std::runtime_error(nativeError(error));
    const auto* data = static_cast<const uint8_t*>(bytes.get());
    return std::vector<uint8_t>(data, data + length);
}
std::vector<uint8_t> TrellisSession::BakeProjectedGlb(const MeshResult& target,
                                                      const MeshResult& input,
                                                      int texture_size,
                                                      int component_filter) {
    requireMesh(input);
    requireMesh(target);
    char error[2048]{};
    int length = 0;
    std::unique_ptr<void, decltype(&aicore_trellis_free_buffer)> bytes(
            aicore_trellis_bake_projected_glb(
                    target.vertices.data(), target.vertices.size() / 3,
                    target.triangles.data(), target.triangles.size() / 3,
                    input.vertices.data(), input.vertices.size() / 3,
                    input.triangles.data(), input.triangles.size() / 3,
                    input.pbr.empty() ? nullptr : input.pbr.data(),
                    texture_size, component_filter, &length, error,
                    sizeof(error)),
            aicore_trellis_free_buffer);
    if (!bytes || length <= 0) throw std::runtime_error(nativeError(error));
    const auto* data = static_cast<const uint8_t*>(bytes.get());
    return std::vector<uint8_t>(data, data + length);
}

}  // namespace aicore
}  // namespace cloudViewer
