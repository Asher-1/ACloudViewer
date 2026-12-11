// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/sam3d/Sam3D.h"

#include "aicore/sam3d_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct Sam3DSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_sam3d_ctx, aicore_sam3d_free> context{nullptr,
                                                             aicore_sam3d_free};
};

Sam3DSession::~Sam3DSession() = default;

void Sam3DSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

Sam3DSession::Sam3DSession(const std::string& models_dir,
                           const std::string& device,
                           int threads,
                           const std::string& precision,
                           const std::string& moge_path,
                           int seed,
                           int ss_steps,
                           int slat_steps,
                           bool scene_attributes,
                           bool pbr,
                           int pbr_texture_size,
                           int pbr_steps,
                           bool strict_ss_attention,
                           bool gs_portable_attention,
                           uint32_t philox_blocks,
                           bool disable_moge_cache)
    : impl_(new Impl) {
    if (pbr_texture_size < 0 || pbr_steps < 0)
        throw std::invalid_argument(
                "PBR texture size and steps must be nonnegative");
    if (!std::filesystem::is_directory(std::filesystem::u8path(models_dir)))
        throw std::invalid_argument("local model directory is unavailable");
    requireDevice(device);
    if (!moge_path.empty()) requireLocalModel(moge_path);
    aicore_sam3d_dtype dtype;
    if (precision == "f32")
        dtype = AICORE_SAM3D_DTYPE_F32;
    else if (precision == "f16")
        dtype = AICORE_SAM3D_DTYPE_F16;
    else if (precision == "q8_0")
        dtype = AICORE_SAM3D_DTYPE_Q8_0;
    else if ((precision == "q4_K" || precision == "q4_k"))
        dtype = AICORE_SAM3D_DTYPE_Q4_K;
    else
        throw std::invalid_argument("unsupported SAM3D precision");
    NativeOwner<aicore_sam3d_options, aicore_sam3d_options_free> options(
            aicore_sam3d_options_new(), aicore_sam3d_options_free);
    if (!options) throw std::bad_alloc();
    aicore_sam3d_options_set_models_dir(options.get(), models_dir.c_str());
    aicore_sam3d_options_set_device(options.get(), device.c_str());
    aicore_sam3d_options_set_threads(options.get(), threads);
    aicore_sam3d_options_set_dtype(options.get(), dtype);
    if (!moge_path.empty())
        aicore_sam3d_options_set_moge_gguf(options.get(), moge_path.c_str());
    aicore_sam3d_options_set_seed(options.get(), seed);
    aicore_sam3d_options_set_steps(options.get(), ss_steps, slat_steps);
    aicore_sam3d_options_set_scene_attributes(options.get(), scene_attributes);
    aicore_sam3d_options_set_pbr(options.get(), pbr, pbr_texture_size,
                                 pbr_steps);
    aicore_sam3d_options_set_strict_ss_attention(options.get(),
                                                 strict_ss_attention);
    aicore_sam3d_options_set_gs_portable_attention(options.get(),
                                                   gs_portable_attention);
    aicore_sam3d_options_set_philox_blocks(options.get(), philox_blocks);
    aicore_sam3d_options_set_disable_moge_cache(options.get(),
                                                disable_moge_cache);
    char error[2048]{};
    impl_->context.reset(
            aicore_sam3d_load_opts(options.get(), error, sizeof(error)));
    if (!impl_->context) throw std::runtime_error(nativeError(error));
    if (!aicore_sam3d_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_sam3d_last_error(impl_->context.get())));
}

int Sam3DSession::GetCapabilities() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("Sam3DSession is closed");
    return aicore_sam3d_caps(impl_->context.get());
}

MeshResult Sam3DSession::Generate(const aicore_image_view& image,
                                  const aicore_image_view* mask,
                                  bool decode_mesh,
                                  const std::string& output_ply) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("Sam3DSession is closed");
    NativeOwner<aicore_sam3d_result, aicore_sam3d_result_free> result(
            aicore_sam3d_generate(
                    impl_->context.get(), &image, mask,
                    output_ply.empty() ? nullptr : output_ply.c_str(),
                    decode_mesh, nullptr, nullptr),
            aicore_sam3d_result_free);
    if (!result)
        throw std::runtime_error(
                nativeError(aicore_sam3d_last_error(impl_->context.get())));
    auto* raw = result.get();
    MeshResult r;
    int vertices = aicore_sam3d_result_mesh_vertex_count(raw),
        triangles = aicore_sam3d_result_mesh_triangle_count(raw);
    const int64_t gaussians = aicore_sam3d_result_gaussian_count(raw);
    if (vertices < 0 || triangles < 0 || gaussians < 0 ||
        static_cast<uint64_t>(gaussians) > SIZE_MAX / 4 / sizeof(float))
        throw std::runtime_error("invalid mesh or Gaussian dimensions");
    r.vertices = copyTensor(aicore_sam3d_result_mesh_vertices(raw),
                            static_cast<size_t>(vertices) * 3);
    r.normals = copyTensor(aicore_sam3d_result_mesh_normals(raw),
                           static_cast<size_t>(vertices) * 3);
    const uint32_t* indices = aicore_sam3d_result_mesh_triangles(raw);
    for (size_t i = 0; indices && i < static_cast<size_t>(triangles) * 3; ++i) {
        if (indices[i] > INT32_MAX)
            throw std::runtime_error("mesh index exceeds supported range");
        r.triangles.push_back(static_cast<int32_t>(indices[i]));
    }
    const float* attrs = aicore_sam3d_result_mesh_vertex_attrs(raw);
    if (attrs)
        for (int i = 0; i < vertices; ++i)
            r.colors.insert(r.colors.end(), attrs + static_cast<size_t>(i) * 6,
                            attrs + static_cast<size_t>(i) * 6 + 3);
    r.centers = copyTensor(aicore_sam3d_result_splat_centers(raw),
                           static_cast<size_t>(gaussians) * 3);
    r.rgb = copyTensor(aicore_sam3d_result_splat_rgb(raw),
                       static_cast<size_t>(gaussians) * 3);
    r.sh0 = copyTensor(aicore_sam3d_result_splat_sh0(raw),
                       static_cast<size_t>(gaussians) * 3);
    r.log_scale = copyTensor(aicore_sam3d_result_splat_log_scale(raw),
                             static_cast<size_t>(gaussians) * 3);
    r.opacity_logit =
            copyTensor(aicore_sam3d_result_splat_opacity_logit(raw), gaussians);
    r.rotation = copyTensor(aicore_sam3d_result_splat_rot_ply(raw),
                            static_cast<size_t>(gaussians) * 4);
    r.pose = copyTensor(aicore_sam3d_result_pose(raw), 10);
    r.uv = copyTensor(aicore_sam3d_result_pbr_uv(raw),
                      static_cast<size_t>(vertices) * 2);
    r.texture_width = aicore_sam3d_result_pbr_texture_width(raw);
    r.texture_height = aicore_sam3d_result_pbr_texture_height(raw);
    r.texture_channels = 4;
    if (const auto* texture = aicore_sam3d_result_pbr_texture_rgba(raw)) {
        const size_t n =
                multiViewElements(1, r.texture_height, r.texture_width) * 4;
        r.texture.assign(texture, texture + n);
    }
    size_t glb_size = 0;
    if (const auto* glb = aicore_sam3d_result_pbr_glb(raw, &glb_size))
        r.pbr_glb.assign(glb, glb + glb_size);
    aicore_sam3d_last_pipeline_timings(impl_->context.get(), &r.timings);
    return r;
}

}  // namespace aicore
}  // namespace cloudViewer
