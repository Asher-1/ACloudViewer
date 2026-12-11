// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/rmbg/Rmbg.h"

#include <initializer_list>
#include <stdexcept>

#include "aicore/rmbg_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct RmbgSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_rmbg_ctx, aicore_rmbg_free> context{nullptr,
                                                           aicore_rmbg_free};
};

RmbgSession::RmbgSession(const std::string& model_path,
                         const std::string& device,
                         int threads,
                         const std::string& math_profile,
                         bool normalized_linear_matting,
                         bool cuda_f16_gemm,
                         int cuda_f16_min_stage,
                         bool cuda_nn_gemm,
                         bool vulkan_qkv_layout,
                         const std::string& vulkan_deform_project,
                         const std::string& vulkan_flash_attn)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    const auto oneOf = [](const std::string& value,
                          std::initializer_list<const char*> choices) {
        for (const char* choice : choices)
            if (value == choice) return true;
        return false;
    };
    if (!oneOf(math_profile,
               {"default", "optimized", "strict", "fast", "unsafe-fast"}))
        throw std::invalid_argument("unsupported RMBG math profile");
    if (cuda_f16_min_stage < 0)
        throw std::invalid_argument("cuda_f16_min_stage must be nonnegative");
    if (!oneOf(vulkan_deform_project, {"off", "on", "coop"}))
        throw std::invalid_argument("unsupported Vulkan deform project mode");
    if (!oneOf(vulkan_flash_attn,
               {"off", "scalar", "coop", "coop0", "coop1", "coop2", "coop3"}))
        throw std::invalid_argument("unsupported Vulkan flash attention mode");
    NativeOwner<aicore_rmbg_options, aicore_rmbg_options_free> options(
            aicore_rmbg_options_new(), aicore_rmbg_options_free);
    if (!options) throw std::bad_alloc();
    aicore_rmbg_options_set_device(options.get(), device.c_str());
    aicore_rmbg_options_set_threads(options.get(), threads);
    aicore_rmbg_options_set_math_profile(options.get(), math_profile.c_str());
    aicore_rmbg_options_set_normalized_linear_matting(
            options.get(), normalized_linear_matting);
    aicore_rmbg_options_set_cuda_f16_gemm(options.get(), cuda_f16_gemm);
    aicore_rmbg_options_set_cuda_f16_min_stage(options.get(),
                                               cuda_f16_min_stage);
    aicore_rmbg_options_set_cuda_nn_gemm(options.get(), cuda_nn_gemm);
    aicore_rmbg_options_set_vulkan_qkv_layout(options.get(), vulkan_qkv_layout);
    aicore_rmbg_options_set_vulkan_deform_project(
            options.get(), vulkan_deform_project.c_str());
    aicore_rmbg_options_set_vulkan_flash_attn(options.get(),
                                              vulkan_flash_attn.c_str());
    impl_->context.reset(
            aicore_rmbg_load_opts(model_path.c_str(), options.get()));
    if (!aicore_rmbg_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_rmbg_last_error(impl_->context.get())));
}

RmbgSession::~RmbgSession() = default;

void RmbgSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

MatteResult RmbgSession::Infer(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("RmbgSession is closed");
    uint8_t* data = nullptr;
    int32_t width = 0, height = 0;
    const int status = aicore_rmbg_alpha_mat_image_view(
            impl_->context.get(), &image, &data, &width, &height);
    std::unique_ptr<void, decltype(&aicore_rmbg_free_buffer)> owner(
            data, aicore_rmbg_free_buffer);
    if (status != 0)
        throw std::runtime_error(
                nativeError(aicore_rmbg_last_error(impl_->context.get())));
    MatteResult result;
    result.width = width;
    result.height = height;
    result.alpha = copyPlane(data, width, height);
    aicore_rmbg_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
