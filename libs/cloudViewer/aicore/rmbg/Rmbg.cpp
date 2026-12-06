// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/rmbg/Rmbg.h"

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
                         int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_rmbg_options, aicore_rmbg_options_free> options(
            aicore_rmbg_options_new(), aicore_rmbg_options_free);
    if (!options) throw std::bad_alloc();
    aicore_rmbg_options_set_device(options.get(), device.c_str());
    aicore_rmbg_options_set_threads(options.get(), threads);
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
