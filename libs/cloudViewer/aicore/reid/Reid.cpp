// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/reid/Reid.h"

#include "aicore/reid_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct ReidSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_reid_ctx, aicore_reid_free> context{nullptr,
                                                           aicore_reid_free};
};

ReidSession::ReidSession(const std::string& model_path,
                         const std::string& device,
                         int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_reid_options, aicore_reid_options_free> options(
            aicore_reid_options_new(), aicore_reid_options_free);
    if (!options) throw std::bad_alloc();
    aicore_reid_options_set_device(options.get(), device.c_str());
    aicore_reid_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_reid_load_opts(model_path.c_str(), options.get()));
    if (!aicore_reid_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_reid_last_error(impl_->context.get())));
}

ReidSession::~ReidSession() = default;

std::string ReidSession::Device() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("ReidSession is closed");
    return aicore_reid_context_device(impl_->context.get());
}

void ReidSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

EmbeddingResult ReidSession::Embed(
        const aicore_image_view& image,
        const std::vector<std::array<float, 4>>& boxes) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("ReidSession is closed");
    if (boxes.size() > INT32_MAX) throw std::invalid_argument("too many boxes");
    EmbeddingResult result;
    float* data = nullptr;
    const int status = aicore_reid_embed_image(
            impl_->context.get(), &image,
            boxes.empty() ? nullptr : boxes.front().data(),
            static_cast<int32_t>(boxes.size()), &data, &result.count,
            &result.dimension);
    std::unique_ptr<void, decltype(&aicore_reid_free_buffer)> owner(
            data, aicore_reid_free_buffer);
    if (status != 0)
        throw std::runtime_error(
                nativeError(aicore_reid_last_error(impl_->context.get())));
    if (result.count < 0 || result.dimension < 0 ||
        (result.count && (!data || result.dimension == 0)))
        throw std::runtime_error("invalid embedding result");
    if (result.count)
        result.embeddings = copyPlane(data, result.dimension, result.count);
    aicore_reid_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
