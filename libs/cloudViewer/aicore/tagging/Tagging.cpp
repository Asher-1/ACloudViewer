// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/tagging/Tagging.h"

#include "aicore/tagging_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct TaggingSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_tagging_ctx, aicore_tagging_free> context{
            nullptr, aicore_tagging_free};
};

TaggingSession::TaggingSession(const std::string& model_path,
                               const std::string& device,
                               int threads,
                               bool generate_caption)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    auto options = aicore_tagging_default_options();
    options.model_path = model_path.c_str();
    options.device = device.c_str();
    options.threads = threads;
    options.generate_caption = generate_caption;
    impl_->context.reset(aicore_tagging_create(&options));
    if (!aicore_tagging_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_tagging_last_error(impl_->context.get())));
}

TaggingSession::~TaggingSession() = default;

std::string TaggingSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TaggingSession is closed");
    return aicore_tagging_context_device(impl_->context.get());
}

void TaggingSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

TaggingResult TaggingSession::Infer(const aicore_image_view& image,
                                    float threshold,
                                    const std::string& specified_tags,
                                    float threshold_epsilon,
                                    bool opencv_resize) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("TaggingSession is closed");
    auto request = aicore_tagging_default_request_v2();
    request.threshold = threshold;
    request.specified_tags = specified_tags.c_str();
    request.threshold_epsilon = threshold_epsilon;
    request.resize_mode = opencv_resize ? AICORE_TAGGING_RESIZE_OPENCV
                                        : AICORE_TAGGING_RESIZE_OFFICIAL;
    aicore_tagging_result* output = nullptr;
    const int status = aicore_tagging_infer_image_v2(impl_->context.get(),
                                                     &image, &request, &output);
    NativeOwner<aicore_tagging_result, aicore_tagging_result_free> owner(
            output, aicore_tagging_result_free);
    if (status != 0 || !output)
        throw std::runtime_error(
                nativeError(aicore_tagging_last_error(impl_->context.get())));
    TaggingResult result;
    if (output->tag_count && !output->tags)
        throw std::runtime_error("invalid tagging output");
    for (size_t i = 0; i < output->tag_count; ++i) {
        const auto& tag = output->tags[i];
        result.tags.push_back({tag.index, tag.name ? tag.name : "", tag.logit,
                               tag.probability, tag.threshold,
                               tag.selected != 0});
    }
    result.caption = output->caption ? output->caption : "";
    result.timings = output->timings;
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
