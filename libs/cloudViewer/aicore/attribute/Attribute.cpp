// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/attribute/Attribute.h"

#include "aicore/attribute_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct AttributeSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_attribute_ctx, aicore_attribute_free> context{
            nullptr, aicore_attribute_free};
};

AttributeSession::AttributeSession(const std::string& model_path,
                                   const std::string& device,
                                   int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    auto options = aicore_attribute_default_options();
    options.model_path = model_path.c_str();
    options.device = device.c_str();
    options.threads = threads;
    impl_->context.reset(aicore_attribute_create(&options));
    if (!aicore_attribute_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_attribute_last_error(impl_->context.get())));
}

AttributeSession::~AttributeSession() = default;

void AttributeSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

AttributeResult AttributeSession::Infer(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("AttributeSession is closed");
    aicore_attribute_result* output = nullptr;
    const int status =
            aicore_attribute_run(impl_->context.get(), &image, &output);
    NativeOwner<aicore_attribute_result, aicore_attribute_result_free> owner(
            output, aicore_attribute_result_free);
    if (status || !output)
        throw std::runtime_error(
                nativeError(aicore_attribute_last_error(impl_->context.get())));
    if ((output->attribute_count && !output->attributes) ||
        (output->probability_count && !output->probabilities))
        throw std::runtime_error("invalid attribute output");
    AttributeResult result;
    result.label = output->label ? output->label : "";
    result.width = output->width;
    result.height = output->height;
    for (size_t i = 0; i < output->attribute_count; ++i) {
        const auto& item = output->attributes[i];
        result.attributes.push_back({item.name ? item.name : "",
                                     item.value ? item.value : "", item.score,
                                     item.probability_index});
    }
    if (output->probability_count)
        result.probabilities.assign(
                output->probabilities,
                output->probabilities + output->probability_count);
    aicore_attribute_last_pipeline_timings(impl_->context.get(),
                                           &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
