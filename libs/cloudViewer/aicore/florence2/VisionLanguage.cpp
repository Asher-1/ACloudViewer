// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/florence2/VisionLanguage.h"

#include "aicore/vision_language_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct VisionLanguageSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_vision_language_ctx, aicore_vision_language_free>
            context{nullptr, aicore_vision_language_free};
};

VisionLanguageSession::VisionLanguageSession(const std::string& model_path,
                                             const std::string& device,
                                             int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    auto options = aicore_vision_language_default_options();
    options.model_path = model_path.c_str();
    options.device = device.c_str();
    options.threads = threads;
    impl_->context.reset(aicore_vision_language_create(&options));
    if (!aicore_vision_language_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_vision_language_last_error(impl_->context.get())));
}

VisionLanguageSession::~VisionLanguageSession() = default;

void VisionLanguageSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

VisionLanguageResult VisionLanguageSession::Infer(
        const aicore_image_view& image,
        const std::string& task,
        const std::string& text,
        int maximum_tokens,
        int beams,
        const std::vector<float>& region) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("VisionLanguageSession is closed");
    auto request = aicore_vision_language_default_request();
    request.task = task.c_str();
    request.text_input = text.c_str();
    request.max_new_tokens = maximum_tokens;
    request.num_beams = beams;
    if (!region.empty()) {
        if (region.size() != 4)
            throw std::invalid_argument("region must contain four coordinates");
        request.has_region = 1;
        std::copy_n(region.begin(), 4, request.region);
    }
    aicore_vision_language_result* output = nullptr;
    const int status = aicore_vision_language_infer_image(
            impl_->context.get(), &image, &request, &output);
    NativeOwner<aicore_vision_language_result,
                aicore_vision_language_result_free>
            native(output, aicore_vision_language_result_free);
    if (status || !output)
        throw std::runtime_error(nativeError(
                aicore_vision_language_last_error(impl_->context.get())));
    VisionLanguageResult result;
    result.text = output->text ? output->text : "";
    result.raw_text = output->raw_text ? output->raw_text : "";
    if ((output->token_count && !output->token_ids) ||
        (output->region_count && !output->regions))
        throw std::runtime_error("invalid vision language result");
    if (output->token_count)
        result.token_ids.assign(output->token_ids,
                                output->token_ids + output->token_count);
    for (size_t i = 0; i < output->region_count; ++i) {
        const auto& source = output->regions[i];
        if (source.point_count && !source.points)
            throw std::runtime_error("invalid vision region");
        VisionRegion copy;
        copy.geometry = source.geometry;
        copy.group_index = source.group_index;
        copy.label = source.label ? source.label : "";
        for (size_t p = 0; p < source.point_count; ++p)
            copy.points.push_back({source.points[p].x, source.points[p].y});
        result.regions.push_back(std::move(copy));
    }
    result.timings = output->timings;
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
