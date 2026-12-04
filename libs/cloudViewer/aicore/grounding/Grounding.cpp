// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/grounding/Grounding.h"

#include "aicore/grounding_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct GroundingSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_grounding_ctx, aicore_grounding_free> context{
            nullptr, aicore_grounding_free};
};

GroundingSession::GroundingSession(const std::string& model_path,
                                   const std::string& device,
                                   int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    auto options = aicore_grounding_default_options();
    options.model_path = model_path.c_str();
    options.device = device.c_str();
    options.threads = threads;
    impl_->context.reset(aicore_grounding_create(&options));
    if (!aicore_grounding_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_grounding_last_error(impl_->context.get())));
}

GroundingSession::~GroundingSession() = default;

void GroundingSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

GroundingResult GroundingSession::Infer(
        const aicore_image_view& image,
        const std::string& text,
        const std::string& keywords,
        float box_threshold,
        float text_threshold,
        const std::vector<std::array<float, 4>>& exemplars) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GroundingSession is closed");
    auto request = aicore_grounding_default_request();
    request.text = text.c_str();
    request.keywords = keywords.c_str();
    request.box_threshold = box_threshold;
    request.text_threshold = text_threshold;
    std::vector<aicore_grounding_rect> rectangles;
    for (const auto& box : exemplars)
        rectangles.push_back({box[0], box[1], box[2], box[3]});
    request.exemplars = rectangles.data();
    request.exemplar_count = rectangles.size();
    aicore_grounding_result* output = nullptr;
    const int status = aicore_grounding_infer_image(impl_->context.get(),
                                                    &image, &request, &output);
    NativeOwner<aicore_grounding_result, aicore_grounding_result_free> native(
            output, aicore_grounding_result_free);
    if (status || !output)
        throw std::runtime_error(
                nativeError(aicore_grounding_last_error(impl_->context.get())));
    if ((output->detection_count && !output->detections) ||
        (output->token_count && !output->token_ids) ||
        output->query_count > SIZE_MAX / 4 ||
        (output->token_count &&
         output->query_count > SIZE_MAX / output->token_count) ||
        (output->query_count &&
         (!output->boxes_cxcywh ||
          (output->token_count && !output->token_logits))))
        throw std::runtime_error("invalid grounding result");
    GroundingResult result;
    for (size_t i = 0; i < output->detection_count; ++i) {
        const auto& d = output->detections[i];
        result.detections.detections.push_back(
                {d.box.x1, d.box.y1, d.box.x2, d.box.y2, d.score, -1});
        result.detections.labels.emplace_back(d.label ? d.label : "");
    }
    result.query_count = output->query_count;
    if (output->token_count)
        result.token_ids.assign(output->token_ids,
                                output->token_ids + output->token_count);
    if (output->query_count) {
        result.raw_boxes.assign(output->boxes_cxcywh,
                                output->boxes_cxcywh + output->query_count * 4);
        if (output->token_count)
            result.token_logits.assign(
                    output->token_logits,
                    output->token_logits +
                            output->query_count * output->token_count);
    }
    result.timings = result.detections.timings = output->timings;
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
