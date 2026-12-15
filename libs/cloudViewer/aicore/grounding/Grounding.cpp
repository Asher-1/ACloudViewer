// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/grounding/Grounding.h"

#include "aicore/grounding_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"
#include "cloudViewer/aicore/sam3/SamPrivate.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

namespace {

GroundingResult copyResult(const aicore_grounding_result& output,
                           size_t logit_columns) {
    if ((output.detection_count && !output.detections) ||
        (output.token_count && !output.token_ids) ||
        output.query_count > SIZE_MAX / 4 ||
        (logit_columns && output.query_count > SIZE_MAX / logit_columns) ||
        (output.query_count &&
         (!output.boxes_cxcywh || (logit_columns && !output.token_logits))))
        throw std::runtime_error("invalid grounding result");
    GroundingResult result;
    for (size_t i = 0; i < output.detection_count; ++i) {
        const auto& d = output.detections[i];
        result.detections.detections.push_back(
                {d.box.x1, d.box.y1, d.box.x2, d.box.y2, d.score, -1});
        result.detections.labels.emplace_back(d.label ? d.label : "");
    }
    result.query_count = output.query_count;
    if (output.token_count)
        result.token_ids.assign(output.token_ids,
                                output.token_ids + output.token_count);
    if (output.query_count) {
        result.raw_boxes.assign(output.boxes_cxcywh,
                                output.boxes_cxcywh + output.query_count * 4);
        if (logit_columns)
            result.token_logits.assign(
                    output.token_logits,
                    output.token_logits + output.query_count * logit_columns);
    }
    result.timings = result.detections.timings = output.timings;
    return result;
}

}  // namespace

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

std::string GroundingSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GroundingSession is closed");
    return aicore_grounding_context_device(impl_->context.get());
}

std::string GroundingSession::GetFamily() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GroundingSession is closed");
    return aicore_grounding_context_family(impl_->context.get());
}

GroundingSegmentResult GroundingSession::Segment(
        SamSession& segmenter,
        const aicore_image_view& image,
        const std::string& text,
        const std::string& keywords,
        float box_threshold,
        float text_threshold,
        const std::vector<std::array<float, 4>>& exemplars,
        const std::vector<std::array<float, 2>>& positive_points,
        const std::vector<std::array<float, 2>>& negative_points,
        const std::vector<float>& box,
        bool multimask,
        bool crop_to_box,
        double crop_padding_ratio) {
    std::scoped_lock lock(impl_->mutex, segmenter.impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GroundingSession is closed");
    if (!segmenter.impl_->context)
        throw std::runtime_error("SamSession is closed");
    if (!box.empty() && box.size() != 4)
        throw std::invalid_argument("box must contain four coordinates");
    if (positive_points.size() > INT32_MAX ||
        negative_points.size() > INT32_MAX)
        throw std::invalid_argument("too many prompt points");
    aicore_grounding_segment_request request{};
    request.struct_size = sizeof(request);
    request.abi_version = AICORE_GROUNDING_ABI_VERSION;
    request.detection = aicore_grounding_default_request();
    request.detection.text = text.c_str();
    request.detection.keywords = keywords.c_str();
    request.detection.box_threshold = box_threshold;
    request.detection.text_threshold = text_threshold;
    std::vector<aicore_grounding_rect> rectangles;
    for (const auto& b : exemplars)
        rectangles.push_back({b[0], b[1], b[2], b[3]});
    request.detection.exemplars = rectangles.data();
    request.detection.exemplar_count = rectangles.size();
    std::vector<aicore_sam3_point> positive, negative;
    for (const auto& p : positive_points) positive.push_back({p[0], p[1]});
    for (const auto& p : negative_points) negative.push_back({p[0], p[1]});
    request.point_prompt.pos_points = positive.data();
    request.point_prompt.n_pos_points = static_cast<int>(positive.size());
    request.point_prompt.neg_points = negative.data();
    request.point_prompt.n_neg_points = static_cast<int>(negative.size());
    if (!box.empty())
        request.point_prompt.box = {box[0], box[1], box[2], box[3]};
    request.point_prompt.use_box = !box.empty();
    request.point_prompt.multimask = multimask;
    request.crop_to_box = crop_to_box;
    request.crop_padding_ratio = crop_padding_ratio;
    aicore_grounding_segment_result* raw = nullptr;
    const int status = aicore_grounding_segment_image(
            impl_->context.get(), segmenter.impl_->context.get(), &image,
            &request, &raw);
    NativeOwner<aicore_grounding_segment_result,
                aicore_grounding_segment_result_free>
            owner(raw, aicore_grounding_segment_result_free);
    if (status || !raw)
        throw std::runtime_error(
                nativeError(aicore_grounding_last_error(impl_->context.get())));
    if (raw->segment_count && !raw->segments)
        throw std::runtime_error("invalid grounding segments");
    GroundingSegmentResult r;
    for (size_t i = 0; i < raw->segment_count; ++i) {
        const auto& s = raw->segments[i];
        const auto& d = s.detection;
        r.detections.detections.push_back(
                {d.box.x1, d.box.y1, d.box.x2, d.box.y2, d.score, -1});
        r.detections.labels.emplace_back(d.label ? d.label : "");
        r.mask_scores.push_back(s.mask_score);
        MatteResult mask;
        mask.width = s.mask.width;
        mask.height = s.mask.height;
        if (!s.mask.data || mask.width <= 0 || mask.height <= 0 ||
            s.mask.row_stride_bytes < static_cast<size_t>(mask.width))
            throw std::runtime_error("invalid grounding mask");
        mask.alpha.resize(static_cast<size_t>(mask.width) * mask.height);
        for (int y = 0; y < mask.height; ++y) {
            const auto* row = static_cast<const uint8_t*>(s.mask.data) +
                              y * s.mask.row_stride_bytes;
            for (int x = 0; x < mask.width; ++x)
                mask.alpha[static_cast<size_t>(y) * mask.width + x] = row[x];
        }
        r.masks.push_back(std::move(mask));
    }
    r.timings = r.detections.timings = raw->timings;
    return r;
}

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
    return copyResult(*output, output->token_count);
}

GroundingResult GroundingSession::Propose(const aicore_image_view& image,
                                          const std::string& mode,
                                          float score_threshold,
                                          float iou_threshold) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GroundingSession is closed");
    if (mode != "coarse" && mode != "fine")
        throw std::invalid_argument("UPN mode must be coarse or fine");
    auto request = aicore_grounding_default_proposal_request();
    request.mode = mode == "fine" ? AICORE_GROUNDING_PROPOSAL_FINE
                                  : AICORE_GROUNDING_PROPOSAL_COARSE;
    request.score_threshold = score_threshold;
    request.iou_threshold = iou_threshold;
    aicore_grounding_result* output = nullptr;
    const int status = aicore_grounding_propose_image(
            impl_->context.get(), &image, &request, &output);
    NativeOwner<aicore_grounding_result, aicore_grounding_result_free> native(
            output, aicore_grounding_result_free);
    if (status || !output)
        throw std::runtime_error(
                nativeError(aicore_grounding_last_error(impl_->context.get())));
    return copyResult(*output, 1);
}

}  // namespace aicore
}  // namespace cloudViewer
