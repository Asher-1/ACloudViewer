// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <cmath>

#include "aicore/sam3_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"
#include "cloudViewer/aicore/sam3/SamPrivate.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

SamSession::~SamSession() = default;

std::string SamSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    return aicore_sam3_context_backend_name(impl_->context.get());
}

int SamSession::GetModelType() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    return aicore_sam3_context_model_type(impl_->context.get());
}

bool SamSession::GetVisualOnly() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    return aicore_sam3_context_visual_only(impl_->context.get());
}

void SamSession::Encode(const aicore_image_view& image, bool pvs_only) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (aicore_sam3_encode_image_view(impl_->context.get(), &image, pvs_only))
        throw std::runtime_error(
                nativeError(aicore_sam3_last_error(impl_->context.get())));
}

void SamSession::SetScoreThreshold(float score_threshold) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (aicore_sam3_set_score_threshold(impl_->context.get(), score_threshold))
        throw std::runtime_error(
                nativeError(aicore_sam3_last_error(impl_->context.get())));
}

bool SamSession::HasEncodedImage() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    return aicore_sam3_has_encoded_image(impl_->context.get()) != 0;
}

static ExemplarCountingResult copyCountResult(aicore_sam3_ctx* context,
                                              aicore_sam3_count_result* raw) {
    if (!raw)
        throw std::runtime_error(nativeError(aicore_sam3_last_error(context)));
    NativeOwner<aicore_sam3_count_result, aicore_sam3_count_result_free> owner(
            raw, aicore_sam3_count_result_free);
    ExemplarCountingResult result;
    const auto copy = [&](bool candidates) {
        const int size = candidates ? aicore_sam3_count_candidate_size(raw)
                                    : aicore_sam3_count_result_size(raw);
        auto& boxes = candidates ? result.candidate_boxes : result.boxes;
        auto& scores = candidates ? result.candidate_scores : result.scores;
        for (int i = 0; i < size; ++i) {
            aicore_sam3_box box{};
            float score = 0;
            const int status = candidates ? aicore_sam3_count_candidate_box(
                                                    raw, i, &box, &score)
                                          : aicore_sam3_count_result_box(
                                                    raw, i, &box, &score);
            if (status) throw std::runtime_error("invalid counting result");
            boxes.push_back({box.x0, box.y0, box.x1, box.y1});
            scores.push_back(score);
        }
    };
    copy(false);
    copy(true);
    if (aicore_sam3_last_pipeline_timings(context, &result.timings))
        throw std::runtime_error("counting timings unavailable");
    return result;
}

ExemplarCountingResult SamSession::Count(
        const aicore_image_view& image,
        const std::vector<std::array<float, 4>>& boxes) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (boxes.size() > INT32_MAX)
        throw std::invalid_argument("too many exemplar boxes");
    std::vector<aicore_sam3_box> exemplars;
    for (const auto& b : boxes) exemplars.push_back({b[0], b[1], b[2], b[3]});
    return copyCountResult(impl_->context.get(),
                           aicore_sam3_count_image_view(
                                   impl_->context.get(), exemplars.data(),
                                   static_cast<int>(exemplars.size()), &image));
}

ExemplarCountingResult SamSession::CountExemplars(
        const std::vector<std::array<float, 4>>& boxes) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (boxes.size() > INT32_MAX)
        throw std::invalid_argument("too many exemplar boxes");
    std::vector<aicore_sam3_box> exemplars;
    for (const auto& b : boxes) exemplars.push_back({b[0], b[1], b[2], b[3]});
    return copyCountResult(
            impl_->context.get(),
            aicore_sam3_count_exemplars(impl_->context.get(), exemplars.data(),
                                        static_cast<int>(exemplars.size())));
}

void SamSession::ClearImage() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    impl_->tracker.reset();
    if (aicore_sam3_clear_image(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_sam3_last_error(impl_->context.get())));
}

void SamSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->tracker.reset();
    impl_->context.reset();
}

PromptSegmentationResult copySamResult(aicore_sam3_seg_result* raw) {
    NativeOwner<aicore_sam3_seg_result, aicore_sam3_seg_result_free> owner(
            raw, aicore_sam3_seg_result_free);
    PromptSegmentationResult r;
    const int count = aicore_sam3_seg_det_count(raw);
    if (count < 0) throw std::runtime_error("invalid segmentation count");
    for (int i = 0; i < count; ++i) {
        auto box = aicore_sam3_seg_det_box_at(raw, i);
        r.boxes.push_back({box.x0, box.y0, box.x1, box.y1});
        r.scores.push_back(aicore_sam3_seg_det_score_at(raw, i));
        r.iou.push_back(aicore_sam3_seg_det_iou_at(raw, i));
        r.instance_ids.push_back(aicore_sam3_seg_det_instance_id_at(raw, i));
        const auto view = aicore_sam3_seg_mask_at(raw, i);
        if (!view.data || view.width <= 0 || view.height <= 0 ||
            view.row_stride_bytes < static_cast<size_t>(view.width))
            throw std::runtime_error("invalid segmentation mask");
        MatteResult mask;
        mask.width = view.width;
        mask.height = view.height;
        mask.alpha.resize(multiViewElements(1, view.height, view.width));
        for (int y = 0; y < view.height; ++y)
            std::memcpy(mask.alpha.data() + static_cast<size_t>(y) * view.width,
                        static_cast<const uint8_t*>(view.data) +
                                static_cast<size_t>(y) * view.row_stride_bytes,
                        view.width);
        r.masks.push_back(std::move(mask));
    }
    return r;
}

aicore_sam3_pvs_prompt samPrompt(
        const std::vector<std::array<float, 2>>& positive,
        const std::vector<std::array<float, 2>>& negative,
        const std::vector<float>& box,
        bool multimask,
        std::vector<aicore_sam3_point>& pos,
        std::vector<aicore_sam3_point>& neg) {
    if (positive.size() > INT32_MAX || negative.size() > INT32_MAX ||
        (!box.empty() && box.size() != 4))
        throw std::invalid_argument("invalid segmentation prompt");
    for (const auto& p : positive) pos.push_back({p[0], p[1]});
    for (const auto& p : negative) neg.push_back({p[0], p[1]});
    aicore_sam3_pvs_prompt prompt{};
    prompt.pos_points = pos.data();
    prompt.n_pos_points = static_cast<int>(pos.size());
    prompt.neg_points = neg.data();
    prompt.n_neg_points = static_cast<int>(neg.size());
    prompt.multimask = multimask;
    if (!box.empty()) {
        prompt.box = {box[0], box[1], box[2], box[3]};
        prompt.use_box = 1;
    }
    return prompt;
}

// namespace
SamSession::SamSession(const std::string& model_path,
                       const std::string& device,
                       int threads,
                       int image_size,
                       int sam2_profile,
                       float score_threshold,
                       float nms_threshold,
                       float assoc_iou_threshold,
                       int hotstart_delay,
                       int max_keep_alive,
                       int recondition_every,
                       int fill_hole_area,
                       int original_sam_input_height)
    : impl_(new Impl) {
    for (const float threshold :
         {score_threshold, nms_threshold, assoc_iou_threshold})
        if (!std::isfinite(threshold) || threshold < 0 || threshold > 1)
            throw std::invalid_argument("SAM thresholds must be in [0,1]");
    if (hotstart_delay < 0 || max_keep_alive < 0 || recondition_every < 0 ||
        fill_hole_area < 0)
        throw std::invalid_argument(
                "SAM tracker frame/area controls must be nonnegative");
    if (original_sam_input_height < 1 || original_sam_input_height > 1024)
        throw std::invalid_argument(
                "original_sam_input_height must be in [1,1024]");
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_sam3_options, aicore_sam3_options_free> options(
            aicore_sam3_options_new(), aicore_sam3_options_free);
    if (!options) throw std::bad_alloc();
    if (aicore_sam3_options_set_original_sam_input_height(
                options.get(), original_sam_input_height))
        throw std::invalid_argument("unsupported original SAM input height");
    aicore_sam3_options_set_device(options.get(), device.c_str());
    aicore_sam3_options_set_threads(options.get(), threads);
    aicore_sam3_options_set_score_threshold(options.get(), score_threshold);
    aicore_sam3_options_set_nms_threshold(options.get(), nms_threshold);
    aicore_sam3_options_set_assoc_iou_threshold(options.get(),
                                                assoc_iou_threshold);
    aicore_sam3_options_set_hotstart_delay(options.get(), hotstart_delay);
    aicore_sam3_options_set_max_keep_alive(options.get(), max_keep_alive);
    aicore_sam3_options_set_recondition_every(options.get(), recondition_every);
    aicore_sam3_options_set_fill_hole_area(options.get(), fill_hole_area);
    if (image_size > 0)
        aicore_sam3_options_set_encode_img_size(options.get(), image_size);
    if (aicore_sam3_options_set_sam2_profile(options.get(), sam2_profile))
        throw std::invalid_argument("unsupported SAM2 profile");
    impl_->context.reset(
            aicore_sam3_load_opts(model_path.c_str(), options.get()));
    if (!aicore_sam3_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(aicore_sam3_last_load_error()));
}

PromptSegmentationResult SamSession::GenerateMasks(
        const aicore_image_view& image,
        int points_per_side,
        float pred_iou_threshold,
        float stability_threshold,
        float stability_offset,
        float box_nms_threshold,
        float mask_threshold,
        int min_region_area) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    aicore_sam3_amg_options options;
    aicore_sam3_amg_options_default(&options);
    if (points_per_side < 0 || min_region_area < -1)
        throw std::invalid_argument("invalid automatic mask count or area");
    if (points_per_side) options.points_per_side = points_per_side;
    if (min_region_area != -1) options.min_region_area = min_region_area;
    if (pred_iou_threshold != -1) {
        if (!std::isfinite(pred_iou_threshold) || pred_iou_threshold < 0 ||
            pred_iou_threshold > 1)
            throw std::invalid_argument("invalid pred_iou_threshold");
        options.pred_iou_threshold = pred_iou_threshold;
    }
    if (stability_threshold != -1) {
        if (!std::isfinite(stability_threshold) || stability_threshold < 0 ||
            stability_threshold > 1)
            throw std::invalid_argument("invalid stability_threshold");
        options.stability_threshold = stability_threshold;
    }
    if (box_nms_threshold != -1) {
        if (!std::isfinite(box_nms_threshold) || box_nms_threshold < 0 ||
            box_nms_threshold > 1)
            throw std::invalid_argument("invalid box_nms_threshold");
        options.box_nms_threshold = box_nms_threshold;
    }
    if (stability_offset != -1) {
        if (!std::isfinite(stability_offset) || stability_offset < 0)
            throw std::invalid_argument("invalid stability_offset");
        options.stability_offset = stability_offset;
    }
    if (!std::isnan(mask_threshold)) {
        if (!std::isfinite(mask_threshold))
            throw std::invalid_argument("invalid mask_threshold");
        options.mask_threshold = mask_threshold;
    }
    auto* raw = aicore_sam3_generate_masks_image_view(impl_->context.get(),
                                                      &options, &image);
    if (!raw)
        throw std::runtime_error(
                nativeError(aicore_sam3_last_error(impl_->context.get())));
    auto result = copySamResult(raw);
    aicore_sam3_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

PromptSegmentationResult SamSession::SegmentCrop(
        const aicore_image_view& image,
        const std::array<float, 4>& box,
        const std::vector<std::array<float, 2>>& positive_points,
        const std::vector<std::array<float, 2>>& negative_points,
        bool multimask,
        double padding_ratio) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (positive_points.size() > INT32_MAX ||
        negative_points.size() > INT32_MAX)
        throw std::invalid_argument("too many prompt points");
    std::vector<aicore_sam3_point> positive, negative;
    for (const auto& p : positive_points) positive.push_back({p[0], p[1]});
    for (const auto& p : negative_points) negative.push_back({p[0], p[1]});
    aicore_sam3_pvs_prompt prompt{};
    prompt.pos_points = positive.data();
    prompt.n_pos_points = static_cast<int>(positive.size());
    prompt.neg_points = negative.data();
    prompt.n_neg_points = static_cast<int>(negative.size());
    prompt.box = {box[0], box[1], box[2], box[3]};
    prompt.use_box = 1;
    prompt.multimask = multimask;
    auto* raw = aicore_sam3_segment_pvs_crop_image_view(
            impl_->context.get(), &prompt, &image, padding_ratio);
    if (!raw)
        throw std::runtime_error(
                nativeError(aicore_sam3_last_error(impl_->context.get())));
    auto result = copySamResult(raw);
    aicore_sam3_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

PromptSegmentationResult SamSession::Segment(
        const aicore_image_view& image,
        const std::string& text,
        const std::vector<std::array<float, 2>>& positive_points,
        const std::vector<std::array<float, 2>>& negative_points,
        const std::vector<std::array<float, 4>>& boxes,
        const std::vector<std::array<float, 4>>& negative_boxes,
        bool multimask,
        float score_threshold,
        float nms_threshold) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    requireRgb(image);
    aicore_sam3_seg_result* raw = nullptr;
    if (!text.empty() || !negative_boxes.empty() || boxes.size() > 1) {
        if (!positive_points.empty() || !negative_points.empty())
            throw std::invalid_argument(
                    "text/exemplar prompts cannot be combined with point "
                    "prompts");
        if (boxes.size() > INT32_MAX || negative_boxes.size() > INT32_MAX)
            throw std::invalid_argument("too many exemplar boxes");
        std::vector<aicore_sam3_box> pos, neg;
        for (const auto& box : boxes)
            pos.push_back({box[0], box[1], box[2], box[3]});
        for (const auto& box : negative_boxes)
            neg.push_back({box[0], box[1], box[2], box[3]});
        aicore_sam3_pcs_prompt prompt{text.c_str(),
                                      pos.data(),
                                      static_cast<int>(pos.size()),
                                      neg.data(),
                                      static_cast<int>(neg.size()),
                                      score_threshold,
                                      nms_threshold};
        raw = aicore_sam3_segment_pcs_image_view(impl_->context.get(), &prompt,
                                                 &image);
    } else {
        std::vector<aicore_sam3_point> pos, neg;
        std::vector<float> box;
        if (!boxes.empty()) box.assign(boxes[0].begin(), boxes[0].end());
        auto prompt = samPrompt(positive_points, negative_points, box,
                                multimask, pos, neg);
        raw = aicore_sam3_segment_pvs_image_view(impl_->context.get(), &prompt,
                                                 &image);
    }
    if (!raw)
        throw std::runtime_error(
                nativeError(aicore_sam3_last_error(impl_->context.get())));
    auto result = copySamResult(raw);
    aicore_sam3_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

PromptSegmentationResult SamSession::Track(const aicore_image_view& image,
                                           const std::string& text,
                                           bool propagate) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    requireRgb(image);
    if (!impl_->tracker)
        impl_->tracker.reset(aicore_sam3_tracker_create(impl_->context.get()));
    if (!impl_->tracker) throw std::runtime_error("tracker creation failed");
    aicore_sam3_tracker_set_text_prompt(impl_->tracker.get(), text.c_str());
    auto* raw = propagate
                        ? aicore_sam3_propagate_frame(
                                  impl_->tracker.get(), image.data, image.width,
                                  image.height, image.row_stride_bytes)
                        : aicore_sam3_track_frame(
                                  impl_->tracker.get(), image.data, image.width,
                                  image.height, image.row_stride_bytes);
    if (!raw)
        throw std::runtime_error(nativeError(
                aicore_sam3_tracker_last_error(impl_->tracker.get())));
    auto result = copySamResult(raw);
    aicore_sam3_tracker_last_pipeline_timings(impl_->tracker.get(),
                                              &result.timings);
    return result;
}

int SamSession::AddInstance(
        const std::vector<std::array<float, 2>>& positive_points,
        const std::vector<std::array<float, 2>>& negative_points,
        const std::vector<float>& box) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (!impl_->tracker)
        throw std::runtime_error("track a frame before adding an instance");
    std::vector<aicore_sam3_point> pos, neg;
    auto prompt =
            samPrompt(positive_points, negative_points, box, false, pos, neg);
    const int id =
            aicore_sam3_tracker_add_instance(impl_->tracker.get(), &prompt);
    if (id < 0)
        throw std::runtime_error(nativeError(
                aicore_sam3_tracker_last_error(impl_->tracker.get())));
    return id;
}

PromptSegmentationResult SamSession::SegmentTrackedFrame(
        const std::vector<std::array<float, 2>>& positive_points,
        const std::vector<std::array<float, 2>>& negative_points,
        const std::vector<float>& box,
        bool multimask) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (!impl_->tracker)
        throw std::runtime_error("track a frame before segmenting it");
    std::vector<aicore_sam3_point> pos, neg;
    auto prompt = samPrompt(positive_points, negative_points, box, multimask,
                            pos, neg);
    auto* raw = aicore_sam3_tracker_segment_pvs(impl_->tracker.get(), &prompt);
    if (!raw)
        throw std::runtime_error(nativeError(
                aicore_sam3_tracker_last_error(impl_->tracker.get())));
    auto result = copySamResult(raw);
    aicore_sam3_tracker_last_pipeline_timings(impl_->tracker.get(),
                                              &result.timings);
    return result;
}

int SamSession::AddInstanceFromMask(const aicore_image_view& mask) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (!impl_->tracker)
        throw std::runtime_error("track a frame before adding an instance");
    if (mask.format != AICORE_IMAGE_GRAY8)
        throw std::invalid_argument("mask must be a uint8 grayscale image");
    const aicore_sam3_plane_view view{mask.data, mask.width, mask.height,
                                      mask.row_stride_bytes};
    const int id = aicore_sam3_tracker_add_instance_from_mask(
            impl_->tracker.get(), &view);
    if (id < 0)
        throw std::runtime_error(nativeError(
                aicore_sam3_tracker_last_error(impl_->tracker.get())));
    return id;
}

void SamSession::RefineInstance(
        int instance_id,
        const std::vector<std::array<float, 2>>& positive_points,
        const std::vector<std::array<float, 2>>& negative_points) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (!impl_->tracker)
        throw std::runtime_error("track a frame before refining an instance");
    std::vector<aicore_sam3_point> pos, neg;
    auto prompt =
            samPrompt(positive_points, negative_points, {}, false, pos, neg);
    if (aicore_sam3_refine_instance(impl_->tracker.get(), instance_id,
                                    prompt.pos_points, prompt.n_pos_points,
                                    prompt.neg_points, prompt.n_neg_points))
        throw std::runtime_error(nativeError(
                aicore_sam3_tracker_last_error(impl_->tracker.get())));
}

int SamSession::GetTrackerFrameIndex() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    return aicore_sam3_tracker_frame_index(impl_->tracker.get());
}

void SamSession::ResetTracker() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("SamSession is closed");
    if (impl_->tracker) aicore_sam3_tracker_reset(impl_->tracker.get());
}

}  // namespace aicore
}  // namespace cloudViewer
