// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/yolo/Yolo.h"

#include "aicore/yolo_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct YoloSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_yolo_ctx, aicore_yolo_free> context{nullptr,
                                                           aicore_yolo_free};
};

YoloSession::YoloSession(
        const std::string& model_path,
        const std::string& device,
        int threads,
        float confidence,
        float iou,
        const std::string& text_model_path,
        const std::vector<std::string>& classes,
        const std::vector<std::array<float, 4>>& visual_prompts,
        bool letterbox_auto,
        int mask_policy,
        const std::string& attention_accumulation,
        uint32_t top_k,
        const std::array<int, 2>& input_size,
        const std::vector<int32_t>& visual_prompt_classes)
    : impl_(new Impl) {
    if (top_k > INT32_MAX)
        throw std::invalid_argument("top_k exceeds the native detection limit");
    if (input_size != std::array<int, 2>{0, 0} &&
        (input_size[0] <= 0 || input_size[1] <= 0))
        throw std::invalid_argument(
                "input_size must be (0,0) or positive (width,height)");
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_yolo_options, aicore_yolo_options_free> options(
            aicore_yolo_options_new(), aicore_yolo_options_free);
    if (!options) throw std::bad_alloc();
    aicore_yolo_options_set_device(options.get(), device.c_str());
    aicore_yolo_options_set_threads(options.get(), threads);
    aicore_yolo_options_set_conf_thres(options.get(), confidence);
    aicore_yolo_options_set_iou_thres(options.get(), iou);
    aicore_yolo_options_set_top_k(options.get(), top_k);
    aicore_yolo_options_set_input_size(options.get(), input_size[0],
                                       input_size[1]);
    aicore_yolo_options_set_letterbox_auto(options.get(), letterbox_auto);
    int accumulation;
    if (attention_accumulation == "upstream") {
        accumulation = AICORE_YOLO_ATTENTION_UPSTREAM;
    } else if (attention_accumulation == "f32") {
        accumulation = AICORE_YOLO_ATTENTION_F32;
    } else {
        throw std::invalid_argument(
                "attention_accumulation must be 'upstream' or 'f32'");
    }
    if (aicore_yolo_options_set_attention_accumulation(options.get(),
                                                       accumulation) != 0)
        throw std::runtime_error("failed to configure YOLO accumulation");
    if (mask_policy < AICORE_YOLO_MASK_NEAREST ||
        mask_policy > AICORE_YOLO_MASK_BILINEAR_PROBABILITIES ||
        aicore_yolo_options_set_mask_policy(
                options.get(),
                static_cast<aicore_yolo_mask_policy>(mask_policy)) != 0)
        throw std::invalid_argument("invalid YOLO mask policy");
    if (!text_model_path.empty()) {
        requireLocalModel(text_model_path);
        aicore_yolo_options_set_text_model(options.get(),
                                           text_model_path.c_str());
    }
    if (classes.size() > INT32_MAX || visual_prompts.size() > INT32_MAX)
        throw std::invalid_argument("too many open-vocabulary prompts");
    std::vector<const char*> class_names;
    for (const auto& name : classes) class_names.push_back(name.c_str());
    aicore_yolo_options_set_classes(options.get(), class_names.data(),
                                    static_cast<int32_t>(class_names.size()));
    aicore_yolo_options_set_visual_prompts(
            options.get(),
            visual_prompts.empty() ? nullptr : visual_prompts.front().data(),
            static_cast<int32_t>(visual_prompts.size()));
    if (!visual_prompt_classes.empty() &&
        (visual_prompt_classes.size() != visual_prompts.size() ||
         aicore_yolo_options_get_visual_prompt_count(options.get()) !=
                 static_cast<int32_t>(visual_prompts.size()) ||
         !aicore_yolo_options_set_visual_prompt_classes(
                 options.get(), visual_prompt_classes.data(),
                 static_cast<int32_t>(visual_prompt_classes.size()))))
        throw std::invalid_argument(
                "visual_prompt_classes must assign contiguous IDs from zero "
                "to every valid visual prompt box");
    impl_->context.reset(
            aicore_yolo_load_opts(model_path.c_str(), options.get()));
    if (!aicore_yolo_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
}

YoloSession::~YoloSession() = default;

std::string YoloSession::GetAttentionAccumulation() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    const int accumulation =
            aicore_yolo_context_attention_accumulation(impl_->context.get());
    if (accumulation == AICORE_YOLO_ATTENTION_UPSTREAM) return "upstream";
    if (accumulation == AICORE_YOLO_ATTENTION_F32) return "f32";
    throw std::runtime_error("invalid loaded YOLO accumulation policy");
}

void YoloSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

YoloResult YoloSession::Detect(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    if (aicore_yolo_detect_image(impl_->context.get(), &image) != 0)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    YoloResult result;
    const int count = aicore_yolo_detection_count(impl_->context.get());
    for (int i = 0; i < count; ++i) {
        result.detections.push_back(
                aicore_yolo_detection_at(impl_->context.get(), i));
        const char* label =
                aicore_yolo_detection_class_name(impl_->context.get(), i);
        result.labels.emplace_back(label ? label : "");
    }
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

SegmentationResult YoloSession::Segment(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    NativeOwner<aicore_yolo_segment_result, aicore_yolo_seg_result_free> native(
            aicore_yolo_seg_image(impl_->context.get(), &image),
            aicore_yolo_seg_result_free);
    if (!native)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    SegmentationResult result;
    for (int i = 0; i < aicore_yolo_seg_det_count(native.get()); ++i) {
        result.detections.push_back(aicore_yolo_seg_det_at(native.get(), i));
        const char* label = aicore_yolo_seg_det_class_name(native.get(), i);
        result.labels.emplace_back(label ? label : "");
        const auto plane = aicore_yolo_seg_mask_at(native.get(), i);
        MatteResult mask;
        mask.width = plane.width;
        mask.height = plane.height;
        if (!plane.data || plane.width <= 0 || plane.height <= 0 ||
            plane.row_stride_bytes < static_cast<size_t>(plane.width))
            throw std::runtime_error("invalid native segmentation mask");
        mask.alpha.resize(static_cast<size_t>(plane.width) * plane.height);
        for (int y = 0; y < plane.height; ++y)
            std::copy_n(
                    static_cast<const uint8_t*>(plane.data) +
                            y * plane.row_stride_bytes,
                    plane.width,
                    mask.alpha.data() + static_cast<size_t>(y) * plane.width);
        result.masks.push_back(std::move(mask));
    }
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

PoseResult YoloSession::Pose(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    NativeOwner<aicore_yolo_pose_result, aicore_yolo_pose_result_free> native(
            aicore_yolo_pose_image(impl_->context.get(), &image),
            aicore_yolo_pose_result_free);
    if (!native)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    PoseResult result;
    for (int i = 0; i < aicore_yolo_pose_det_count(native.get()); ++i) {
        result.detections.push_back(aicore_yolo_pose_det_at(native.get(), i));
        const char* label = aicore_yolo_pose_det_class_name(native.get(), i);
        result.labels.emplace_back(label ? label : "");
        std::vector<aicore_yolo_keypoint> points;
        for (int k = 0; k < aicore_yolo_pose_kpt_count(native.get()); ++k)
            points.push_back(aicore_yolo_pose_kpt_at(native.get(), i, k));
        result.keypoints.push_back(std::move(points));
    }
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

OrientedDetectionResult YoloSession::DetectOriented(
        const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    NativeOwner<aicore_yolo_obb_result, aicore_yolo_obb_result_free> native(
            aicore_yolo_obb_image(impl_->context.get(), &image),
            aicore_yolo_obb_result_free);
    if (!native)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    OrientedDetectionResult result;
    for (int i = 0; i < aicore_yolo_obb_count(native.get()); ++i) {
        result.boxes.push_back(aicore_yolo_obb_at(native.get(), i));
        const char* label = aicore_yolo_obb_class_name(native.get(), i);
        result.labels.emplace_back(label ? label : "");
    }
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

SemanticResult YoloSession::Semantic(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    NativeOwner<aicore_yolo_semantic_result, aicore_yolo_semantic_result_free>
            native(aicore_yolo_semantic_image(impl_->context.get(), &image),
                   aicore_yolo_semantic_result_free);
    if (!native)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    SemanticResult result;
    const auto plane = aicore_yolo_semantic_class_map(native.get());
    result.width = plane.width;
    result.height = plane.height;
    if (!plane.data || plane.width <= 0 || plane.height <= 0 ||
        plane.row_stride_bytes < static_cast<size_t>(plane.width))
        throw std::runtime_error("invalid native semantic class plane");
    result.classes.resize(static_cast<size_t>(plane.width) * plane.height);
    for (int y = 0; y < plane.height; ++y)
        std::copy_n(
                static_cast<const uint8_t*>(plane.data) +
                        y * plane.row_stride_bytes,
                plane.width,
                result.classes.data() + static_cast<size_t>(y) * plane.width);
    for (int i = 0; i < aicore_yolo_semantic_num_classes(native.get()); ++i) {
        const char* label = aicore_yolo_semantic_class_name(native.get(), i);
        result.labels.emplace_back(label ? label : "");
    }
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

ClassificationResult YoloSession::Classify(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    NativeOwner<aicore_yolo_classify_result, aicore_yolo_classify_result_free>
            native(aicore_yolo_classify_image(impl_->context.get(), &image),
                   aicore_yolo_classify_result_free);
    if (!native)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    ClassificationResult result;
    for (int i = 0; i < aicore_yolo_classify_count(native.get()); ++i) {
        result.probabilities.push_back(
                aicore_yolo_classify_prob_at(native.get(), i));
        const char* label = aicore_yolo_classify_class_name(native.get(), i);
        result.labels.emplace_back(label ? label : "");
    }
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

DepthResult YoloSession::Depth(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("YoloSession is closed");
    int32_t width = 0, height = 0;
    float* plane = aicore_yolo_depth_image(impl_->context.get(), &image, &width,
                                           &height);
    std::unique_ptr<void, decltype(&aicore_yolo_free_buffer)> owner(
            plane, aicore_yolo_free_buffer);
    if (!plane)
        throw std::runtime_error(
                nativeError(aicore_yolo_last_error(impl_->context.get())));
    DepthResult result;
    result.width = width;
    result.height = height;
    result.metric = true;
    result.depth = copyPlane(plane, width, height);
    aicore_yolo_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
