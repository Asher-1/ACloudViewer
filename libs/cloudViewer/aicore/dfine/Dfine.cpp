// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/dfine/Dfine.h"

#include "aicore/dfine_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

namespace {
DfinePoseResult copyPose(aicore_dfine_ctx* context) {
    DfinePoseResult result;
    const int count = aicore_dfine_detection_count(context);
    if (count < 0) throw std::runtime_error("invalid pose detection count");
    for (int i = 0; i < count; ++i) {
        aicore_dfine_detection detection{};
        if (aicore_dfine_detection_at(context, i, &detection) != 0)
            throw std::runtime_error("cannot read pose detection");
        result.detections.push_back({detection.x1, detection.y1, detection.x2,
                                     detection.y2, detection.score,
                                     static_cast<int32_t>(detection.class_id)});
        result.labels.emplace_back(detection.class_name ? detection.class_name
                                                        : "");
        const int points = aicore_dfine_detection_keypoint_count(context, i);
        if (points < 0) throw std::runtime_error("invalid pose keypoint count");
        auto& keypoints = result.keypoints.emplace_back();
        auto& labels = result.keypoint_labels.emplace_back();
        for (int j = 0; j < points; ++j) {
            aicore_dfine_keypoint point{};
            if (aicore_dfine_detection_keypoint_at(context, i, j, &point) != 0)
                throw std::runtime_error("cannot read pose keypoint");
            keypoints.push_back({point.x, point.y, point.score});
            const char* name =
                    aicore_dfine_detection_keypoint_name(context, i, j);
            labels.emplace_back(name ? name : "");
        }
    }
    aicore_dfine_last_pipeline_timings(context, &result.timings);
    return result;
}

EmbeddingResult copyEmbedding(aicore_dfine_ctx* context,
                              bool text,
                              bool normalized) {
    size_t count = 0;
    const float* data =
            aicore_dfine_clip_embedding(context, text, normalized, &count);
    if (!data || count != 512)
        throw std::runtime_error("invalid Chinese-CLIP embedding");
    EmbeddingResult result;
    result.count = 1;
    result.dimension = static_cast<int>(count);
    result.embeddings = copyTensor(data, count);
    // The C API exposes primary/image timings only. Do not attach stale image
    // timings to a text result; its valid_fields stays empty.
    if (!text) aicore_dfine_last_pipeline_timings(context, &result.timings);
    return result;
}
}  // namespace

struct DfineSession::Impl {
    std::mutex mutex;
    std::vector<std::string> clip_classes;
    NativeOwner<aicore_dfine_ctx, aicore_dfine_free> context{nullptr,
                                                             aicore_dfine_free};
};

DfineSession::DfineSession(const std::string& model_path,
                           const std::string& device,
                           int threads)
    : DfineSession(model_path, device, threads, false, "") {}

DfineSession::DfineSession(const std::string& model_path,
                           const std::string& device,
                           int threads,
                           bool pose_pipeline,
                           const std::string& text_model_path)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    if (pose_pipeline && !text_model_path.empty())
        throw std::invalid_argument("pose and CLIP pipelines are exclusive");
    if (!text_model_path.empty()) requireLocalModel(text_model_path);
    NativeOwner<aicore_dfine_options, aicore_dfine_options_free> options(
            aicore_dfine_options_new(), aicore_dfine_options_free);
    if (!options) throw std::bad_alloc();
    aicore_dfine_options_set_device(options.get(), device.c_str());
    aicore_dfine_options_set_threads(options.get(), threads);
    impl_->context.reset(
            !text_model_path.empty()
                    ? aicore_dfine_load_clip_opts(model_path.c_str(),
                                                  text_model_path.c_str(),
                                                  options.get())
            : pose_pipeline ? aicore_dfine_load_pose_pipeline_opts(
                                      model_path.c_str(), options.get())
                            : aicore_dfine_load_opts(model_path.c_str(),
                                                     options.get()));
    if (!aicore_dfine_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_dfine_last_error(impl_->context.get())));
}

DfineSession::~DfineSession() = default;

void DfineSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
    impl_->clip_classes.clear();
}

SegmentationResult DfineSession::Detect(const aicore_image_view& image,
                                        float threshold,
                                        uint32_t top_k) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DfineSession is closed");
    auto* context = impl_->context.get();
    if (aicore_dfine_detect_image(context, &image, threshold, top_k) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    SegmentationResult result;
    const int count = aicore_dfine_detection_count(context);
    if (count < 0) throw std::runtime_error("invalid detection count");
    for (int i = 0; i < count; ++i) {
        aicore_dfine_detection detection{};
        if (aicore_dfine_detection_at(context, i, &detection) != 0)
            throw std::runtime_error("cannot read detection");
        result.detections.push_back({detection.x1, detection.y1, detection.x2,
                                     detection.y2, detection.score,
                                     static_cast<int32_t>(detection.class_id)});
        result.labels.emplace_back(detection.class_name ? detection.class_name
                                                        : "");
        if (aicore_dfine_context_has_segmentation(context)) {
            MatteResult mask;
            const int size = aicore_dfine_detection_mask(
                    context, i, nullptr, 0, &mask.width, &mask.height);
            if (size <= 0 || mask.width <= 0 || mask.height <= 0 ||
                static_cast<uint64_t>(mask.width) * mask.height !=
                        static_cast<uint64_t>(size))
                throw std::runtime_error(
                        "invalid segmentation mask dimensions");
            mask.alpha.resize(static_cast<size_t>(size));
            if (aicore_dfine_detection_mask(context, i, mask.alpha.data(), size,
                                            nullptr, nullptr) != size)
                throw std::runtime_error("cannot read segmentation mask");
            result.masks.push_back(std::move(mask));
        }
    }
    aicore_dfine_last_pipeline_timings(context, &result.timings);
    return result;
}

OrientedDetectionResult DfineSession::DetectOriented(
        const aicore_image_view& image,
        float threshold,
        uint32_t top_k,
        const std::vector<uint32_t>& class_ids,
        float iou_threshold) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (!aicore_dfine_context_has_oriented_boxes(context))
        throw std::invalid_argument("model does not produce oriented boxes");
    if (aicore_dfine_set_class_filter(context, class_ids.data(),
                                      class_ids.size()) != 0 ||
        aicore_dfine_set_iou_threshold(context, iou_threshold) != 0 ||
        aicore_dfine_detect_image(context, &image, threshold, top_k) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    OrientedDetectionResult result;
    const int count = aicore_dfine_detection_count(context);
    if (count < 0) throw std::runtime_error("invalid detection count");
    for (int i = 0; i < count; ++i) {
        aicore_dfine_detection detection{};
        aicore_dfine_oriented_box geometry{};
        if (aicore_dfine_detection_at(context, i, &detection) != 0 ||
            aicore_dfine_detection_oriented_box(context, i, &geometry) != 0)
            throw std::runtime_error("cannot read oriented detection");
        result.boxes.push_back({geometry.cx, geometry.cy, geometry.width,
                                geometry.height, geometry.angle_radians,
                                detection.score,
                                static_cast<int32_t>(detection.class_id)});
        result.labels.emplace_back(detection.class_name ? detection.class_name
                                                        : "");
    }
    aicore_dfine_last_pipeline_timings(context, &result.timings);
    return result;
}

void DfineSession::SetClassFilter(const std::vector<uint32_t>& class_ids) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (aicore_dfine_set_class_filter(context, class_ids.data(),
                                      class_ids.size()) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
}

void DfineSession::SetIoUThreshold(float iou_threshold) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (aicore_dfine_set_iou_threshold(context, iou_threshold) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
}

DfinePoseResult DfineSession::DetectPose(const aicore_image_view& image,
                                         float threshold,
                                         uint32_t top_k) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (!aicore_dfine_context_has_pose(context))
        throw std::invalid_argument("model does not produce pose keypoints");
    if (aicore_dfine_detect_image(context, &image, threshold, top_k) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    return copyPose(context);
}

DfinePoseResult DfineSession::Pose(const aicore_image_view& image,
                                   const std::array<float, 4>& person_box) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (aicore_dfine_pose_image(context, &image, person_box.data()) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    return copyPose(context);
}

DfineLaneResult DfineSession::DetectLanes(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (aicore_dfine_detect_lanes_image(context, &image) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    const int count = aicore_dfine_lane_count(context);
    if (count < 0) throw std::runtime_error("invalid lane count");
    DfineLaneResult result;
    for (int i = 0; i < count; ++i) {
        auto& lane = result.lanes.emplace_back();
        lane.score = aicore_dfine_lane_score(context, i);
        const int count_points = aicore_dfine_lane_point_count(context, i);
        const int count_spline =
                aicore_dfine_lane_spline_point_count(context, i);
        if (lane.score < 0 || count_points < 0 || count_spline < 0)
            throw std::runtime_error("invalid lane result");
        for (int j = 0; j < count_points; ++j) {
            aicore_dfine_lane_point point{};
            if (aicore_dfine_lane_point_at(context, i, j, &point) != 0)
                throw std::runtime_error("cannot read lane point");
            lane.points.push_back({point.x, point.y});
        }
        for (int j = 0; j < count_spline; ++j) {
            aicore_dfine_lane_point point{};
            if (aicore_dfine_lane_spline_point_at(context, i, j, &point) != 0)
                throw std::runtime_error("cannot read lane spline point");
            lane.spline_points.push_back({point.x, point.y});
        }
    }
    aicore_dfine_last_pipeline_timings(context, &result.timings);
    return result;
}

DfineClassificationResult DfineSession::Classify(
        const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    DfineClassificationResult result;
    if (aicore_dfine_context_has_clip(context)) {
        if (aicore_dfine_clip_classify_image(context, &image) != 0)
            throw std::runtime_error(
                    nativeError(aicore_dfine_last_error(context)));
        size_t count = 0;
        const float* data = aicore_dfine_clip_probabilities(context, &count);
        if (!data || count != impl_->clip_classes.size())
            throw std::runtime_error("invalid Chinese-CLIP classification");
        result.probabilities = copyTensor(data, count);
        result.labels = impl_->clip_classes;
    } else {
        if (aicore_dfine_classify_image(context, &image) != 0)
            throw std::runtime_error(
                    nativeError(aicore_dfine_last_error(context)));
        const int count = aicore_dfine_classification_count(context);
        if (count < 0) throw std::runtime_error("invalid classification count");
        for (int i = 0; i < count; ++i) {
            aicore_dfine_classification item{};
            if (aicore_dfine_classification_at(context, i, &item) != 0 ||
                item.class_id != static_cast<uint32_t>(i))
                throw std::runtime_error("cannot read classification");
            result.probabilities.push_back(item.probability);
            result.logits.push_back(item.logit);
            result.labels.emplace_back(item.class_name ? item.class_name : "");
        }
    }
    aicore_dfine_last_pipeline_timings(context, &result.timings);
    return result;
}

void DfineSession::SetClasses(const std::vector<std::string>& labels) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (!aicore_dfine_context_has_clip(context))
        throw std::invalid_argument("model is not a Chinese-CLIP pair");
    for (const auto& label : labels)
        if (label.find('\0') != std::string::npos)
            throw std::invalid_argument("label contains an embedded NUL");
    impl_->clip_classes.clear();
    std::vector<const char*> names;
    for (const auto& label : labels) names.push_back(label.c_str());
    if (aicore_dfine_clip_set_classes(context, names.data(), names.size()) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    impl_->clip_classes = labels;
}

EmbeddingResult DfineSession::EncodeImage(const aicore_image_view& image,
                                          bool normalized) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (!aicore_dfine_context_has_clip(context))
        throw std::invalid_argument("model is not a Chinese-CLIP pair");
    if (aicore_dfine_clip_encode_image(context, &image) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    return copyEmbedding(context, false, normalized);
}

EmbeddingResult DfineSession::EncodeText(const std::string& text,
                                         bool normalized) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    if (!aicore_dfine_context_has_clip(context))
        throw std::invalid_argument("model is not a Chinese-CLIP pair");
    if (text.find('\0') != std::string::npos)
        throw std::invalid_argument("text contains an embedded NUL");
    if (aicore_dfine_clip_encode_text(context, text.c_str()) != 0)
        throw std::runtime_error(nativeError(aicore_dfine_last_error(context)));
    return copyEmbedding(context, true, normalized);
}

std::vector<int32_t> DfineSession::Tokens() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* context = impl_->context.get();
    if (!context) throw std::runtime_error("DfineSession is closed");
    const int count = aicore_dfine_clip_tokens(context, nullptr, 0);
    if (count < 0) throw std::runtime_error("no Chinese-CLIP text tokens");
    std::vector<int32_t> result(static_cast<size_t>(count));
    if (aicore_dfine_clip_tokens(context, result.data(), count) != count)
        throw std::runtime_error("cannot read Chinese-CLIP text tokens");
    return result;
}

std::string DfineSession::Device() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DfineSession is closed");
    return aicore_dfine_context_device(impl_->context.get());
}

std::string DfineSession::StageBackend(int stage) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DfineSession is closed");
    if (stage < 0 || stage > 1)
        throw std::invalid_argument("stage must be 0 or 1");
    return aicore_dfine_context_stage_backend(impl_->context.get(), stage);
}

}  // namespace aicore
}  // namespace cloudViewer
