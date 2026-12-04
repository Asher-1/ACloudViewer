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

struct DfineSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_dfine_ctx, aicore_dfine_free> context{nullptr,
                                                             aicore_dfine_free};
};

DfineSession::DfineSession(const std::string& model_path,
                           const std::string& device,
                           int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_dfine_options, aicore_dfine_options_free> options(
            aicore_dfine_options_new(), aicore_dfine_options_free);
    if (!options) throw std::bad_alloc();
    aicore_dfine_options_set_device(options.get(), device.c_str());
    aicore_dfine_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_dfine_load_opts(model_path.c_str(), options.get()));
    if (!aicore_dfine_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_dfine_last_error(impl_->context.get())));
}

DfineSession::~DfineSession() = default;

void DfineSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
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

}  // namespace aicore
}  // namespace cloudViewer
