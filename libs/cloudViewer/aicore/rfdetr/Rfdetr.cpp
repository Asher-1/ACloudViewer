// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/rfdetr/Rfdetr.h"

#include "aicore/rfdetr_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct RfdetrSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_rfdetr_ctx, aicore_rfdetr_free> context{
            nullptr, aicore_rfdetr_free};
};

RfdetrSession::RfdetrSession(const std::string& model_path,
                             const std::string& device,
                             int threads,
                             const std::vector<uint32_t>& class_ids)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_rfdetr_options, aicore_rfdetr_options_free> options(
            aicore_rfdetr_options_new(), aicore_rfdetr_options_free);
    if (!options) throw std::bad_alloc();
    aicore_rfdetr_options_set_device(options.get(), device.c_str());
    aicore_rfdetr_options_set_threads(options.get(), threads);
    aicore_rfdetr_options_set_class_filter(
            options.get(), class_ids.empty() ? nullptr : class_ids.data(),
            class_ids.size());
    impl_->context.reset(
            aicore_rfdetr_load_opts(model_path.c_str(), options.get()));
    if (!aicore_rfdetr_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_rfdetr_last_error(impl_->context.get())));
}

RfdetrSession::~RfdetrSession() = default;

void RfdetrSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

SegmentationResult RfdetrSession::Detect(const aicore_image_view& image,
                                         float threshold,
                                         uint32_t top_k) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("RfdetrSession is closed");
    auto* context = impl_->context.get();
    if (aicore_rfdetr_detect_image(context, &image, threshold, top_k) != 0)
        throw std::runtime_error(
                nativeError(aicore_rfdetr_last_error(context)));
    SegmentationResult result;
    const int count = aicore_rfdetr_detection_count(context);
    if (count < 0) throw std::runtime_error("invalid detection count");
    for (int i = 0; i < count; ++i) {
        aicore_rfdetr_detection detection{};
        if (aicore_rfdetr_detection_at(context, i, &detection) != 0)
            throw std::runtime_error("cannot read detection");
        result.detections.push_back({detection.x1, detection.y1, detection.x2,
                                     detection.y2, detection.score,
                                     static_cast<int32_t>(detection.class_id)});
        result.labels.emplace_back(detection.class_name ? detection.class_name
                                                        : "");
        if (aicore_rfdetr_context_has_segmentation(context)) {
            MatteResult mask;
            const int size = aicore_rfdetr_detection_mask(
                    context, i, nullptr, 0, &mask.width, &mask.height);
            if (size <= 0 || mask.width <= 0 || mask.height <= 0 ||
                static_cast<uint64_t>(mask.width) * mask.height !=
                        static_cast<uint64_t>(size))
                throw std::runtime_error(
                        "invalid segmentation mask dimensions");
            mask.alpha.resize(static_cast<size_t>(size));
            if (aicore_rfdetr_detection_mask(context, i, mask.alpha.data(),
                                             size, nullptr, nullptr) != size)
                throw std::runtime_error("cannot read segmentation mask");
            result.masks.push_back(std::move(mask));
        }
    }
    aicore_rfdetr_last_pipeline_timings(context, &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
