// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/openpcdet/OpenPCDet.h"

#include <cmath>

#include "aicore/openpcdet_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct OpenPCDetSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_openpcdet_ctx, aicore_openpcdet_free> context{
            nullptr, aicore_openpcdet_free};
};

OpenPCDetSession::OpenPCDetSession(const std::string& model_path,
                                   const std::string& device,
                                   int threads,
                                   float score_threshold,
                                   float nms_threshold,
                                   int max_boxes)
    : impl_(new Impl) {
    if (!std::isnan(score_threshold) &&
        (!std::isfinite(score_threshold) || score_threshold < 0 ||
         score_threshold > 1))
        throw std::invalid_argument("score_threshold must be in [0,1] or NaN");
    if (!std::isnan(nms_threshold) && (!std::isfinite(nms_threshold) ||
                                       nms_threshold < 0 || nms_threshold > 1))
        throw std::invalid_argument("nms_threshold must be in [0,1] or NaN");
    if (max_boxes < 0)
        throw std::invalid_argument("max_boxes must be nonnegative");
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_openpcdet_options, aicore_openpcdet_options_free>
            options(aicore_openpcdet_options_new(),
                    aicore_openpcdet_options_free);
    if (!options) throw std::bad_alloc();
    aicore_openpcdet_options_set_device(options.get(), device.c_str());
    aicore_openpcdet_options_set_threads(options.get(), threads);
    aicore_openpcdet_options_set_score_thresh(options.get(), score_threshold);
    aicore_openpcdet_options_set_nms_thresh(options.get(), nms_threshold);
    aicore_openpcdet_options_set_max_boxes(options.get(), max_boxes);
    impl_->context.reset(
            aicore_openpcdet_load_opts(model_path.c_str(), options.get()));
    if (!aicore_openpcdet_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_openpcdet_last_error(impl_->context.get())));
}

OpenPCDetSession::~OpenPCDetSession() = default;

void OpenPCDetSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

PointDetectionResult copyPointDetections(aicore_openpcdet_ctx* context) {
    PointDetectionResult result;
    const int rows = aicore_openpcdet_detection_count(context);
    if (rows < 0) throw std::runtime_error("invalid 3D detection count");
    for (int i = 0; i < rows; ++i) {
        aicore_openpcdet_detection detection{};
        if (aicore_openpcdet_detection_at(context, i, &detection))
            throw std::runtime_error("invalid 3D detection record");
        result.boxes.push_back({detection.x, detection.y, detection.z,
                                detection.dx, detection.dy, detection.dz,
                                detection.heading, detection.score});
        result.labels.push_back(detection.label);
    }
    aicore_openpcdet_last_pipeline_timings(context, &result.timings);
    return result;
}

// namespace
PointDetectionResult OpenPCDetSession::Detect(const float* points,
                                              int count,
                                              int dimension) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("OpenPCDetSession is closed");
    if (count < 0 || dimension <= 0 || (count && !points))
        throw std::invalid_argument("invalid point array");
    if (aicore_openpcdet_detect_points(impl_->context.get(), points, count,
                                       dimension) < 0)
        throw std::runtime_error(
                nativeError(aicore_openpcdet_last_error(impl_->context.get())));
    return copyPointDetections(impl_->context.get());
}

PointDetectionResult OpenPCDetSession::DetectScene(
        const aicore_openpcdet_scene& scene) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("OpenPCDetSession is closed");
    if (aicore_openpcdet_detect_scene(impl_->context.get(), &scene) < 0)
        throw std::runtime_error(
                nativeError(aicore_openpcdet_last_error(impl_->context.get())));
    return copyPointDetections(impl_->context.get());
}

}  // namespace aicore
}  // namespace cloudViewer
