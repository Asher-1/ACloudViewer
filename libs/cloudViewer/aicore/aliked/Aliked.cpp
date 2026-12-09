// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/aliked/Aliked.h"

#include "aicore/aliked_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct AlikedSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_aliked_ctx, aicore_aliked_free> context{
            nullptr, aicore_aliked_free};
};

AlikedSession::AlikedSession(const std::string& model_path,
                             const std::string& device,
                             int threads,
                             int maximum_keypoints,
                             int resize_long_edge,
                             float detection_threshold)
    : impl_(new Impl) {
    if (maximum_keypoints <= 0 || resize_long_edge < 0 ||
        !(detection_threshold >= 0.0f && detection_threshold <= 1.0f)) {
        throw std::invalid_argument(
                "maximum_keypoints must be positive, resize_long_edge must be "
                "nonnegative, and detection_threshold must be finite in [0, "
                "1]");
    }
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_aliked_options, aicore_aliked_options_free> options(
            aicore_aliked_options_new(), aicore_aliked_options_free);
    if (!options) throw std::bad_alloc();
    aicore_aliked_options_set_device(options.get(), device.c_str());
    aicore_aliked_options_set_threads(options.get(), threads);
    aicore_aliked_options_set_max_keypoints(options.get(), maximum_keypoints);
    aicore_aliked_options_set_resize_long_edge(options.get(), resize_long_edge);
    aicore_aliked_options_set_detection_threshold(options.get(),
                                                  detection_threshold);
    impl_->context.reset(
            aicore_aliked_load_opts(model_path.c_str(), options.get()));
    if (!aicore_aliked_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_aliked_last_error(impl_->context.get())));
}

AlikedSession::~AlikedSession() = default;

void AlikedSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

FeatureResult AlikedSession::Extract(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("AlikedSession is closed");
    aicore_lightglue_features native{};
    NativeOwner<aicore_lightglue_features, aicore_lightglue_free_features>
            owner(&native, aicore_lightglue_free_features);
    if (aicore_aliked_extract_image_view(impl_->context.get(), &image,
                                         &native) != 0)
        throw std::runtime_error(
                nativeError(aicore_aliked_last_error(impl_->context.get())));
    if (native.n_keypoints < 0 || native.descriptor_dim <= 0 ||
        (native.n_keypoints && (!native.keypoints || !native.descriptors)))
        throw std::runtime_error("invalid feature result");
    FeatureResult result;
    result.width = native.image_width;
    result.height = native.image_height;
    result.descriptor_dim = native.descriptor_dim;
    for (int i = 0; i < native.n_keypoints; ++i) {
        const auto& point = native.keypoints[i];
        result.keypoints.push_back(
                {point.x, point.y, point.scale, point.orientation});
    }
    if (native.n_keypoints)
        result.descriptors.assign(
                native.descriptors,
                native.descriptors + static_cast<size_t>(native.n_keypoints) *
                                             native.descriptor_dim);
    aicore_aliked_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
