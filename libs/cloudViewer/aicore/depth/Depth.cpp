// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/depth/Depth.h"

#include "aicore/depth_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct DepthSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_depth_ctx, aicore_depth_free> context{nullptr,
                                                             aicore_depth_free};
};

DepthSession::DepthSession(const std::string& model_path,
                           const std::string& device,
                           int threads,
                           const std::string& metric_model_path)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_depth_options, aicore_depth_options_free> options(
            aicore_depth_options_new(), aicore_depth_options_free);
    if (!options) throw std::bad_alloc();
    aicore_depth_options_set_device(options.get(), device.c_str());
    aicore_depth_options_set_threads(options.get(), threads);
    if (metric_model_path.empty()) {
        impl_->context.reset(
                aicore_depth_load_opts(model_path.c_str(), options.get()));
    } else {
        requireLocalModel(metric_model_path);
        impl_->context.reset(aicore_depth_load_nested_opts(
                model_path.c_str(), metric_model_path.c_str(), options.get()));
    }
    if (!aicore_depth_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
}

DepthSession::~DepthSession() = default;

void DepthSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

DepthResult DepthSession::Infer(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    aicore_depth_dense_result native{};
    // Bind the matching native deleter before inference, including failure
    // paths.
    NativeOwner<aicore_depth_dense_result, aicore_depth_dense_result_free>
            owner(&native, aicore_depth_dense_result_free);
    if (aicore_depth_depth_image(impl_->context.get(), &image, &native) != 0)
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
    DepthResult result;
    result.width = native.width;
    result.height = native.height;
    result.metric = native.is_metric != 0;
    result.depth = copyPlane(native.depth, native.width, native.height);
    result.confidence = copyPlane(native.conf, native.width, native.height);
    result.sky = copyPlane(native.sky, native.width, native.height);
    std::copy_n(native.ext, 12, result.extrinsics.begin());
    std::copy_n(native.intr, 9, result.intrinsics.begin());
    aicore_depth_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
