// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/deeplsd/DeepLsd.h"

#include "aicore/deeplsd_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct DeepLsdSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_deeplsd_ctx, aicore_deeplsd_free> context{
            nullptr, aicore_deeplsd_free};
};

DeepLsdSession::DeepLsdSession(const std::string& model_path,
                               const std::string& device,
                               int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_deeplsd_options, aicore_deeplsd_options_free> options(
            aicore_deeplsd_options_new(), aicore_deeplsd_options_free);
    if (!options) throw std::bad_alloc();
    aicore_deeplsd_options_set_device(options.get(), device.c_str());
    aicore_deeplsd_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_deeplsd_load_opts(model_path.c_str(), options.get()));
    if (!aicore_deeplsd_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_deeplsd_last_error(impl_->context.get())));
}

DeepLsdSession::~DeepLsdSession() = default;

void DeepLsdSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

LineResult DeepLsdSession::Extract(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DeepLsdSession is closed");
    aicore_deeplsd_segment* segments = nullptr;
    float *distance = nullptr, *angle = nullptr;
    int32_t count = 0;
    LineResult result;
    const int status = aicore_deeplsd_extract_segments_image_view(
            impl_->context.get(), &image, &segments, &count, &distance, &angle,
            &result.width, &result.height);
    std::unique_ptr<void, decltype(&aicore_deeplsd_free_buffer)> segment_owner(
            segments, aicore_deeplsd_free_buffer),
            distance_owner(distance, aicore_deeplsd_free_buffer),
            angle_owner(angle, aicore_deeplsd_free_buffer);
    if (status != 0)
        throw std::runtime_error(
                nativeError(aicore_deeplsd_last_error(impl_->context.get())));
    if (count < 0 || (count && !segments))
        throw std::runtime_error("invalid line result");
    result.distance = copyPlane(distance, result.width, result.height);
    result.angle = copyPlane(angle, result.width, result.height);
    for (int i = 0; i < count; ++i)
        result.segments.push_back({segments[i].x1, segments[i].y1,
                                   segments[i].x2, segments[i].y2,
                                   segments[i].score});
    aicore_deeplsd_last_pipeline_timings(impl_->context.get(), &result.timings);
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
