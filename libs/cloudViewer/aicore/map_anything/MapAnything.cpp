// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/map_anything/MapAnything.h"

#include "aicore/map_anything_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

// namespace
struct MapAnythingSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_map_anything_ctx, aicore_map_anything_free> context{
            nullptr, aicore_map_anything_free};
};

MapAnythingSession::MapAnythingSession(const std::string& model_path,
                                       const std::string& device,
                                       int threads,
                                       int image_size,
                                       const std::string& resize_mode)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_map_anything_options, aicore_map_anything_options_free>
            options(aicore_map_anything_options_new(),
                    aicore_map_anything_options_free);
    if (!options) throw std::bad_alloc();
    aicore_map_anything_options_set_device(options.get(), device.c_str());
    aicore_map_anything_options_set_threads(options.get(), threads);
    aicore_map_anything_options_set_image_size(options.get(), image_size);
    aicore_map_anything_options_set_resize_mode(options.get(),
                                                resize_mode.c_str());
    impl_->context.reset(
            aicore_map_anything_load_opts(model_path.c_str(), options.get()));
    if (!aicore_map_anything_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_map_anything_last_error(impl_->context.get())));
}

MapAnythingSession::~MapAnythingSession() = default;

void MapAnythingSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

MultiViewResult MapAnythingSession::Infer(
        const std::vector<aicore_image_view>& images) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("MapAnythingSession is closed");
    if (images.empty() || images.size() > INT32_MAX)
        throw std::invalid_argument("invalid view count");
    auto* ctx = impl_->context.get();
    if (aicore_map_anything_run_images(ctx, images.data(),
                                       static_cast<int32_t>(images.size())))
        throw std::runtime_error(
                nativeError(aicore_map_anything_last_error(ctx)));
    MultiViewResult r;
    r.views = aicore_map_anything_result_view_count(ctx);
    r.height = aicore_map_anything_result_height(ctx);
    r.width = aicore_map_anything_result_width(ctx);
    const size_t n = multiViewElements(r.views, r.height, r.width);
    r.pose_stride = aicore_map_anything_result_pose_stride(ctx);
    if (r.pose_stride < 0 || r.pose_stride > 16)
        throw std::runtime_error("invalid pose stride");
    r.architecture = aicore_map_anything_result_architecture(ctx);
    for (int i = 0; i < r.views; ++i) {
        std::array<int32_t, 2> valid{};
        if (aicore_map_anything_result_view_valid_size(ctx, i, &valid[0],
                                                       &valid[1]))
            throw std::runtime_error("invalid view bounds");
        r.valid_sizes.push_back(valid);
    }
    r.depth = copyTensor(aicore_map_anything_result_depth(ctx), n);
    r.confidence = copyTensor(aicore_map_anything_result_conf(ctx), n);
    r.pose = copyTensor(aicore_map_anything_result_pose(ctx),
                        static_cast<size_t>(r.views) * r.pose_stride);
    r.points = copyTensor(aicore_map_anything_result_points(ctx), n * 3);
    r.local_points =
            copyTensor(aicore_map_anything_result_local_points(ctx), n * 3);
    r.mask = copyTensor(aicore_map_anything_result_mask(ctx), n);
    r.scale = copyTensor(aicore_map_anything_result_scale(ctx), 1);
    int32_t dim = 0;
    const float* embedding =
            aicore_map_anything_result_text_embedding(ctx, &dim);
    if (dim < 0) throw std::runtime_error("invalid text embedding dimension");
    r.embedding = copyTensor(embedding, dim);
    aicore_map_anything_last_pipeline_timings(ctx, &r.timings);
    return r;
}

}  // namespace aicore
}  // namespace cloudViewer
