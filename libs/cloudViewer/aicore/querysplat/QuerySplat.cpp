// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/querysplat/QuerySplat.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>

#include "aicore/querysplat_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct QuerySplatSession::Impl {
    std::mutex mutex;
    float opacity_threshold = 0.05f;
    int tto_steps = 0;
    NativeOwner<aicore_querysplat_ctx, aicore_querysplat_free> context{
            nullptr, aicore_querysplat_free};
};

QuerySplatSession::QuerySplatSession(
        const std::string& encoder_path,
        const std::string& decoder_path,
        const std::string& device,
        int threads,
        bool f32_accuracy,
        const std::string& lpips_path,
        double tto_lr,
        double tto_lpips_weight,
        const std::array<int, 2>& image_size,
        const std::array<float, 3>& background,
        float opacity_threshold,
        int tto_steps,
        const std::vector<int32_t>& tto_snapshot_steps,
        const std::string& tto_snapshot_dir)
    : impl_(new Impl) {
    if (tto_steps < 0)
        throw std::invalid_argument("tto_steps must be nonnegative");
    if (tto_snapshot_steps.size() >
        static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("too many TTO snapshot steps");
    if (std::any_of(tto_snapshot_steps.begin(), tto_snapshot_steps.end(),
                    [](int32_t step) { return step < 0; }))
        throw std::invalid_argument("TTO snapshot steps must be nonnegative");
    if (!tto_snapshot_steps.empty() &&
        (tto_snapshot_dir.empty() ||
         !std::filesystem::is_directory(
                 std::filesystem::u8path(tto_snapshot_dir))))
        throw std::invalid_argument(
                "TTO snapshot steps require an existing snapshot directory");
    impl_->tto_steps = tto_steps;
    if (image_size != std::array<int, 2>{0, 0} &&
        (image_size[0] <= 0 || image_size[1] <= 0))
        throw std::invalid_argument(
                "image_size must be (0,0) or positive (height,width)");
    for (float channel : background)
        if (!std::isfinite(channel) || channel < 0 || channel > 1)
            throw std::invalid_argument(
                    "background must contain RGB values in [0,1]");
    if (!std::isfinite(opacity_threshold) || opacity_threshold < 0 ||
        opacity_threshold > 1)
        throw std::invalid_argument("opacity_threshold must be in [0,1]");
    impl_->opacity_threshold = opacity_threshold;
    if (!std::isfinite(tto_lr) || tto_lr <= 0.0)
        throw std::invalid_argument("tto_lr must be finite and positive");
    if (!std::isfinite(tto_lpips_weight) || tto_lpips_weight < 0.0)
        throw std::invalid_argument(
                "tto_lpips_weight must be finite and nonnegative");
    requireLocalModel(encoder_path);
    requireLocalModel(decoder_path);
    requireDevice(device);
    NativeOwner<aicore_querysplat_options, aicore_querysplat_options_free>
            options(aicore_querysplat_options_new(),
                    aicore_querysplat_options_free);
    if (!options) throw std::bad_alloc();
    aicore_querysplat_options_set_device(options.get(), device.c_str());
    aicore_querysplat_options_set_threads(options.get(), threads);
    aicore_querysplat_options_set_image_size(options.get(), image_size[0],
                                             image_size[1]);
    aicore_querysplat_options_set_bg_color(options.get(), background[0],
                                           background[1], background[2]);
    aicore_querysplat_options_set_opacity_threshold(options.get(),
                                                    opacity_threshold);
    aicore_querysplat_options_set_tto_steps(options.get(), tto_steps);
    aicore_querysplat_options_set_tto_snapshot_steps(
            options.get(), tto_snapshot_steps.data(),
            static_cast<int32_t>(tto_snapshot_steps.size()));
    aicore_querysplat_options_set_tto_snapshot_dir(options.get(),
                                                   tto_snapshot_dir.c_str());
    aicore_querysplat_options_set_f32_accuracy(options.get(),
                                               f32_accuracy ? 1 : 0);
    aicore_querysplat_options_set_tto_lr(options.get(), tto_lr);
    aicore_querysplat_options_set_tto_lpips_weight(options.get(),
                                                   tto_lpips_weight);
    if (!lpips_path.empty()) {
        requireLocalModel(lpips_path);
        aicore_querysplat_options_set_tto_lpips_model(options.get(),
                                                      lpips_path.c_str());
    }
    impl_->context.reset(aicore_querysplat_load_opts(
            encoder_path.c_str(), decoder_path.c_str(), options.get()));
    if (!aicore_querysplat_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_querysplat_last_error(impl_->context.get())));
}

QuerySplatSession::~QuerySplatSession() = default;

void QuerySplatSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

MultiViewResult QuerySplatSession::Infer(
        const std::vector<aicore_image_view>& images) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("QuerySplatSession is closed");
    if (images.empty() || images.size() > INT32_MAX)
        throw std::invalid_argument("invalid view count");
    auto* ctx = impl_->context.get();
    if (aicore_querysplat_run_images(ctx, images.data(),
                                     static_cast<int32_t>(images.size())))
        throw std::runtime_error(
                nativeError(aicore_querysplat_last_error(ctx)));
    MultiViewResult r;
    r.views = aicore_querysplat_result_view_count(ctx);
    r.height = aicore_querysplat_result_height(ctx);
    r.width = aicore_querysplat_result_width(ctx);
    const size_t n = multiViewElements(r.views, r.height, r.width);
    const int64_t gaussians = aicore_querysplat_result_gaussian_count(ctx);
    r.gaussian_stride = aicore_querysplat_result_gaussian_stride(ctx);
    if (gaussians <= 0 || r.gaussian_stride <= 0 ||
        static_cast<uint64_t>(gaussians) >
                SIZE_MAX / static_cast<size_t>(r.gaussian_stride) /
                        sizeof(float))
        throw std::runtime_error("invalid Gaussian geometry");
    r.pose_stride = 9;
    r.sh_degree = aicore_querysplat_result_sh_degree(ctx);
    r.architecture = "querysplat";
    r.depth = copyTensor(aicore_querysplat_result_depth(ctx), n);
    r.confidence = copyTensor(aicore_querysplat_result_depth_conf(ctx), n);
    r.pose = copyTensor(aicore_querysplat_result_pose(ctx),
                        static_cast<size_t>(r.views) * 9);
    r.w2c = copyTensor(aicore_querysplat_result_w2c(ctx),
                       static_cast<size_t>(r.views) * 16);
    r.cam2world = copyTensor(aicore_querysplat_result_cam2world(ctx),
                             static_cast<size_t>(r.views) * 16);
    r.intrinsics = copyTensor(aicore_querysplat_result_intrinsics(ctx),
                              static_cast<size_t>(r.views) * 4);
    r.gaussians =
            copyTensor(aicore_querysplat_result_gaussians(ctx),
                       static_cast<size_t>(gaussians) * r.gaussian_stride);
    aicore_querysplat_last_pipeline_timings(ctx, &r.timings);
    return r;
}

std::vector<float> QuerySplatSession::Render(int view) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("QuerySplatSession is closed");
    auto* ctx = impl_->context.get();
    if (view < 0 || view >= aicore_querysplat_result_view_count(ctx))
        throw std::invalid_argument("render view is out of range");
    const int height = aicore_querysplat_result_height(ctx);
    const int width = aicore_querysplat_result_width(ctx);
    const size_t n = multiViewElements(1, height, width);
    const float* pixels = nullptr;
    unsigned char* bytes = nullptr;
    const float* w2c = aicore_querysplat_result_w2c(ctx);
    const float* intrinsics = aicore_querysplat_result_intrinsics(ctx);
    if (!w2c || !intrinsics)
        throw std::runtime_error("render cameras are unavailable");
    if (aicore_querysplat_render_views(ctx, w2c + view * 16,
                                       intrinsics + view * 4, 1, &pixels,
                                       &bytes))
        throw std::runtime_error(nativeError(
                aicore_querysplat_last_error(impl_->context.get())));
    if (!pixels) throw std::runtime_error("render returned no pixels");
    return copyTensor(pixels, n * 3);
}

QuerySplatTtoResult QuerySplatSession::RunTTO(int steps) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("QuerySplatSession is closed");
    if (steps < 0) throw std::invalid_argument("TTO steps must be nonnegative");
    const int resolved_steps = steps > 0 ? steps : impl_->tto_steps;
    if (resolved_steps < 1)
        throw std::invalid_argument(
                "TTO is disabled (configured tto_steps is zero)");
    auto* ctx = impl_->context.get();
    aicore_querysplat_tto_step* losses = nullptr;
    int32_t loss_count = 0;
    const float* gaussians = nullptr;
    int64_t gaussian_count = 0;
    if (aicore_querysplat_run_tto(ctx, steps, &losses, &loss_count, &gaussians,
                                  &gaussian_count) != 0)
        throw std::runtime_error(
                nativeError(aicore_querysplat_last_error(ctx)));
    const int stride = aicore_querysplat_result_gaussian_stride(ctx);
    if (!losses || loss_count != resolved_steps || !gaussians ||
        gaussian_count <= 0 || stride <= 0 ||
        static_cast<uint64_t>(gaussian_count) >
                SIZE_MAX / static_cast<size_t>(stride))
        throw std::runtime_error("invalid QuerySplat TTO result");
    QuerySplatTtoResult result;
    result.gaussian_count = gaussian_count;
    result.gaussian_stride = stride;
    result.gaussians.assign(
            gaussians,
            gaussians + static_cast<size_t>(gaussian_count) * stride);
    result.losses.reserve(static_cast<size_t>(loss_count));
    for (int32_t i = 0; i < loss_count; ++i)
        result.losses.push_back(
                {losses[i].l1, losses[i].ssim, losses[i].lpips});
    return result;
}

void QuerySplatSession::ExportPly(const std::string& path) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("QuerySplatSession is closed");
    if (aicore_querysplat_export_gaussians_ply(
                impl_->context.get(), path.c_str(), impl_->opacity_threshold))
        throw std::runtime_error("QuerySplat PLY export failed");
}

std::string QuerySplatSession::ExportCamerasJson() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("QuerySplatSession is closed");
    std::unique_ptr<char, decltype(&aicore_querysplat_free_buffer)> data(
            aicore_querysplat_export_cameras_json(impl_->context.get()),
            aicore_querysplat_free_buffer);
    if (!data) throw std::runtime_error("QuerySplat camera export failed");
    return data.get();
}

void QuerySplatSession::ExportCamerasNpz(const std::string& path) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("QuerySplatSession is closed");
    if (aicore_querysplat_export_cameras_npz(impl_->context.get(),
                                             path.c_str()))
        throw std::runtime_error("QuerySplat camera NPZ export failed");
}

}  // namespace aicore
}  // namespace cloudViewer
