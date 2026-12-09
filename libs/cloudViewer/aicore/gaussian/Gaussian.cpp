// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/gaussian/Gaussian.h"

#include "aicore/gaussian_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

struct GaussianSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_gaussian_ctx, aicore_gaussian_free> context{
            nullptr, aicore_gaussian_free};
};

GaussianSession::GaussianSession(const std::string& model_path,
                                 const std::string& device,
                                 int threads)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_gaussian_options, aicore_gaussian_options_free> options(
            aicore_gaussian_options_new(), aicore_gaussian_options_free);
    if (!options) throw std::bad_alloc();
    aicore_gaussian_options_set_device(options.get(), device.c_str());
    aicore_gaussian_options_set_threads(options.get(), threads);
    impl_->context.reset(
            aicore_gaussian_load_opts(model_path.c_str(), options.get()));
    if (!aicore_gaussian_is_ready(impl_->context.get()))
        throw std::runtime_error(
                nativeError(aicore_gaussian_last_error(impl_->context.get())));
}

GaussianSession::~GaussianSession() = default;

void GaussianSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

GaussianResult GaussianSession::Infer(
        const std::vector<aicore_image_view>& images) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("GaussianSession is closed");
    if (images.empty() || images.size() > INT32_MAX)
        throw std::invalid_argument("invalid view count");
    aicore_gaussian_geometry geometry{};
    if (aicore_gaussian_geometry_of(impl_->context.get(), &geometry))
        throw std::runtime_error("Gaussian geometry is unavailable");
    float* values = nullptr;
    size_t count = 0;
    const int status = aicore_gaussian_run_image_views(
            impl_->context.get(), images.data(),
            static_cast<int32_t>(images.size()), &values, &count);
    std::unique_ptr<void, decltype(&aicore_gaussian_free_buffer)> owner(
            values, aicore_gaussian_free_buffer);
    if (status != 0)
        throw std::runtime_error(
                nativeError(aicore_gaussian_last_error(impl_->context.get())));
    if (geometry.image_height <= 0 || geometry.image_width <= 0 ||
        geometry.gaussian_channels <= 0 ||
        count != images.size() * static_cast<size_t>(geometry.image_height) *
                         geometry.image_width * geometry.gaussian_channels ||
        !values)
        throw std::runtime_error("invalid Gaussian output");
    GaussianResult result;
    result.views = static_cast<int>(images.size());
    result.width = geometry.image_width;
    result.height = geometry.image_height;
    result.channels = geometry.gaussian_channels;
    result.sh_degree = geometry.sh_degree;
    result.values.assign(values, values + count);
    aicore_gaussian_last_pipeline_timings(impl_->context.get(),
                                          &result.timings);
    return result;
}

std::pair<std::vector<float>, float> GaussianResult::EstimatePoses(
        float opacity_threshold) const {
    if (views <= 0 || width <= 0 || height <= 0 || channels <= 0 ||
        values.size() != static_cast<size_t>(views) * width * height * channels)
        throw std::invalid_argument("invalid Gaussian result shape");
    aicore_gaussian_geometry geometry{3, height, width, channels, sh_degree};
    std::pair<std::vector<float>, float> result{
            std::vector<float>(static_cast<size_t>(views) * 16), 0.0f};
    if (aicore_gaussian_estimate_poses(&geometry, values.data(), views,
                                       opacity_threshold, result.first.data(),
                                       &result.second))
        throw std::runtime_error("Gaussian camera pose estimation failed");
    return result;
}

void GaussianResult::ExportPly(const std::string& path,
                               float opacity_threshold) const {
    if (views <= 0 || width <= 0 || height <= 0 || channels <= 0 ||
        values.size() != static_cast<size_t>(views) * width * height * channels)
        throw std::invalid_argument("invalid Gaussian result shape");
    aicore_gaussian_geometry geometry{3, height, width, channels, sh_degree};
    if (aicore_gaussian_export_ply(&geometry, values.data(), views,
                                   opacity_threshold, path.c_str()))
        throw std::runtime_error("Gaussian PLY export failed");
}

}  // namespace aicore
}  // namespace cloudViewer
