// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/gaussian/Gaussian.h"

#include <cmath>
#include <cstdlib>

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

namespace {
void requireGaussian(const GaussianResult& r) {
    if (r.views <= 0 || r.width <= 0 || r.height <= 0 || r.channels < 22 ||
        r.values.size() !=
                static_cast<size_t>(r.views) * r.width * r.height * r.channels)
        throw std::invalid_argument("invalid Gaussian result shape");
}
void requireRefine(float voxel, int iters, float alpha) {
    if (!std::isfinite(voxel) || voxel <= 0 || iters < 0 ||
        !std::isfinite(alpha) || alpha < 0 || alpha > 1)
        throw std::invalid_argument("invalid refinement parameters");
}
void requireFuse(float voxel, int k, int mode) {
    if (!std::isfinite(voxel) || voxel <= 0 || k <= 0 || mode < 0 || mode > 2)
        throw std::invalid_argument("invalid fusion parameters");
}
GaussianCloud ownedCloud(aicore_gaussian_point* points, size_t count) {
    std::unique_ptr<void, decltype(&std::free)> owner(points, std::free);
    if (!points && count)
        throw std::runtime_error("invalid Gaussian cloud output");
    return GaussianCloud(
            count ? std::vector<aicore_gaussian_point>(points, points + count)
                  : std::vector<aicore_gaussian_point>{});
}
}  // namespace
void GaussianResult::ExportSplat(const std::string& path,
                                 float opacity_threshold,
                                 size_t max_splats) const {
    requireGaussian(*this);
    if (aicore_gaussian_export_splat(values.data(), values.size() / channels,
                                     channels, opacity_threshold, max_splats,
                                     path.c_str()))
        throw std::runtime_error("Gaussian splat export failed");
}
GaussianParallax GaussianResult::PairParallax(float opacity_threshold) const {
    requireGaussian(*this);
    aicore_gaussian_geometry geometry{3, height, width, channels, sh_degree};
    aicore_gaussian_parallax native{};
    if (aicore_gaussian_pair_parallax(&geometry, values.data(), views,
                                      opacity_threshold, &native))
        throw std::runtime_error("Gaussian parallax estimation failed");
    return {native.tri_angle_deg,
            native.lateral_angle_deg,
            native.baseline_over_depth,
            native.baseline,
            native.median_depth,
            native.focal,
            native.n_points};
}
struct GaussianCloud::Impl {
    std::mutex mutex;
    std::vector<aicore_gaussian_point> points;
};
GaussianCloud::GaussianCloud(std::vector<aicore_gaussian_point> points)
    : impl_(new Impl) {
    impl_->points = std::move(points);
}
GaussianCloud::~GaussianCloud() = default;
GaussianCloud::GaussianCloud(GaussianCloud&&) noexcept = default;
std::vector<float> GaussianCloud::GetPositions() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<float> values;
    values.reserve(impl_->points.size() * 3);
    for (const auto& p : impl_->points) {
        values.push_back(p.x);
        values.push_back(p.y);
        values.push_back(p.z);
    }
    return values;
}
std::vector<float> GaussianCloud::GetColors() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<float> values;
    values.reserve(impl_->points.size() * 3);
    for (const auto& p : impl_->points) {
        values.push_back(p.r);
        values.push_back(p.g);
        values.push_back(p.b);
    }
    return values;
}
std::vector<float> GaussianCloud::GetOpacities() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<float> values;
    values.reserve(impl_->points.size() * 1);
    for (const auto& p : impl_->points) {
        values.push_back(p.opacity);
    }
    return values;
}
std::vector<float> GaussianCloud::GetScales() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<float> values;
    values.reserve(impl_->points.size() * 3);
    for (const auto& p : impl_->points) {
        values.push_back(p.sx);
        values.push_back(p.sy);
        values.push_back(p.sz);
    }
    return values;
}
std::vector<float> GaussianCloud::GetRotations() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<float> values;
    values.reserve(impl_->points.size() * 4);
    for (const auto& p : impl_->points) {
        values.push_back(p.qw);
        values.push_back(p.qx);
        values.push_back(p.qy);
        values.push_back(p.qz);
    }
    return values;
}
std::vector<int32_t> GaussianCloud::GetFrames() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    std::vector<int32_t> values;
    values.reserve(impl_->points.size() * 1);
    for (const auto& p : impl_->points) {
        values.push_back(p.frame);
    }
    return values;
}
void GaussianCloud::ExportSplat(const std::string& path,
                                size_t max_splats,
                                float scale_multiplier) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!std::isfinite(scale_multiplier) || scale_multiplier <= 0)
        throw std::invalid_argument(
                "scale_multiplier must be positive and finite");
    if (aicore_gaussian_export_cloud_splat(impl_->points.data(),
                                           impl_->points.size(), max_splats,
                                           scale_multiplier, path.c_str()))
        throw std::runtime_error("Gaussian cloud export failed");
}
double GaussianCloud::Refine(float voxel_frac, int iters, float alpha) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    requireRefine(voxel_frac, iters, alpha);
    return aicore_gaussian_refine_cloud(impl_->points.data(),
                                        impl_->points.size(), voxel_frac, iters,
                                        alpha);
}
GaussianCloud GaussianCloud::Fuse(float voxel_frac,
                                  int fuse_k,
                                  int fuse_mode) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    requireFuse(voxel_frac, fuse_k, fuse_mode);
    aicore_gaussian_point* points = nullptr;
    size_t count = 0;
    int status = aicore_gaussian_fuse_cloud(impl_->points.data(),
                                            impl_->points.size(), voxel_frac,
                                            fuse_k, fuse_mode, &points, &count);
    auto result = ownedCloud(points, count);
    if (status) throw std::runtime_error("Gaussian cloud fusion failed");
    return result;
}
struct GaussianAccumulator::Impl {
    std::mutex mutex;
    aicore_gaussian_geometry geometry{};
    NativeOwner<aicore_gaussian_accumulator, aicore_gaussian_accumulator_free>
            context{nullptr, aicore_gaussian_accumulator_free};
};
GaussianAccumulator::GaussianAccumulator(int height,
                                         int width,
                                         int channels,
                                         int sh_degree,
                                         float opacity_threshold)
    : impl_(new Impl) {
    if (height <= 0 || width <= 0 || width > INT32_MAX / height ||
        channels < 22 || sh_degree < 0 || !std::isfinite(opacity_threshold) ||
        opacity_threshold < 0 || opacity_threshold > 1)
        throw std::invalid_argument(
                "invalid accumulator geometry or opacity threshold");
    impl_->geometry = {3, height, width, channels, sh_degree};
    impl_->context.reset(aicore_gaussian_accumulator_new(&impl_->geometry,
                                                         opacity_threshold));
    if (!impl_->context)
        throw std::runtime_error("Gaussian accumulator allocation failed");
}
GaussianAccumulator::~GaussianAccumulator() = default;
void GaussianAccumulator::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}
void GaussianAccumulator::AddPair(const GaussianResult& result) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("GaussianAccumulator is closed");
    requireGaussian(result);
    if (result.views != 2 || result.height != impl_->geometry.image_height ||
        result.width != impl_->geometry.image_width ||
        result.channels != impl_->geometry.gaussian_channels ||
        result.sh_degree != impl_->geometry.sh_degree)
        throw std::invalid_argument(
                "pair must match accumulator geometry and contain exactly two "
                "views");
    aicore_gaussian_accumulator_add_pair(impl_->context.get(),
                                         result.values.data(), result.channels);
}
int GaussianAccumulator::GetFrameCount() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("GaussianAccumulator is closed");
    return aicore_gaussian_accumulator_frame_count(impl_->context.get());
}
GaussianCloud GaussianAccumulator::Cloud() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("GaussianAccumulator is closed");
    aicore_gaussian_point* points = nullptr;
    size_t count = 0;
    aicore_gaussian_accumulator_cloud(impl_->context.get(), &points, &count);
    return ownedCloud(points, count);
}
void GaussianAccumulator::Refine(float voxel_frac, int iters, float alpha) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("GaussianAccumulator is closed");
    requireRefine(voxel_frac, iters, alpha);
    aicore_gaussian_accumulator_refine(impl_->context.get(), voxel_frac, iters,
                                       alpha);
}
GaussianCloud GaussianAccumulator::Fuse(float voxel_frac,
                                        int fuse_k,
                                        int fuse_mode) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("GaussianAccumulator is closed");
    requireFuse(voxel_frac, fuse_k, fuse_mode);
    aicore_gaussian_point* points = nullptr;
    size_t count = 0;
    int status = aicore_gaussian_accumulator_fuse(impl_->context.get(),
                                                  voxel_frac, fuse_k, fuse_mode,
                                                  &points, &count);
    auto result = ownedCloud(points, count);
    if (status) throw std::runtime_error("Gaussian accumulator fusion failed");
    return result;
}

}  // namespace aicore
}  // namespace cloudViewer
