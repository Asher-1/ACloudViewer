// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/depth/Depth.h"

#include <Eigen/LU>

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
                           const std::string& metric_model_path,
                           bool force_joint_multiview,
                           bool fused_graph,
                           bool keep_graph_buffers)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_depth_options, aicore_depth_options_free> options(
            aicore_depth_options_new(), aicore_depth_options_free);
    if (!options) throw std::bad_alloc();
    aicore_depth_options_set_device(options.get(), device.c_str());
    aicore_depth_options_set_threads(options.get(), threads);
    aicore_depth_options_set_force_joint_multiview(options.get(),
                                                   force_joint_multiview);
    aicore_depth_options_set_fused_graph(options.get(), fused_graph);
    aicore_depth_options_set_keep_graph_buffers(options.get(),
                                                keep_graph_buffers);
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

void DepthSession::ExportGlb(const aicore_image_view& image,
                             const std::string& path) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    if (aicore_depth_export_glb_image(impl_->context.get(), &image,
                                      path.c_str()))
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
}

void DepthSession::ExportColmap(const aicore_image_view& image,
                                const std::string& directory,
                                const std::string& image_name,
                                bool binary) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    if (aicore_depth_export_colmap_image(impl_->context.get(), &image,
                                         image_name.c_str(), directory.c_str(),
                                         binary))
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
}

void DepthSession::ExportColmapMulti(
        const MultiViewResult& result,
        const std::vector<std::string>& image_paths,
        const std::string& directory,
        bool binary) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    if (result.architecture != "depth" || result.pose_stride != 12 ||
        result.views <= 0 ||
        image_paths.size() != static_cast<size_t>(result.views) ||
        result.depth.size() !=
                multiViewElements(result.views, result.height, result.width) ||
        result.pose.size() != image_paths.size() * 12 ||
        result.intrinsics.size() != image_paths.size() * 4)
        throw std::invalid_argument(
                "expected matching depth multi-view result");
    std::vector<const char*> paths;
    std::vector<float> intrinsics(image_paths.size() * 9, 0.f);
    for (size_t i = 0; i < image_paths.size(); ++i) {
        paths.push_back(image_paths[i].c_str());
        const float* k = result.intrinsics.data() + i * 4;
        float* matrix = intrinsics.data() + i * 9;
        matrix[0] = k[0];
        matrix[4] = k[1];
        matrix[2] = k[2];
        matrix[5] = k[3];
        matrix[8] = 1.f;
    }
    const aicore_depth_multiview_data data{
            result.views,        result.height,      result.width,
            result.depth.data(), result.pose.data(), intrinsics.data()};
    if (aicore_depth_write_colmap_from_multiview(impl_->context.get(),
                                                 paths.data(), nullptr, &data,
                                                 directory.c_str(), binary))
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
}

void DepthSession::SetImgResizeTarget(int target) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    aicore_depth_set_img_resize_target(impl_->context.get(), target);
}

int DepthSession::CapImgResizeTarget(int requested) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    return aicore_depth_cap_img_resize_target(impl_->context.get(), requested);
}

void DepthSession::ReleaseGpuWorkingMemory() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    aicore_depth_release_gpu_working_memory(impl_->context.get());
}

DepthGaussianResult DepthSession::Reconstruct(const aicore_image_view& image) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    DepthGaussianResult r;
    struct Buffers {
        float *means = nullptr, *scales = nullptr, *harmonics = nullptr,
              *opacities = nullptr;
        ~Buffers() {
            aicore_depth_free_buffer(means);
            aicore_depth_free_buffer(scales);
            aicore_depth_free_buffer(harmonics);
            aicore_depth_free_buffer(opacities);
        }
    } b;
    if (aicore_depth_reconstruct_image(impl_->context.get(), &image, &r.height,
                                       &r.width, &r.count, &b.means, &b.scales,
                                       &b.harmonics, &b.opacities))
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
    if (r.count < 0) throw std::runtime_error("invalid Gaussian count");
    const size_t n = static_cast<size_t>(r.count);
    r.means = copyTensor(b.means, n * 3);
    r.scales = copyTensor(b.scales, n * 3);
    r.harmonics = copyTensor(b.harmonics, n * 27);
    r.opacities = copyTensor(b.opacities, n);
    aicore_depth_last_pipeline_timings(impl_->context.get(), &r.timings);
    return r;
}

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

MultiViewResult DepthSession::InferMulti(
        const std::vector<aicore_image_view>& images) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context) throw std::runtime_error("DepthSession is closed");
    if (images.empty() || images.size() > INT32_MAX)
        throw std::invalid_argument("invalid view count");
    aicore_depth_multiview_result native{};
    NativeOwner<aicore_depth_multiview_result,
                aicore_depth_multiview_result_free>
            owner(&native, aicore_depth_multiview_result_free);
    if (aicore_depth_depth_pose_images(impl_->context.get(), images.data(),
                                       static_cast<int>(images.size()),
                                       &native))
        throw std::runtime_error(
                nativeError(aicore_depth_last_error(impl_->context.get())));
    MultiViewResult r;
    r.views = native.n_views;
    r.height = native.height;
    r.width = native.width;
    r.architecture = "depth";
    r.depth = copyTensor(native.depth,
                         multiViewElements(r.views, r.height, r.width));
    if (!native.ext || !native.intr ||
        r.views != static_cast<int>(images.size()))
        throw std::runtime_error("invalid depth camera result");
    using Matrix4r = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;
    using Matrix34r = Eigen::Matrix<float, 3, 4, Eigen::RowMajor>;
    r.pose_stride = 12;
    r.pose = copyTensor(native.ext, static_cast<size_t>(r.views) * 12);
    r.w2c.resize(static_cast<size_t>(r.views) * 16);
    r.cam2world.resize(r.w2c.size());
    r.intrinsics.resize(static_cast<size_t>(r.views) * 4);
    for (int i = 0; i < r.views; ++i) {
        Eigen::Map<Matrix4r> w2c(r.w2c.data() + i * 16);
        w2c.setIdentity();
        w2c.topRows<3>() = Eigen::Map<const Matrix34r>(native.ext + i * 12);
        Eigen::Map<Matrix4r> c2w(r.cam2world.data() + i * 16);
        c2w = w2c.inverse();
        if (!w2c.allFinite() || !c2w.allFinite())
            throw std::runtime_error("invalid depth camera transform");
        const float* k = native.intr + i * 9;
        std::copy_n(std::array<float, 4>{k[0], k[4], k[2], k[5]}.begin(), 4,
                    r.intrinsics.data() + i * 4);
        r.valid_sizes.push_back({r.width, r.height});
    }
    aicore_depth_last_pipeline_timings(impl_->context.get(), &r.timings);
    return r;
}

}  // namespace aicore
}  // namespace cloudViewer
