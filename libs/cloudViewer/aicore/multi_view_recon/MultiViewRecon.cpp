// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/aicore/multi_view_recon/MultiViewRecon.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cmath>

#include "MultiViewReconGeometry.h"
#include "aicore/multi_view_recon_capi.h"
#include "cloudViewer/aicore/common/SessionUtils.hpp"

namespace cloudViewer {
namespace aicore {

using namespace detail;

// namespace
struct MultiViewReconSession::Impl {
    std::mutex mutex;
    NativeOwner<aicore_multi_view_recon_ctx, aicore_multi_view_recon_free>
            context{nullptr, aicore_multi_view_recon_free};
    int query_frame = 0;
};

MultiViewReconSession::MultiViewReconSession(const std::string& model_path,
                                             const std::string& device,
                                             int threads,
                                             int image_size,
                                             const std::string& resize_mode,
                                             bool tracking,
                                             int query_frame,
                                             int out_height,
                                             int out_width)
    : impl_(new Impl) {
    requireLocalModel(model_path);
    requireDevice(device);
    NativeOwner<aicore_multi_view_recon_options,
                aicore_multi_view_recon_options_free>
            options(aicore_multi_view_recon_options_new(),
                    aicore_multi_view_recon_options_free);
    if (!options) throw std::bad_alloc();
    aicore_multi_view_recon_options_set_device(options.get(), device.c_str());
    aicore_multi_view_recon_options_set_threads(options.get(), threads);
    aicore_multi_view_recon_options_set_image_size(options.get(), image_size);
    aicore_multi_view_recon_options_set_resize_mode(options.get(),
                                                    resize_mode.c_str());
    aicore_multi_view_recon_options_set_tracking(options.get(), tracking,
                                                 query_frame);
    aicore_multi_view_recon_options_set_out_size(options.get(), out_height,
                                                 out_width);
    impl_->query_frame = std::max(0, query_frame);
    impl_->context.reset(aicore_multi_view_recon_load_opts(model_path.c_str(),
                                                           options.get()));
    if (!aicore_multi_view_recon_is_ready(impl_->context.get()))
        throw std::runtime_error(nativeError(
                aicore_multi_view_recon_last_error(impl_->context.get())));
}

MultiViewReconSession::~MultiViewReconSession() = default;

std::string MultiViewReconSession::GetDevice() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("MultiViewReconSession is closed");
    return aicore_multi_view_recon_context_device(impl_->context.get());
}

void MultiViewReconSession::Close() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->context.reset();
}

MultiViewResult MultiViewReconSession::Infer(
        const std::vector<aicore_image_view>& images) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("MultiViewReconSession is closed");
    if (images.empty() || images.size() > INT32_MAX)
        throw std::invalid_argument("invalid view count");
    auto* ctx = impl_->context.get();
    if (aicore_multi_view_recon_run_images(ctx, images.data(),
                                           static_cast<int32_t>(images.size())))
        throw std::runtime_error(
                nativeError(aicore_multi_view_recon_last_error(ctx)));
    MultiViewResult r;
    r.views = aicore_multi_view_recon_result_view_count(ctx);
    r.height = aicore_multi_view_recon_result_height(ctx);
    r.width = aicore_multi_view_recon_result_width(ctx);
    const size_t n = multiViewElements(r.views, r.height, r.width);
    r.pose_stride = aicore_multi_view_recon_result_pose_stride(ctx);
    if (r.pose_stride < 0 || r.pose_stride > 16)
        throw std::runtime_error("invalid pose stride");
    r.architecture = aicore_multi_view_recon_result_architecture(ctx);
    for (int i = 0; i < r.views; ++i) {
        std::array<int32_t, 2> valid{};
        if (aicore_multi_view_recon_result_view_valid_size(ctx, i, &valid[0],
                                                           &valid[1]))
            throw std::runtime_error("invalid view bounds");
        r.valid_sizes.push_back(valid);
    }
    r.depth = copyTensor(aicore_multi_view_recon_result_depth(ctx), n);
    r.confidence = copyTensor(aicore_multi_view_recon_result_conf(ctx), n);
    r.pose = copyTensor(aicore_multi_view_recon_result_pose(ctx),
                        static_cast<size_t>(r.views) * r.pose_stride);
    // Preserve the model encoding, and expose the same OpenCV camera
    // convention for every family: X right, Y down, Z forward. Families
    // without an intrinsics head must not export synthetic calibration.
    if (!r.pose.empty()) {
        using Matrix4r = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;
        r.cam2world.resize(static_cast<size_t>(r.views) * 16);
        r.w2c.resize(r.cam2world.size());
        if (r.pose_stride == 9) r.intrinsics.resize(r.views * 4);
        for (int i = 0; i < r.views; ++i) {
            const float* pose = r.pose.data() + i * r.pose_stride;
            Eigen::Map<Matrix4r> c2w(r.cam2world.data() + i * 16);
            Eigen::Map<Matrix4r> w2c(r.w2c.data() + i * 16);
            if (r.pose_stride == 9) {
                Eigen::Quaternionf q(pose[6], pose[3], pose[4], pose[5]);
                if (!q.coeffs().allFinite() || q.norm() == 0)
                    throw std::runtime_error("invalid camera quaternion");
                w2c.setIdentity();
                w2c.topLeftCorner<3, 3>() = q.normalized().toRotationMatrix();
                w2c.topRightCorner<3, 1>() =
                        Eigen::Map<const Eigen::Vector3f>(pose);
                c2w = w2c.inverse();
                float* k = r.intrinsics.data() + i * 4;
                k[0] = (r.width / 2.0f) /
                       std::tan(std::max(pose[8], 1e-4f) / 2);
                k[1] = (r.height / 2.0f) /
                       std::tan(std::max(pose[7], 1e-4f) / 2);
                k[2] = r.width / 2.0f;
                k[3] = r.height / 2.0f;
            } else if (r.pose_stride == 16) {
                c2w = Eigen::Map<const Matrix4r>(pose);
                w2c = c2w.inverse();
            } else {
                throw std::runtime_error("unsupported camera pose encoding");
            }
            if (!c2w.allFinite() || !w2c.allFinite())
                throw std::runtime_error("invalid camera transform");
        }
    }
    r.points = copyTensor(aicore_multi_view_recon_result_points(ctx), n * 3);
    r.local_points =
            copyTensor(aicore_multi_view_recon_result_local_points(ctx), n * 3);
    if (r.architecture == "pi4" && r.local_points.size() == n * 3 &&
        r.confidence.size() == n) {
        r.display_confidence = r.confidence;
        const size_t plane = static_cast<size_t>(r.height) * r.width;
        std::vector<uint8_t> zero(plane);
        for (int i = 0; i < r.views; ++i) {
            MultiViewReconGeometry::geometry_confidence_zero_mask(
                    r.local_points.data() + i * plane * 3,
                    r.confidence.data() + i * plane, r.height, r.width,
                    zero.data());
            for (size_t j = 0; j < plane; ++j)
                if (zero[j]) r.display_confidence[i * plane + j] = 0;
        }
    }
    r.mask = copyTensor(aicore_multi_view_recon_result_mask(ctx), n);
    r.normal = copyTensor(aicore_multi_view_recon_result_normal(ctx), n * 3);
    const float* intrinsics = aicore_multi_view_recon_result_intrinsics(ctx);
    if (intrinsics != nullptr) {
        r.intrinsics = copyTensor(intrinsics, static_cast<size_t>(r.views) * 4);
    }
    r.scale = copyTensor(aicore_multi_view_recon_result_scale(ctx), 1);
    r.query_frame = impl_->query_frame;
    r.tracks = copyTensor(aicore_multi_view_recon_result_tracks(ctx), n * 2);
    r.visibility =
            copyTensor(aicore_multi_view_recon_result_visibility(ctx), n);
    r.track_confidence =
            copyTensor(aicore_multi_view_recon_result_track_conf(ctx), n);
    r.dynamic_mask =
            copyTensor(aicore_multi_view_recon_result_dynamic_mask(ctx), n);
    r.tracks_3d =
            copyTensor(aicore_multi_view_recon_result_tracks_3d(ctx), n * 3);
    int32_t dim = 0;
    const float* embedding =
            aicore_multi_view_recon_result_text_embedding(ctx, &dim);
    if (dim < 0) throw std::runtime_error("invalid text embedding dimension");
    r.embedding = copyTensor(embedding, dim);
    aicore_multi_view_recon_last_pipeline_timings(ctx, &r.timings);
    return r;
}

}  // namespace aicore
}  // namespace cloudViewer
