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

MultiViewReconSession::MultiViewReconSession(
        const std::string& model_path,
        const std::string& device,
        int threads,
        int image_size,
        const std::string& resize_mode,
        bool tracking,
        int query_frame,
        int out_height,
        int out_width,
        int loop_max_steps,
        double loop_cutoff,
        int loop_patience,
        bool loop_f32_accuracy,
        const std::vector<int>& loop_decode_steps,
        std::optional<bool> loop_memory_efficient,
        int loop_chunk_tokens,
        int loop_host_offload_above_patches,
        int loop_retained_outputs,
        const std::string& loop_accelerate,
        const std::string& loop_memory_preset,
        int loop_quantize_weights,
        double loop_accelerate_budget,
        std::optional<int> loop_accelerate_dense_token_threshold,
        std::optional<int> loop_accelerate_min_sampled_keys,
        std::optional<bool> loop_accelerate_warm_start_kmeans,
        std::optional<int> loop_accelerate_seed,
        const std::string& loop_accelerate_backend,
        int loop_num_gpus,
        bool loop_decode_all)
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
    // LoopMap refinement-loop controls (other architectures ignore them).
    aicore_multi_view_recon_options_set_f32_accuracy(options.get(),
                                                     loop_f32_accuracy ? 1 : 0);
    aicore_multi_view_recon_options_set_max_steps(options.get(),
                                                  loop_max_steps);
    aicore_multi_view_recon_options_set_cutoff(options.get(), loop_cutoff);
    aicore_multi_view_recon_options_set_patience(options.get(), loop_patience);
    aicore_multi_view_recon_options_set_decode_all(options.get(),
                                                   loop_decode_all ? 1 : 0);
    if (!loop_decode_all && !loop_decode_steps.empty()) {
        aicore_multi_view_recon_options_set_decode_steps(
                options.get(), loop_decode_steps.data(),
                static_cast<int>(loop_decode_steps.size()));
    }
    // Unified LoopMap inference schedule (upstream loopmap 08f4522).
    aicore_multi_view_recon_options_set_accelerate(options.get(),
                                                   loop_accelerate.c_str());
    aicore_multi_view_recon_options_set_accelerate_backend(
            options.get(), loop_accelerate_backend.c_str());
    aicore_multi_view_recon_options_set_memory_preset(
            options.get(), loop_memory_preset.c_str());
    if (loop_quantize_weights >= 0) {
        aicore_multi_view_recon_options_set_quantize_weights(
                options.get(), loop_quantize_weights);
    }
    if (loop_accelerate_budget > 0.0) {
        aicore_multi_view_recon_options_set_accelerate_budget(
                options.get(), loop_accelerate_budget);
    }
    if (loop_accelerate_dense_token_threshold.has_value()) {
        aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(
                options.get(), *loop_accelerate_dense_token_threshold);
    }
    if (loop_accelerate_min_sampled_keys.has_value()) {
        aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(
                options.get(), *loop_accelerate_min_sampled_keys);
    }
    if (loop_accelerate_warm_start_kmeans.has_value()) {
        aicore_multi_view_recon_options_set_accelerate_warm_start_kmeans(
                options.get(), *loop_accelerate_warm_start_kmeans ? 1 : 0);
    }
    if (loop_accelerate_seed.has_value()) {
        aicore_multi_view_recon_options_set_accelerate_seed(
                options.get(), *loop_accelerate_seed);
    }
    // Legacy schedule overrides (applied after the preset, matching the C ABI
    // precedence). Neutral defaults leave the unified presets in charge.
    if (loop_memory_efficient.has_value()) {
        aicore_multi_view_recon_options_set_memory_efficient(
                options.get(), *loop_memory_efficient ? 1 : 0);
    }
    if (loop_chunk_tokens > 0) {
        aicore_multi_view_recon_options_set_chunk_tokens(options.get(),
                                                         loop_chunk_tokens);
    }
    if (loop_host_offload_above_patches >= -1) {
        aicore_multi_view_recon_options_set_host_offload_above_patches(
                options.get(), loop_host_offload_above_patches);
    }
    aicore_multi_view_recon_options_set_retained_outputs(options.get(),
                                                         loop_retained_outputs);
    aicore_multi_view_recon_options_set_num_gpus(options.get(), loop_num_gpus);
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

namespace {

MultiViewResult readResult(aicore_multi_view_recon_ctx* ctx, int query_frame) {
    MultiViewResult r;
    r.views = aicore_multi_view_recon_result_view_count(ctx);
    r.height = aicore_multi_view_recon_result_height(ctx);
    r.width = aicore_multi_view_recon_result_width(ctx);
    const size_t n = multiViewElements(r.views, r.height, r.width);
    r.pose_stride = aicore_multi_view_recon_result_pose_stride(ctx);
    if (r.pose_stride < 0 || r.pose_stride > 16)
        throw std::runtime_error("invalid pose stride");
    r.architecture = aicore_multi_view_recon_result_architecture(ctx);
    {
        const char* resize_mode =
                aicore_multi_view_recon_result_resize_mode(ctx);
        r.resize_mode = resize_mode != nullptr ? resize_mode : "";
        r.image_size = aicore_multi_view_recon_result_image_size(ctx);
        r.patch_size = aicore_multi_view_recon_context_patch_size(ctx);
    }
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
    // LoopMap publishes the official camera-to-world matrices separately from
    // the pose encoding; prefer them over re-decoding pose_enc so the camera
    // geometry matches the upstream runtime verbatim.
    const float* officialC2w =
            aicore_multi_view_recon_result_camera_to_world(ctx);
    if (officialC2w != nullptr && r.views > 0) {
        using Matrix4r = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>;
        r.cam2world =
                copyTensor(officialC2w, static_cast<size_t>(r.views) * 16);
        r.w2c.resize(r.cam2world.size());
        for (int i = 0; i < r.views; ++i) {
            Eigen::Map<const Matrix4r> c2w(r.cam2world.data() + i * 16);
            Eigen::Map<Matrix4r> w2c(r.w2c.data() + i * 16);
            if (!c2w.allFinite())
                throw std::runtime_error("invalid camera transform");
            w2c = c2w.inverse();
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
    r.query_frame = query_frame;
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
    // LoopMap adaptive refinement-loop metadata (zero/empty elsewhere).
    r.loop_stop_step = aicore_multi_view_recon_result_stop_step(ctx);
    r.loop_stopped = aicore_multi_view_recon_result_stopped(ctx) != 0;
    r.loop_executed_steps = aicore_multi_view_recon_result_executed_steps(ctx);
    int32_t signalCount = 0;
    const float* signals =
            aicore_multi_view_recon_result_signals(ctx, &signalCount);
    if (signals != nullptr && signalCount > 0) {
        r.loop_signals.assign(signals, signals + signalCount);
    }
    const int32_t loopPasses =
            aicore_multi_view_recon_result_loop_pass_count(ctx);
    for (int32_t i = 0; i < loopPasses; ++i) {
        r.loop_pass_steps.push_back(
                aicore_multi_view_recon_result_loop_pass_step(ctx, i));
    }
    int32_t passTimingCount = 0;
    const double* passMs =
            aicore_multi_view_recon_result_loop_pass_ms(ctx, &passTimingCount);
    if (passMs != nullptr && passTimingCount > 0) {
        r.loop_pass_ms.assign(passMs, passMs + passTimingCount);
        r.loop_timing_steps.reserve((size_t)passTimingCount);
        for (int32_t i = 0; i < passTimingCount; ++i) {
            r.loop_timing_steps.push_back(
                    aicore_multi_view_recon_result_loop_pass_timing_step(ctx,
                                                                         i));
        }
    }
    aicore_multi_view_recon_loop_timings loopTiming{};
    loopTiming.struct_size = sizeof(loopTiming);
    loopTiming.abi_version = AICORE_MULTI_VIEW_RECON_LOOP_TIMINGS_ABI_VERSION;
    if (aicore_multi_view_recon_result_loop_timings(ctx, &loopTiming) == 0) {
        r.loop_build_graphs_ms = loopTiming.build_graphs_ms;
        r.loop_encode_ms = loopTiming.encode_ms;
        r.loop_refine_total_ms = loopTiming.refine_total_ms;
        r.loop_decode_total_ms = loopTiming.decode_total_ms;
        r.loop_inference_total_ms = loopTiming.inference_total_ms;
    }
    const char* accelPreset =
            aicore_multi_view_recon_context_accelerate_preset(ctx);
    r.loop_accelerate_preset = accelPreset != nullptr ? accelPreset : "";
    const char* accelBackend =
            aicore_multi_view_recon_context_accelerate_backend(ctx);
    r.loop_accelerate_backend = accelBackend != nullptr ? accelBackend : "";
    const char* memPreset = aicore_multi_view_recon_context_memory_preset(ctx);
    r.loop_memory_preset = memPreset != nullptr ? memPreset : "";
    r.loop_accelerated = aicore_multi_view_recon_context_accelerated(ctx) != 0;
    r.loop_num_gpus = aicore_multi_view_recon_context_num_gpus(ctx);
    r.loop_quantize_weights =
            aicore_multi_view_recon_context_quantize_weights(ctx) != 0;
    r.loop_retained_outputs =
            aicore_multi_view_recon_context_retained_outputs(ctx);
    r.loop_weights_buffer_bytes =
            aicore_multi_view_recon_result_weights_buffer_bytes(ctx);
    r.loop_w8a16_resident_bytes =
            aicore_multi_view_recon_result_w8a16_resident_bytes(ctx);
    r.loop_w8a16_f16_bytes =
            aicore_multi_view_recon_result_w8a16_f16_bytes(ctx);
    r.loop_device_free_bytes =
            aicore_multi_view_recon_result_device_free_bytes(ctx);
    r.loop_device_total_bytes =
            aicore_multi_view_recon_result_device_total_bytes(ctx);
    aicore_multi_view_recon_last_pipeline_timings(ctx, &r.timings);
    return r;
}

}  // namespace

MultiViewEvaluation EvaluateMultiViewResultAgainstGt(
        const MultiViewResult& result,
        const std::string& gt_scene_path,
        const std::vector<std::string>& view_paths) {
    if (result.views <= 0 || result.height <= 0 || result.width <= 0)
        throw std::runtime_error(
                "MultiViewResult carries no geometry to evaluate");
    const size_t n = static_cast<size_t>(result.views);
    const size_t plane = static_cast<size_t>(result.height) *
                         static_cast<size_t>(result.width);
    std::vector<int32_t> validSizes;
    if (result.valid_sizes.size() == n) {
        validSizes.resize(n * 2);
        for (size_t i = 0; i < n; ++i) {
            validSizes[i * 2 + 0] = result.valid_sizes[i][0];
            validSizes[i * 2 + 1] = result.valid_sizes[i][1];
        }
    }
    aicore_multi_view_recon_eval_input input{};
    input.struct_size = sizeof(input);
    input.abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    input.architecture = result.architecture.c_str();
    input.n_views = result.views;
    input.height = result.height;
    input.width = result.width;
    input.depth =
            result.depth.size() == n * plane ? result.depth.data() : nullptr;
    input.local_points = result.local_points.size() == n * plane * 3
                                 ? result.local_points.data()
                                 : nullptr;
    input.points = result.points.size() == n * plane * 3 ? result.points.data()
                                                         : nullptr;
    input.mask = result.mask.size() == n * plane ? result.mask.data() : nullptr;
    input.normal = result.normal.size() == n * plane * 3 ? result.normal.data()
                                                         : nullptr;
    input.tracks_3d = result.tracks_3d.size() == n * plane * 3
                              ? result.tracks_3d.data()
                              : nullptr;
    input.camera_to_world = result.cam2world.size() == n * 16
                                    ? result.cam2world.data()
                                    : nullptr;
    input.intrinsics = result.intrinsics.size() == n * 4
                               ? result.intrinsics.data()
                               : nullptr;
    input.valid_sizes = validSizes.empty() ? nullptr : validSizes.data();
    input.resize_mode =
            result.resize_mode.empty() ? "strict" : result.resize_mode.c_str();
    input.image_size = result.image_size;
    input.patch_size = result.patch_size;

    aicore_multi_view_recon_eval_options options;
    aicore_multi_view_recon_eval_options_init(&options);
    options.gt_path = gt_scene_path.c_str();
    std::vector<const char*> pathPtrs;
    pathPtrs.reserve(view_paths.size());
    for (const std::string& p : view_paths) pathPtrs.push_back(p.c_str());
    options.view_paths = pathPtrs.empty() ? nullptr : pathPtrs.data();
    options.n_view_paths = static_cast<int32_t>(pathPtrs.size());

    aicore_multi_view_recon_eval_result eval{};
    eval.struct_size = sizeof(eval);
    eval.abi_version = AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION;
    if (aicore_multi_view_recon_evaluate_input_against_gt(&input, &options,
                                                          &eval) != 0) {
        aicore_multi_view_recon_eval_result_free(&eval);
        throw std::runtime_error(
                "GT evaluation failed (check gt_scene_path and "
                "view_paths)");
    }
    MultiViewEvaluation out;
    out.architecture = eval.architecture != nullptr ? eval.architecture : "";
    out.protocol = eval.protocol != nullptr ? eval.protocol : "";
    out.matched_views = eval.matched_views;
    out.gt_frames = eval.gt_frames;
    out.gt_scale_factor = eval.gt_scale_factor;
    out.pred_scale_factor = eval.pred_scale_factor;
    out.metrics.reserve(static_cast<size_t>(std::max(0, eval.metric_count)));
    for (int32_t i = 0; i < eval.metric_count; ++i) {
        MultiViewEvaluationMetric m;
        m.group = eval.metrics[i].group != nullptr ? eval.metrics[i].group : "";
        m.name = eval.metrics[i].name != nullptr ? eval.metrics[i].name : "";
        m.value = eval.metrics[i].value;
        m.valid = eval.metrics[i].valid != 0 && std::isfinite(m.value);
        out.metrics.push_back(std::move(m));
    }
    aicore_multi_view_recon_eval_result_free(&eval);
    return out;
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
    return readResult(ctx, impl_->query_frame);
}

MultiViewResult MultiViewReconSession::SelectLoopPass(int index) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->context)
        throw std::runtime_error("MultiViewReconSession is closed");
    auto* ctx = impl_->context.get();
    if (aicore_multi_view_recon_result_select_loop_pass(ctx, index)) {
        const char* error = aicore_multi_view_recon_last_error(ctx);
        throw std::out_of_range(
                error != nullptr ? error : "invalid LoopMap decode pass");
    }
    return readResult(ctx, impl_->query_frame);
}

}  // namespace aicore
}  // namespace cloudViewer
