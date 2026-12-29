// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "aicore/pipeline_timing.h"

namespace cloudViewer {
namespace aicore {

struct MultiViewResult {
    int views = 0, width = 0, height = 0, pose_stride = 0, gaussian_stride = 0,
        sh_degree = 0;
    std::string architecture;
    // Preprocessing metadata of the multi_view_recon result (empty/0 for
    // other task families); consumed by EvaluateMultiViewResultAgainstGt.
    std::string resize_mode;
    int image_size = 0;
    int patch_size = 0;
    std::vector<std::array<int32_t, 2>> valid_sizes;
    std::vector<float> depth, confidence, display_confidence, pose, points,
            local_points, mask, normal, scale, embedding;
    std::vector<float> w2c, cam2world, intrinsics, gaussians;
    int query_frame = 0;
    std::vector<float> tracks, visibility, track_confidence, dynamic_mask,
            tracks_3d;
    // LoopMap adaptive refinement loop (zero/empty for other architectures):
    // K_stop, whether the stopping rule fired, executed passes, the evaluated
    // latent-token RMSE signals, and the decoded pass steps.
    int loop_stop_step = 0;
    bool loop_stopped = false;
    int loop_executed_steps = 0;
    std::vector<float> loop_signals;
    std::vector<int> loop_pass_steps;
    // Wall-clock ms of every executed refinement pass (execution order),
    // aligned with loop_timing_steps (1-based steps).
    std::vector<int> loop_timing_steps;
    std::vector<double> loop_pass_ms;
    // LoopMap phase timings (upstream loopmap-cli meta.json timing_ms keys).
    double loop_build_graphs_ms = 0.0;
    double loop_encode_ms = 0.0;
    double loop_refine_total_ms = 0.0;
    double loop_decode_total_ms = 0.0;
    double loop_inference_total_ms = 0.0;
    // LoopMap resolved schedule and weight/device accounting (empty/0 for
    // other architectures): accelerate/memory presets, W8A16 flag, retained
    // outputs (-1 auto or 0/1/2), staged weight buffer and memory statistics.
    std::string loop_accelerate_preset;
    // Resolved accelerate_backend selector: "native" when accelerated,
    // "off" otherwise (upstream AcceleratedInference.backend mapping).
    std::string loop_accelerate_backend;
    std::string loop_memory_preset;
    int loop_num_gpus = 1;
    bool loop_accelerated = false;
    bool loop_quantize_weights = false;
    int loop_retained_outputs = 0;
    uint64_t loop_weights_buffer_bytes = 0;
    uint64_t loop_w8a16_resident_bytes = 0;
    uint64_t loop_w8a16_f16_bytes = 0;
    uint64_t loop_device_free_bytes = 0;
    uint64_t loop_device_total_bytes = 0;
    aicore_pipeline_timings timings{};
};

}  // namespace aicore
}  // namespace cloudViewer
