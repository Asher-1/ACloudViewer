// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "aicore/image_view.h"
#include "cloudViewer/Macro.h"
#include "cloudViewer/aicore/common/MultiViewResult.h"

namespace cloudViewer {
namespace aicore {

/** One structured ground-truth evaluation metric (group: depth/pose/
 *  intrinsics/cloud/ray/mask/normal/tracking). */
struct MultiViewEvaluationMetric {
    std::string group;
    std::string name;
    double value = 0.0;
    bool valid = false;
};

/** Ground-truth evaluation report of an owned MultiViewResult. */
struct MultiViewEvaluation {
    std::string architecture;
    std::string protocol;
    int matched_views = 0;
    int gt_frames = 0;
    double gt_scale_factor = 1.0;
    double pred_scale_factor = 1.0;
    std::vector<MultiViewEvaluationMetric> metrics;
};

/** Scores a completed MultiViewResult against a WAI GT scene
 *  (scene_meta.json + depth/*.exr). view_paths optionally maps each result
 *  view to its GT frame by file stem; empty uses scene_meta frame order.
 *  Throws std::runtime_error on invalid input or unreadable GT data. */
CLOUDVIEWER_API MultiViewEvaluation EvaluateMultiViewResultAgainstGt(
        const MultiViewResult& result,
        const std::string& gt_scene_path,
        const std::vector<std::string>& view_paths = {});

class CLOUDVIEWER_API MultiViewReconSession {
public:
    MultiViewReconSession(
            const std::string& model_path,
            const std::string& device = "auto",
            int threads = 0,
            int image_size = 0,
            const std::string& resize_mode = "balanced",
            bool tracking = false,
            int query_frame = 0,
            int out_height = 0,
            int out_width = 0,
            int loop_max_steps = 32,
            double loop_cutoff = 0.2,
            int loop_patience = 1,
            bool loop_f32_accuracy = true,
            const std::vector<int>& loop_decode_steps = {},
            std::optional<bool> loop_memory_efficient = std::nullopt,
            int loop_chunk_tokens = 0,
            int loop_host_offload_above_patches = -2,
            int loop_retained_outputs = -1,
            const std::string& loop_accelerate = "auto",
            const std::string& loop_memory_preset = "auto",
            int loop_quantize_weights = -1,
            double loop_accelerate_budget = -1.0,
            std::optional<int> loop_accelerate_dense_token_threshold =
                    std::nullopt,
            std::optional<int> loop_accelerate_min_sampled_keys = std::nullopt,
            std::optional<bool> loop_accelerate_warm_start_kmeans =
                    std::nullopt,
            std::optional<int> loop_accelerate_seed = std::nullopt,
            const std::string& loop_accelerate_backend = "auto",
            int loop_num_gpus = 1,
            bool loop_decode_all = false);
    ~MultiViewReconSession();
    MultiViewResult Infer(const std::vector<aicore_image_view>& images);
    /** LoopMap only: re-read the stored result for decoded pass `index`
     *  (0-based, ascending step; see LoopMap loop_pass_steps). */
    MultiViewResult SelectLoopPass(int index);
    std::string GetDevice() const;
    void Close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aicore
}  // namespace cloudViewer
