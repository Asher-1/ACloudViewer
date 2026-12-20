// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// CPU-only ground-truth accuracy evaluation for multi_view_recon results:
// WAI scene_meta + EXR depth loading, result-grid GT alignment per resize
// mode, depth / pose / intrinsics / cloud / ray / mask / normal-head /
// tracking metrics and LoopMap per-pass evolution. Private to AICore; public
// consumers use multi_view_recon_capi.h.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace multi_view_recon {

// Borrowed typed result snapshot (all dense arrays view-major). For
// mapanything, depth is depth-along-ray and local_points holds the unit ray
// directions; every other architecture carries z-depth in depth, EXCEPT
// dust3r: its pair-wise pointmaps (local_points/points and depth = point z)
// live in the view-0 camera frame for every view.
struct EvalSnapshot {
    const char* architecture = "";
    int32_t n_views = 0;
    int32_t height = 0;
    int32_t width = 0;
    const float* depth = nullptr;
    const float* local_points = nullptr;
    const float* points = nullptr;
    const float* mask = nullptr;
    const float* normal = nullptr;
    const float* tracks_3d = nullptr;
    const float* camera_to_world = nullptr;
    const float* intrinsics = nullptr;
    const int32_t* valid_sizes = nullptr;
    std::string resize_mode = "strict";
    int32_t image_size = 0;
    int32_t patch_size = 0;
};

struct MetricEntry {
    const char* group = "";
    const char* name = "";
    double value = 0.0;
    bool valid = false;
};

struct PassOutcome {
    int32_t step = 0;
    bool is_kstop = false;
    double signal_rmse = -1.0;
    std::vector<MetricEntry> metrics;
};

struct EvalOutcome {
    std::vector<MetricEntry> metrics;
    std::vector<PassOutcome> passes;
    int32_t matched_views = 0;
    int32_t gt_frames = 0;
    double gt_scale_factor = 1.0;
    double pred_scale_factor = 1.0;
    std::string architecture;
    std::string protocol = "recon-alignment+eth3d-avg-dis";
};

struct PassInput {
    int32_t step = 0;
    bool is_kstop = false;
    double signal_rmse = -1.0;
    EvalSnapshot snapshot;
};

// Evaluates one primary snapshot plus optional LoopMap decoded-pass snapshots
// against the WAI GT scene at gt_path (scene directory or scene_meta.json).
// view_paths (when size == n_views) maps each result view to its GT frame by
// file stem; otherwise scene_meta frame order is used. Returns false and fills
// error on invalid arguments or unreadable GT data.
bool evaluate_against_gt_scene(const std::string& gt_path,
                               const EvalSnapshot& primary,
                               const std::vector<PassInput>& passes,
                               const std::vector<std::string>& view_paths,
                               EvalOutcome* out,
                               std::string* error);

}  // namespace multi_view_recon
