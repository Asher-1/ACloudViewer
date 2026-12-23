// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// LoopMap refinement-loop continuation state (upstream
// loopmap.inference.LoopState / loopmap_ggml LoopMapState). Holds the image
// encoding, the latent after steps_done passes, the adaptive stopping rule
// and its signal history. A fresh run fills it; a continuation with
// steps_done > 0 resumes the loop without re-encoding.
#pragma once

#include <string>
#include <vector>

namespace multi_view_recon {

// Accelerated sparse-attention session (upstream AcceleratedSession): the
// pass counter and the per-global-layer k-means centroids reused as the
// warm-start initialisation on passes >= 2. One session per rank;
// `centroids[layer]` is empty when the layer never ran sparse attention.
struct LoopMapSparseSessionState {
    int step = 0;
    std::vector<std::vector<float>> centroids;  // [layer][nh*G*dh] fp32
};

struct LoopMapState {
    int n_views = 0;
    int height = 0;
    int width = 0;
    int steps_done = 0;
    int stop_step = 0;
    bool stopped = false;
    int consecutive_hits = 0;
    float cutoff = 0.2f;
    int patience = 1;
    std::vector<float> signal_history;
    std::vector<float> x0;
    std::vector<float> latent;
    // Settings signature (the C++ analogue of LoopMapper._state_settings);
    // a resumed loop must keep them.
    int embed_dim = 0;
    int patch_size = 0;
    bool f32_accuracy = false;
    bool memory_efficient = false;
    int parallel_ranks = 1;  // sequence_parallel P (1 = off)
    int chunk_tokens = 0;
    int host_offload_above_patches = -1;
    int retained_outputs = 0;
    // Accelerated / W8A16 settings (upstream LoopMapper._state_settings).
    bool accelerated = false;
    std::string accelerate_preset = "off";
    float sparse_budget = 0.01f;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int accelerate_seed = 31;
    std::string memory_preset = "off";
    bool quantize_weights = false;
    std::string backend;
    // Accelerated sparse-attention session(s) (one per rank; empty without
    // sparse attention).
    std::vector<LoopMapSparseSessionState> sparse_sessions;
};

bool save_loopmap_state(const LoopMapState& state, const std::string& path);
bool load_loopmap_state(const std::string& path, LoopMapState& state);

}  // namespace multi_view_recon
