// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Ported from loopmap-ggml cpp_ggml/src/sparse_attn.{hpp,cpp} (b466e4a).
//
// Accelerated hybrid dense/sparse global attention (loopmap.models.accelerated
// sparse_ops.py, ASAP3R-style clustered importance-sampled attention).
//
// The C++ engine implements the upstream planner and attention math on host
// buffers so the ggml runtime can switch a global block from dense attention
// to sampled attention above `dense_token_threshold` (or whenever the preset
// is balanced/sparse/low_vram with the threshold disabled). It follows the
// Python algorithm step by step:
//   - per-head query k-means (D^2 + Gumbel seeding, Lloyd updates, FP32
//     centroids with BF16-rounded assignment scores; cross-pass centroid
//     warm starting uses 2 -> 1 Lloyd iterations on passes >= 2);
//   - water-filling PPS sampling threshold on a random key subsample;
//   - exact-certain/tail measurement over the candidate patch keys, region
//     sizing with safety slots, 24-bit fixed-point systematic key sampling
//     with a per-row random offset, and the Horvitz-Thompson / Hajek tail
//     correction (mass_gap / value_gap / sample_mass);
//   - attention over the exact special-token keys followed by the sampled
//     patch keys with log2(1/pi) log-weights and the tail ratio correction.
//
// The Python implementation draws its permutations / uniforms from a torch
// CUDA generator; the C++ engine uses its own deterministic xoshiro RNG
// seeded with the same per-layer/per-rank seed (the sampled estimates agree
// within the upstream sampled-vs-dense tolerance, but are not bit-identical
// to torch's Philox stream). All Q/K/V inputs are expected to be BF16-rounded
// (the upstream path stores Q/K/V in bfloat16); callers should round them with
// sparse_bf16_round_inplace (the runtime does this after downloading).
#pragma once

#include <cstddef>
#include <vector>

namespace multi_view_recon {

struct LoopMapSparseAttentionConfig {
    int num_heads = 16;
    int head_dim = 64;
    // Local queries = local_views * tokens_per_view (this rank's view slice).
    int local_tokens = 0;
    int tokens_per_view = 0;     // Nagg = 1 + registers + patches
    int patch_token_start = 0;   // Ncr = 1 + registers
    int global_views = 0;        // all views across ranks (key layout/stats)
    int num_candidates = 0;      // global_views * patches_per_view
    int exact_end = 0;           // global_views * tokens_per_view
    // AcceleratedInference fields.
    float budget = 0.01f;        // fraction of tokens sampled per cluster
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int step = 1;                // refinement pass (1-based) for warm start
    int seed = 31;               // per-layer base seed (caller adds layer/rank)
    // CUDA multiprocessor count used to size the sampler splits like the
    // Triton planner (callers pass the device's SM count; <= 0 -> 128).
    int sm_count = 128;
};

struct LoopMapSparseAttentionStats {
    int num_clusters = 0;
    int budget = 0;
    int num_splits = 0;
    int max_keys = 0;
    int sampled_keys_total = 0;  // sum of key_count over all rows
};

// Round floats to nearest-even bfloat16 values (kept in float storage).
void sparse_bf16_round_inplace(float* data, size_t n);

// Input layouts (matching the ggml ME state tensors):
//   q:   [num_heads][local_tokens][head_dim]     (head-major, {dh, N, nh, 1})
//   k,v: [num_heads][exact_end][head_dim]        (head-major, ORIGINAL token
//                                                 order across all global views:
//                                                 view-major tokens)
//   out: [local_tokens][num_heads][head_dim]     (token-major channels,
//                                                 {C, N} = st_attn)
// `centroids_io` holds the FP32 warm-start centroids of this global layer for
// one session ([nh * G * dh]); it is updated in place when `warm_start_kmeans`
// is enabled. G is derived from local_tokens exactly like
// count_query_clusters(). Returns false on allocation/validation failure.
bool sparse_global_attention(const float* q, const float* k, const float* v,
                             float* out,
                             const LoopMapSparseAttentionConfig& cfg,
                             std::vector<float>* centroids_io,
                             LoopMapSparseAttentionStats* stats = nullptr);

// Number of query clusters per head (sparse_ops.count_query_clusters).
int sparse_count_query_clusters(int num_queries);

}  // namespace multi_view_recon
