// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// VGGT-Omega compute graph for ggml (multi_view_recon).
//
// Layout contract (official vggt-omega architecture, patch 16):
//   images:   {W, H, 3, S}  f32 in [0, 1]; the aggregator-internal ResNet
//             mean/std is applied as the first graph op
//   tokens:   {C, T, B}  f32, C contiguous per token
//   attention q/k/v: {dh, nh, T, B} views of the qkv projection, permuted to
//             {dh, T, nh, B} for ggml flash_attn_ext (no mask)
//   rope:     DINOv3-style axial rope with normalized coords; per-token
//             cos/sin rows [64] are precomputed on the host (identity rows
//             for camera/register tokens) and fed as {64, 1, T, 1} inputs
//   feature maps: {W', H', C', B} as required by ggml_conv_2d
//
// The graph is rebuilt whenever (S, H, W) changes; weights are staged once.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tasks/multi_view_recon/multi_view_recon_backend.hpp"
#include "tasks/multi_view_recon/multi_view_recon_gguf_loader.hpp"

namespace multi_view_recon {

class IGraphBuilder;

// Explicit runtime switches. Everything that used to travel through
// environment variables (MULTI_VIEW_RECON_DUMP_STAGE / MAPGGML_DOT) goes
// through this struct, so behavior is reproducible from the call site alone.
// LoopMap per-refinement-pass progress callback (matches the public C ABI
// aicore_multi_view_recon_loop_progress_fn). Registered on the runtime after
// construction so changing it never rebuilds graphs.
using LoopProgressCallback = void (*)(void* user_data,
                                      int32_t step,
                                      int32_t max_steps,
                                      double signal_rmse,
                                      int32_t is_endpoint,
                                      double pass_ms,
                                      double elapsed_ms);

struct RuntimeOptions {
    // Stage-dump directory (only effective in builds compiled with
    // MULTI_VIEW_RECON_ENABLE_DUMP=ON): after each run() the selected
    // intermediate tensors are written as <dir>/*.bin for parity debugging. ""
    // = off.
    std::string dump_dir;
    // Optional path for ggml_graph_dump_dot (graph-shape debugging aid).
    // "" = off.
    std::string dot_path;
    // Token-consumer support (querysplat-style decoder on top of the
    // aggregator): pin all cached-layer outputs and export them through
    // VGGTOutputs::cached_tokens. Costs one set_output pin per cached layer
    // (~2C*Nagg*S*4B live working set each). Off by default; honored by the
    // vggt_omega builder (querysplat consumes the vggt-omega 1B/512 GGUFs).
    bool expose_tokens = false;
    // GPU f32-accuracy parity profile (torch allow_tf32=false semantics):
    // build attention from explicit F32 ops instead of ggml_flash_attn_ext
    // (whose CUDA kernels convert F32 K/V to F16) and dequantize
    // Q8_0/Q4_x/Q5_x Linear weights to F32 per call on CPU/CUDA (those
    // backends' quantized GEMMs quantize the ACTIVATION too). CPU/Vulkan
    // flash attention is already F32-exact; on those backends only the
    // legacy-quant weight path matters. Off by default — multi_view_recon's own
    // behavior is unchanged; the querysplat task enables it per options.
    bool f32_accuracy = false;
    // Debug-only F16 island A/B control (effective only in
    // MULTI_VIEW_RECON_ENABLE_DUMP builds): bit0 disables dec16, bit1 ph16,
    // bit2 enc16 — the candidate-side mirror of the reference's
    // MAPGGML_NO_DEC16 / MAPGGML_NO_PH16 / --f16-act same-binary switches,
    // used by the upstream parity drift attribution. 0 = production gates.
    int island_off = 0;
    // Pi4 tracking: build the motion decoder (8 frame/global steps over the
    // geometry-decoder initial/readout tokens) and export its patch tokens
    // through VGGTOutputs::motion_tokens. Off by default - the official
    // model only runs motion when query_frame is given, and the geometry
    // path must stay bit-identical for the existing gates.
    bool tracking = false;
    // Pi4 tracking query frame: the frame whose pixels are tracked across
    // all frames (official query_frame; the head's reference frame). The
    // head runs in rotated order (s+q)%S and outputs are restored.
    int query_frame = 0;
    // MoGe-2/MoGe-3 head-output resize target (upstream vggt-cli --out-size
    // H W): the raw heads are bilinearly resampled to out_width x
    // out_height and the focal/shift solve and outputs live at that grid
    // (the official model resizes to the ORIGINAL image size). 0 keeps the
    // patch-aligned preprocessing grid. Ignored by the other builders.
    int out_height = 0;
    int out_width = 0;
    // LoopMap refinement loop (upstream loopmap.models.adaptive_stopping):
    // stop once the latent-token RMSE stays below cutoff for patience
    // consecutive transitions, at most max_steps passes; decode_steps are
    // extra passes decoded besides K_stop. decode_all decodes/retains every
    // executed pass (1..K_stop on a fresh loop; every newly resumed pass on
    // a continuation) while the adaptive rule still ends a fresh loop at
    // K_stop; it takes precedence over decode_steps. Ignored by the other
    // builders.
    int max_steps = 32;
    float cutoff = 0.2f;
    int patience = 1;
    std::vector<int> decode_steps;
    bool decode_all = false;
    // LoopMap unified schedule (upstream loopmap 08f4522, resolved by the
    // shared schedule resolver): memory-efficient chunked inventory, W8A16
    // trunk weight quantization, hybrid dense/sparse global attention, and
    // automatic retained outputs. Ignored by the other builders.
    bool memory_efficient = false;
    std::string memory_preset = "off";
    int chunk_tokens = 65536;  // <= 0 expands to max(8192, N) at init
    int host_offload_above_patches = -1;
    int retained_outputs = -1;  // -1 auto, 0 dense, 1 camera, 2 none
    bool quantize_weights = false;
    bool accelerated = false;
    std::string accelerate_preset = "off";
    float sparse_budget = 0.01f;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int accelerate_seed = 31;
    int sequence_parallel = 1;
    // Per-rank devices for sequence_parallel > 1 (rank 0 is the root backend).
    // Repeated entries are allowed: an explicit indexed device or cpu reuses
    // one device for protocol validation. Empty derives family:r devices from
    // the root backend.
    std::vector<std::string> sequence_devices;
    // CPU thread count for peer ranks; <= 0 uses the root backend's threads.
    int sequence_threads = 0;
};

// One decoded LoopMap refinement pass (step is 1-based). pixel intrinsics are
// (fx, fy, cx, cy) in pixels of the dense output grid.
struct LoopMapPassOutput {
    int step = 0;
    std::vector<float> pose_enc;         // {S, 9}
    std::vector<float> camera_to_world;  // {S, 16} row-major, rel. to view 0
    std::vector<float> intrinsics_px;    // {S, 4} fx, fy, cx, cy
    std::vector<float> depth;            // {S, H, W} z-depth
    std::vector<float> points;           // {S, H, W, 3} view-0 world points
};

struct VGGTOutputs {
    // pose_enc {S, 9} f32: absT 3 + quaR 4 + FoV 2 (fov passed through
    // relu(x) + 0.01, translation/quaternion linear)
    std::vector<float> pose_enc;
    // dense head outputs {S, H, W}: depth = exp(logits),
    // depth_conf = 1 + exp(logits)
    std::vector<float> depth;
    std::vector<float> depth_conf;
    // Original-VGGT point head outputs {S, H, W, 3} / {S, H, W}
    // (empty for vggt-omega, which has no point head)
    std::vector<float> world_points;
    std::vector<float> world_points_conf;
    // Pi3 outputs (empty for the VGGT builders). camera_poses are the
    // camera-to-world 4x4 matrices (row-major, S*16) after the host-side
    // SVD orthogonalization of the raw head output; pose_raw is the
    // pre-SVD fc_t|fc_rot stack (S*12); conf holds RAW logits (the
    // official model documents sigmoid() for probabilities).
    std::vector<float> camera_poses;  // {S, 4, 4}
    std::vector<float> pose_raw;      // {S, 12} (pi3) / {S, 7} (mapanything)
    std::vector<float> local_points;  // {S, H, W, 3}
    std::vector<float> conf;          // {S, H, W}
    // MapAnything outputs (empty for the other builders). mask is the
    // sigmoid probability; metric_scale = exp(scale-token head).
    // MoGe-2/MoGe-3: mask is the binary validity map (0/1) and
    // metric_scale = exp(scale head).
    std::vector<float> mask;  // {S, H, W}
    float metric_scale = 0.0f;
    // MoGe-2/MoGe-3 monocular family (empty for every other builder).
    // intrinsics are the NORMALIZED 3x3 row-major matrix (fx, fy relative to
    // the image width / height, cx = cy = 0.5); normal is the L2-normalized
    // normal map and stays empty when the GGUF carries no normal head
    // (moge2).
    std::vector<float> intrinsics;  // {S, 3, 3}
    std::vector<float> normal;      // {S, H, W, 3}
    // vggt-omega text alignment (enable_alignment=True checkpoints): the
    // L2-normalized language-aligned embedding {2048} read out of the
    // final cached layer (empty when the GGUF carries no text head)
    std::vector<float> text_embedding;
    // Pi4 tracking (RuntimeOptions::tracking): motion-decoder patch tokens
    // {C, P, S} f32 in ggml ne0-fast layout (flat addr = c + C*(p + P*s)),
    // i.e. the readout output minus the 5 register tokens. Empty otherwise.
    std::vector<float> motion_tokens;
    // Pi4 tracking head outputs (empty unless tracking): tracks_2d pixel
    // coordinates {S, H, W, 2} (x, y) in the FULL-resolution grid, relative
    // to the query frame; visibility / tracking confidence {S, H, W} are
    // sigmoid PROBABILITIES (the official prediction convention).
    std::vector<float> tracks;      // {S, H, W, 2}
    std::vector<float> visibility;  // {S, H, W} probabilities
    std::vector<float> track_conf;  // {S, H, W} probabilities
    // Pi4 motion mask + lifted tracks (empty unless tracking):
    // dynamic_mask {S, H, W} sigmoid probabilities; tracks_3d {S, H, W, 3}
    // metric world points sampled at the track coordinates, NaN outside
    // the frame (the official lift_tracks convention).
    std::vector<float> dynamic_mask;  // {S, H, W} probabilities
    std::vector<float> tracks_3d;     // {S, H, W, 3} metric, NaN-padded
    // Token-consumer support (RuntimeOptions::expose_tokens): the
    // aggregator's cached-layer outputs {2*embed_dim, Nagg, S} f32, appended
    // per layer in cached_layer_idx order (each block contiguous, ne[0]
    // fastest). Per layer this is torch (S, Nagg, 2*embed_dim) under the
    // repo's memory-order rules. Empty unless requested at construction.
    std::vector<float> cached_tokens;
    // The cached layer indices behind cached_tokens (e.g. {4, 11, 17, 23}).
    std::vector<int> cached_layer_idx;
    // Tokens per view ahead of the patch rows: [0] = camera token,
    // [1 .. patch_token_start) = register tokens (patch_token_start
    // == 1 + num_register_tokens). The final cached layer's first
    // patch_token_start rows are the camera/register tokens; patch rows
    // start there in every cached layer.
    int patch_token_start = 0;
    // Geometry of the dense outputs. vggt-omega produces the input
    // resolution (pixel-shuffle head); original-VGGT produces the
    // patch-aligned resolution (Hp*patch, Wp*patch), which differs from the
    // input whenever H/W are not multiples of the patch size.
    int out_h = 0;
    int out_w = 0;
    // LoopMap refinement loop metadata (empty / zero for the other
    // builders): the adaptive endpoint K_stop, whether the rule fired, the
    // passes actually executed and every evaluated transition signal.
    // loop_passes holds every decoded pass (ascending step) and the primary
    // pass is also mirrored into the standard fields above.
    std::vector<LoopMapPassOutput> loop_passes;
    int loop_stop_step = 0;
    bool loop_stopped = false;
    int loop_executed_steps = 0;
    std::vector<float> loop_signals;
    // Wall-clock ms of every executed refinement pass (execution order),
    // aligned with loop_timing_steps; plus the effective stopping rule.
    std::vector<int> loop_timing_steps;
    std::vector<double> loop_pass_ms;
    int loop_max_steps = 0;
    float loop_cutoff = 0.0f;
    int loop_patience = 0;
    // LoopMap resident weight accounting right after graph construction:
    // total staged backend buffer, W8A16 trunk bytes resident as INT8, and the
    // F16-equivalent size of those weights. Device free/total memory is
    // sampled at the same point (0 when the backend does not report it).
    size_t loop_weights_buffer_bytes = 0;
    size_t loop_w8a16_resident_bytes = 0;
    size_t loop_w8a16_f16_bytes = 0;
    size_t loop_device_free_bytes = 0;
    size_t loop_device_total_bytes = 0;
    // Exact per-view pinhole intrinsics in pixels (fx, fy, cx, cy) when the
    // builder publishes them directly (LoopMap); empty otherwise.
    std::vector<float> pixel_intrinsics;  // {S, 4}
    // wall-clock timings (ms) filled by run(): "build_graphs",
    // "stage1_backbone", "stage2_aggregator", "stage3_heads",
    // "inference_total" (used by the CLI --timing JSON)
    std::map<std::string, double> timing_ms;
};

// Persistent LoopMap refinement-loop state (opaque to the C ABI).
struct LoopMapState;

// Runtime-measured memory facts of one built VGGTRuntime geometry: the
// backend buffers actually allocated (not a static model estimate) and the
// device's current free/total memory when the backend reports it.
struct MemoryInfo {
    int n_views = 0;
    uint64_t weights_bytes = 0;        // staged weight buffer(s)
    uint64_t graph_bytes = 0;          // gallocr compute buffer for n_views
    uint64_t tracker_bytes = 0;        // pi4 tracking stage buffer (optional)
    uint64_t scratch_bound_bytes = 0;  // per-op backend scratch upper bound
    uint64_t device_free_bytes = 0;    // 0 when the backend reports no memory
    uint64_t device_total_bytes = 0;   // 0 when the backend reports no memory
};

class VGGTRuntime {
public:
    // Does not take ownership of the GGUFModel; it must outlive the runtime.
    VGGTRuntime(const GGUFModel& model,
                Backend backend,
                int n_views,
                int height,
                int width,
                const RuntimeOptions& opts = RuntimeOptions());
    ~VGGTRuntime();

    // images_f32: S*3*H*W floats in [0,1], torch (S,3,H,W) order.
    // Returns false and logs on failure.
    bool run(const float* images_f32, VGGTOutputs& out);

    // LoopMap only: run with loop-state capture/continuation. Passing a
    // state with steps_done > 0 resumes that loop (images_f32 must be NULL);
    // a fresh call fills the state when non-null. Returns false for other
    // architectures or on failure.
    bool supports_loop() const;
    bool run_loop(const float* images_f32,
                  LoopMapState* state,
                  VGGTOutputs& out);
    void set_loop_max_steps(int max_steps);
    void set_loop_decode_steps(const std::vector<int>& decode_steps);
    void set_loop_decode_all(bool decode_all);
    void set_loop_progress_callback(LoopProgressCallback callback,
                                    void* user_data);

    // False when construction failed (unknown architecture / init error);
    // run() would return false as well.
    bool valid() const { return impl_ != nullptr; }
    // Memory facts of the built runtime (zeroed when invalid). Queries the
    // live backend buffers and current device memory.
    MemoryInfo memory_info() const;
    // When !valid(): true if the device could not hold this geometry (the
    // caller may retry with fewer views), and the reason ("" if unknown).
    bool out_of_memory() const { return out_of_memory_; }
    const std::string& error() const { return error_; }

    int n_views() const { return s_; }
    int height() const { return h_; }
    int width() const { return w_; }

    // Public nested types: Impl is the vggt-omega builder (registered as
    // "vggt_omega"); VGGTImpl is the original-VGGT builder ("vggt");
    // Pi3Impl is the Pi3 builder ("pi3"), Pi3XImpl Pi3-X ("pi3x"),
    // MultiViewReconImpl MapAnything ("mapanything"), Dust3rImpl DUSt3R
    // ("dust3r"), Pi4Impl Pi4 ("pi4"), MoGe2Impl MoGe-2 ("moge2") and
    // MoGe3Impl MoGe-3 ("moge3"). All implement IGraphBuilder
    // (see graph_builder.hpp).
    struct Impl;
    struct VGGTImpl;
    struct Pi3Impl;
    struct Pi3XImpl;
    struct MultiViewReconImpl;
    struct Dust3rImpl;
    struct Pi4Impl;
    struct MoGe2Impl;
    struct MoGe3Impl;

private:
    std::unique_ptr<IGraphBuilder> impl_;
    int s_ = 0, h_ = 0, w_ = 0;
    bool out_of_memory_ = false;
    std::string error_;
};

}  // namespace multi_view_recon
