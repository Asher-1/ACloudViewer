// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MultiViewRecon C API: universal feed-forward metric 3D reconstruction over
// the in-tree ggml port in core/AICore/src/tasks/multi_view_recon/ (aligned
// with the upstream MultiViewRecon reference:
// https://github.com/Asher-1/MultiViewRecon and, for LoopMap, the upstream
// loopmap-ggml runtime). ONE context type serves ten model architectures
// routed by the GGUF general.architecture key:
//   vggt_omega (3 published variants) / vggt / pi3 / pi3x / pi4 / mapanything /
//   dust3r / moge2 / moge3 / loopmap.
//
// One inference yields per-view dense geometry (depth plus architecture-
// specific confidence/mask/normals) plus camera outputs whose layout is an
// architecture property:
//   vggt_omega / vggt : pose_stride = 9, pose = pose_enc [n*9]
//                       (absT 3 + quaternion 4 scalar-last xyzw + FoV 2 =
//                       vertical/horizontal radians, FoV = relu(x) + 0.01)
//   pi3 / pi3x / pi4 / mapanything : pose_stride = 16, pose = camera-to-world
//                       4x4 row-major [n*16]
//   dust3r : pose_stride = 0, pose = NULL (no pose head, pair-wise)
//   moge2 / moge3 : pose_stride = 0, pose = NULL (monocular, n == 1;
//                       metric camera-frame points, binary mask, pixel
//                       intrinsics (fx, fy, cx, cy) [n*4], metric scale;
//                       moge3 adds normals)
//   loopmap : pose_stride = 9, pose = pose_enc [n*9] (same layout as the
//                       vggt family), world/common-frame points [n*H*W*3] in
//                       the view-0 frame, pixel intrinsics [n*4], z-depth;
//                       result_camera_to_world publishes the official
//                       row-major camera-to-world 4x4 [n*16]. The recurrent
//                       refinement loop runs encode once + K refine passes;
//                       the adaptive stopping endpoint K_stop is the primary
//                       result and result_loop_pass_* exposes every decoded
//                       pass.
//
// Thread-safety: a context is single-threaded. Use one context per consumer,
// or serialize access externally.
//
// Naming boundary: the task serves ten architectures, so every symbol it
// owns uses the multi_view_recon spelling. The tokens below that spell one
// model are data, not leftovers: "mapanything" is the literal GGUF
// general.architecture value and the published file-name prefix
// (mapanything-{f16,q8_0,q5_K}.gguf) of one of those families and "MapAnything"
// names that upstream project's own recipe. Renaming any of them would
// de-sync the catalog from its 31 pinned assets.
//
// GGUF models: published pre-converted weights at
//   https://huggingface.co/Asher-1/multi_view_recon
// (see the model catalog entry points below and aicore/asset_digests.h).

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "aicore/export.h"
#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Returns the ABI version of the MultiViewRecon C API (bump on breaking ABI
 *  changes). */
AICORE_CAPI int aicore_multi_view_recon_abi_version(void);

typedef struct aicore_multi_view_recon_ctx aicore_multi_view_recon_ctx;
typedef struct aicore_multi_view_recon_options aicore_multi_view_recon_options;

/** Creates a default options struct (device "auto", threads 0 = backend
 *  default, image size 0 = checkpoint's nominal resolution, resize mode
 *  "balanced"). Release with aicore_multi_view_recon_options_free. */
AICORE_CAPI aicore_multi_view_recon_options*
aicore_multi_view_recon_options_new(void);
/** Releases an options struct created by aicore_multi_view_recon_options_new.
 */
AICORE_CAPI void aicore_multi_view_recon_options_free(
        aicore_multi_view_recon_options* opts);
/** Selects the inference device: NULL or "auto", "cpu", "gpu", "vulkan"
 *  (optionally ":N"), "cuda" (Linux/Windows). */
AICORE_CAPI void aicore_multi_view_recon_options_set_device(
        aicore_multi_view_recon_options* opts, const char* device);
/** CPU thread count; <= 0 picks the backend default. */
AICORE_CAPI void aicore_multi_view_recon_options_set_threads(
        aicore_multi_view_recon_options* opts, int n_threads);
/** Preprocess longest-side target before inference. 0 (the default) uses the
 *  checkpoint's nominal resolution (aicore_multi_view_recon_context_default_
 * image_size); non-zero values are clamped to a patch multiple. */
AICORE_CAPI void aicore_multi_view_recon_options_set_image_size(
        aicore_multi_view_recon_options* opts, int image_size);
/** Preprocessing mode: "balanced" (center-crop extreme aspect
 *  ratios into [0.5, 2.0], patch-multiple target shape), "max_size"
 *  (longest side = image size), "max_size_nocrop" (the max_size shape
 *  without the aspect crop: the official Pi4 Space load_images keeps the
 *  full frame), "square" (original VGGT
 *  load_and_preprocess_images_square: black center-pad to a square, no
 *  aspect crop; result_view_valid_size reports the centered content
 *  rect), "strict" (LoopMap load_images: long-side grid from the first
 *  image, patch-multiple sides, >1% aspect-ratio mismatch fails),
 *  "stretch" (same grid, mixed aspects allowed) or "crop_resize"
 *  (official MapAnything crop_resize_if_necessary over the official ETH3D
 *  benchmark grid 512x336 at a 512 long side, 32:21 patch ratio scaled by
 *  image_size: cover-resize with Lanczos when downscaling / bicubic when
 *  upscaling, then centered crop; no aspect rejection). NULL/empty keeps
 *  the current value; any other value makes
 *  aicore_multi_view_recon_load_opts return a not-ready context whose
 *  last_error names the mode. */
AICORE_CAPI void aicore_multi_view_recon_options_set_resize_mode(
        aicore_multi_view_recon_options* opts, const char* mode);
/** Log level: 0=DEBUG, 1=INFO, 2=WARN, 3=ERROR (default 1). */
AICORE_CAPI void aicore_multi_view_recon_options_set_log_level(
        aicore_multi_view_recon_options* opts, int log_level);
/** Debug: dump parity stage tensors as raw f32 files into this directory
 *  after every run call (effective only in MULTI_VIEW_RECON_ENABLE_DUMP
 * builds). The string is copied; empty (default) disables dumping. */
AICORE_CAPI void aicore_multi_view_recon_options_set_dump_dir(
        aicore_multi_view_recon_options* opts, const char* dir);
/** pi4 only: enable the dense motion tracking head (motion decoder +
 *  tracker + motion mask) and select the query frame (sampled-frame index
 *  whose pixels are tracked across all views). Other architectures ignore
 *  the switch. Disabled (enable=0, query 0) by default. */
AICORE_CAPI void aicore_multi_view_recon_options_set_tracking(
        aicore_multi_view_recon_options* opts, int enable, int query_frame);
/** moge2/moge3 only: resample the raw heads to output_width x output_height
 *  (upstream vggt-cli --out-size H W; the official model uses the ORIGINAL
 *  image size). The focal/shift solve and all dense outputs/intrinsics use
 *  that output grid. Both values must be positive; 0 (or a non-positive
 *  pair) resets to the patch-aligned preprocessing grid. Other
 *  architectures ignore the option. */
AICORE_CAPI void aicore_multi_view_recon_options_set_out_size(
        aicore_multi_view_recon_options* opts, int out_height, int out_width);
/** Debug: F16 activation-island A/B mask for upstream parity drift
 *  attribution (effective only in MULTI_VIEW_RECON_ENABLE_DUMP builds; a
 *  no-op elsewhere). bit0 disables the geometry-decoder island (dec16),
 *  bit1 the point-head island (ph16), bit2 the encoder island (enc16) —
 *  the candidate mirror of the reference's MAPGGML_NO_DEC16 /
 *  MAPGGML_NO_PH16 / --f16-act same-binary switches. 0 (default) keeps
 *  the production gates. */
AICORE_CAPI void aicore_multi_view_recon_options_set_island_off(
        aicore_multi_view_recon_options* opts, int mask);
/** LoopMap only (ignored by the other architectures): F32-accuracy profile
 *  (default 1, upstream loopmap_ggml default): exact F32 attention on CUDA
 *  and F32-weight casting on CPU/CUDA. 0 opts into the fast F16 kernels.
 *  Explicitly setting 1 before load also opts LoopMap into the F32 profile
 *  on the other backends. */
AICORE_CAPI void aicore_multi_view_recon_options_set_f32_accuracy(
        aicore_multi_view_recon_options* opts, int enable);
/** LoopMap refinement loop (loopmap.models.adaptive_stopping). max_steps
 *  (default 32, >= 1) bounds the refine passes; cutoff (default 0.2, finite
 *  and >= 0) is the latent-token RMSE threshold (0 never fires = fixed
 *  budget); patience (default 1, >= 1) is the number of consecutive
 *  transitions below cutoff required to stop. Ignored by other
 *  architectures. */
AICORE_CAPI void aicore_multi_view_recon_options_set_max_steps(
        aicore_multi_view_recon_options* opts, int max_steps);
AICORE_CAPI void aicore_multi_view_recon_options_set_cutoff(
        aicore_multi_view_recon_options* opts, double cutoff);
AICORE_CAPI void aicore_multi_view_recon_options_set_patience(
        aicore_multi_view_recon_options* opts, int patience);
/** LoopMap only: extra passes to decode besides K_stop (each entry in
 *  [1, max_steps]). n <= 0 or NULL clears the list. The loop runs until the
 *  stopping rule has decided and every listed pass is decoded (upstream
 *  literal semantics). Ignored when decode_all is enabled. */
AICORE_CAPI void aicore_multi_view_recon_options_set_decode_steps(
        aicore_multi_view_recon_options* opts, const int* steps, int n);
/** LoopMap only: "Decode all passes" (default 0/off). When enabled, every
 *  pass the loop actually executes is decoded and retained: 1..K_stop for a
 *  fresh loop (the adaptive stopping rule still ends the loop at K_stop),
 *  or every newly executed pass of a resumed/continued loop. Takes
 *  precedence over decode_steps. */
AICORE_CAPI void aicore_multi_view_recon_options_set_decode_all(
        aicore_multi_view_recon_options* opts, int enable);
/** LoopMap only: legacy dense memory-schedule shortcut (prefer
 *  aicore_multi_view_recon_options_set_memory_preset).
 *  PLAIN = memory_efficient="off"; MEMORY_EFFICIENT = "on" (chunk_tokens
 *  65536, host offload disabled); MEMORY_EFFICIENT_OFFLOAD = "offload"
 *  (chunk_tokens 65536, host_offload_above_patches 0). Other values are
 *  ignored. Must be set before load_opts; ignored by the other architectures.
 */
typedef enum aicore_multi_view_recon_loop_memory_mode {
    AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_PLAIN = 0,
    AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_EFFICIENT = 1,
    AICORE_MULTI_VIEW_RECON_LOOP_MEMORY_EFFICIENT_OFFLOAD = 2
} aicore_multi_view_recon_loop_memory_mode;
AICORE_CAPI void aicore_multi_view_recon_options_set_memory_mode(
        aicore_multi_view_recon_options* opts, int mode);
/** LoopMap only: legacy schedule switch; prefer set_memory_mode. 0 forces
 *  the plain schedule (memory_efficient="off"); 1 requests memory_efficient
 *  on (memory preset "on"). Must be set before load_opts; ignored by the
 *  other architectures. */
AICORE_CAPI void aicore_multi_view_recon_options_set_memory_efficient(
        aicore_multi_view_recon_options* opts, int enable);
/** LoopMap only: unified inference schedules (upstream loopmap 08f4522 +
 *  7b8a2a7 multi-hardware alignment), resolved once at load_opts for the
 *  selected backend:
 *
 *  accelerate: "auto" (default) | "balanced" | "sparse" | "low_vram" |
 *      "off". On an accelerator backend (CUDA / Vulkan / Metal) "auto"
 *      resolves to "balanced" (native fast path + hybrid dense/ASAP3R
 *      sampled global attention); on CPU it resolves to "off". Explicit
 *      balanced/sparse/low_vram presets are also accepted on CPU through
 *      the native portable accelerated path (upstream 7b8a2a7).
 *  accelerate_backend: "auto" (default) | "triton" | "pytorch". Mirrors
 *      upstream AcceleratedInference.backend: auto/pytorch resolve to the
 *      native ggml accelerated path on every backend; "triton" is accepted
 *      only on the CUDA/Vulkan GPU class and rejected on CPU/Metal.
 *  memory_efficient: "auto" (default) | "on" | "offload" | "low_vram" |
 *      "off". On CUDA/Vulkan "auto" uses 65,536-token chunks, host offload
 *      above 1,000,000 patches and W8A16 trunk weight quantization
 *      (16,384 / 250,000 with accelerate low_vram). On Metal (Apple Silicon
 *      unified memory, upstream MPS policy) "auto" keeps the chunk sizes and
 *      W8A16 but disables host offload for the balanced/low_vram pairings.
 *      On CPU single-process it resolves to "off"; CPU sequence_parallel to
 *      "on".
 *  quantize_weights: per-channel INT8 trunk weights (W8A16) on accelerator
 *      memory-efficient models; 1 requests on (still requires an accelerator
 *      backend and memory_efficient enabled), 0 disables. Default follows
 *      the memory preset. The f32_accuracy profile and CPU quantize +
 *      dequantize once at staging as the upstream numeric reference
 *      (result_w8a16_resident_bytes reports 0 there); the CUDA/Vulkan fast
 *      profile keeps the exact int8 payload resident as Q8_0 blocks with a
 *      separate F32 per-row scale tensor consumed by ggml_mul_mat_ext
 *      (result_w8a16_resident_bytes reports the retained size).
 *  Invalid preset strings are ignored (keeping the previous option state);
 *  invalid resolved combinations (accelerate_backend="triton" on a
 *  non-CUDA/Vulkan backend, sequence_parallel with memory efficiency off)
 *  fail load_opts with last_error. */
AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate(
        aicore_multi_view_recon_options* opts, const char* preset);
AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate_backend(
        aicore_multi_view_recon_options* opts, const char* backend);
AICORE_CAPI void aicore_multi_view_recon_options_set_memory_preset(
        aicore_multi_view_recon_options* opts, const char* preset);
AICORE_CAPI void aicore_multi_view_recon_options_set_quantize_weights(
        aicore_multi_view_recon_options* opts, int enable);
/** LoopMap only: explicit overrides of the resolved AcceleratedInference
 *  fields (budget in (0, 1]; dense threshold >= 0; min sampled keys >= 2;
 *  warm-start bool; deterministic seed). Invalid values are ignored. */
AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate_budget(
        aicore_multi_view_recon_options* opts, double budget);
AICORE_CAPI void
aicore_multi_view_recon_options_set_accelerate_dense_token_threshold(
        aicore_multi_view_recon_options* opts, int tokens);
AICORE_CAPI void
aicore_multi_view_recon_options_set_accelerate_min_sampled_keys(
        aicore_multi_view_recon_options* opts, int min_keys);
AICORE_CAPI void
aicore_multi_view_recon_options_set_accelerate_warm_start_kmeans(
        aicore_multi_view_recon_options* opts, int enable);
AICORE_CAPI void aicore_multi_view_recon_options_set_accelerate_seed(
        aicore_multi_view_recon_options* opts, int seed);
/** LoopMap memory-efficient schedule: query rows processed per chunk
 *  override (values below 8192 are accepted but logged as a stress
 *  profile; non-positive values are ignored). Unset follows the resolved
 *  memory preset. Must be set before load_opts. */
AICORE_CAPI void aicore_multi_view_recon_options_set_chunk_tokens(
        aicore_multi_view_recon_options* opts, int chunk_tokens);
/** LoopMap memory-efficient schedule: host-offload threshold override in
 *  patches. >= 0 moves x_0 / latent / dense taps to host memory when
 *  S * patches exceeds the threshold; -1 disables offload. Unset follows the
 *  resolved memory preset. Must be set before load_opts. */
AICORE_CAPI void aicore_multi_view_recon_options_set_host_offload_above_patches(
        aicore_multi_view_recon_options* opts, int patches);
/** LoopMap memory-efficient schedule: retained outputs. -1 = auto (default;
 *  upstream: dense only on endpoint/decode passes), 0 = dense (all four
 *  cached taps), 1 = camera (final layer camera/register rows), 2 = none (no
 *  dense decode; refine only). Invalid values are ignored. Must be set before
 *  load_opts. */
AICORE_CAPI void aicore_multi_view_recon_options_set_retained_outputs(
        aicore_multi_view_recon_options* opts, int mode);
/** LoopMap only: sequence-parallel rank/device count (upstream
 *  ParallelLoopMapper / --num-gpus). Default 1; values < 1 are ignored.
 *  > 1 splits the views across that many visible GPUs of the selected
 *  device family (auto/cuda/vulkan allocate family:0..P-1) or reuses one
 *  device when an explicit indexed device (e.g. "cuda:0") or "cpu" is
 *  requested (single-device protocol validation). It requires the LoopMap
 *  architecture and memory_efficient != "off" (resolved through the unified
 *  schedule, which fails load_opts otherwise); other architectures reject
 *  load_opts when num_gpus > 1. */
AICORE_CAPI void aicore_multi_view_recon_options_set_num_gpus(
        aicore_multi_view_recon_options* opts, int num_gpus);
/** LoopMap only: run the refinement loop over `views` and capture the loop
 *  state in *out_state (opaque, free with
 *  aicore_multi_view_recon_loop_state_free). Same result store contract as
 *  run_images. If out_state is NULL the call behaves like run_images and
 *  captures no state. Other architectures fail (-1). */
typedef struct aicore_multi_view_recon_loop_state
        aicore_multi_view_recon_loop_state;
AICORE_CAPI int aicore_multi_view_recon_run_images_state(
        aicore_multi_view_recon_ctx* ctx,
        const aicore_image_view* views,
        int32_t n_views,
        aicore_multi_view_recon_loop_state** out_state);
/** LoopMap only: continue a captured loop state without re-encoding
 *  (loopmap_run_frames/resume semantics). The context's max_steps /
 *  decode_steps define the new bound and decoded passes; the state's
 *  stopping rule and inference settings must match. Returns 0 ok, -1 error. */
AICORE_CAPI int aicore_multi_view_recon_resume_state(
        aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_loop_state* state);
/** LoopMap only: update the refinement budget / extra decoded passes on an
 *  existing context (no graph rebuild). Invalid values are ignored. */
AICORE_CAPI void aicore_multi_view_recon_ctx_set_max_steps(
        aicore_multi_view_recon_ctx* ctx, int max_steps);
AICORE_CAPI void aicore_multi_view_recon_ctx_set_decode_steps(
        aicore_multi_view_recon_ctx* ctx, const int* steps, int n);
AICORE_CAPI void aicore_multi_view_recon_ctx_set_decode_all(
        aicore_multi_view_recon_ctx* ctx, int enable);
/** LoopMap only: per-refinement-pass progress callback. Invoked once per
 *  executed pass on the inference thread, before the run returns.
 *  step/max_steps are 1-based/limit; signal_rmse is the latent-token RMSE
 *  transition signal (< 0 when no signal was evaluated: pass 1 or a trailing
 *  requested decode pass after the stopping rule fired); is_endpoint is
 *  non-zero when this pass ended the loop (adaptive rule fired or max_steps
 *  reached, i.e. the K_stop pass); pass_ms is this pass wall time and
 *  elapsed_ms is the wall time since loop start. The callback and user_data
 *  are borrowed and must stay valid until run_images/run_frames returns;
 *  NULL clears it. Other architectures ignore it. Setting it does not
 *  rebuild graphs and may be changed between runs. */
typedef void (*aicore_multi_view_recon_loop_progress_fn)(void* user_data,
                                                         int32_t step,
                                                         int32_t max_steps,
                                                         double signal_rmse,
                                                         int32_t is_endpoint,
                                                         double pass_ms,
                                                         double elapsed_ms);
AICORE_CAPI void aicore_multi_view_recon_ctx_set_loop_progress_callback(
        aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_loop_progress_fn callback,
        void* user_data);
AICORE_CAPI int aicore_multi_view_recon_loop_state_steps_done(
        const aicore_multi_view_recon_loop_state* state);
AICORE_CAPI int aicore_multi_view_recon_loop_state_stop_step(
        const aicore_multi_view_recon_loop_state* state);
AICORE_CAPI int aicore_multi_view_recon_loop_state_stopped(
        const aicore_multi_view_recon_loop_state* state);
AICORE_CAPI int aicore_multi_view_recon_loop_state_save(
        const aicore_multi_view_recon_loop_state* state, const char* path);
AICORE_CAPI aicore_multi_view_recon_loop_state*
aicore_multi_view_recon_loop_state_load(const char* path);
AICORE_CAPI void aicore_multi_view_recon_loop_state_free(
        aicore_multi_view_recon_loop_state* state);

/** Load a MultiViewRecon-family GGUF (multi_view_recon_models catalog). Returns
 * a context whose is_ready() may still be 0 (device admission failure); inspect
 * aicore_multi_view_recon_last_error(). NULL only on invalid input or
 *  out-of-memory. */
AICORE_CAPI aicore_multi_view_recon_ctx* aicore_multi_view_recon_load_opts(
        const char* gguf_path, const aicore_multi_view_recon_options* opts);
/** Releases a context; safe on NULL. Contexts must not be destroyed while a
 *  worker thread is inside a run call (serialize externally). */
AICORE_CAPI void aicore_multi_view_recon_free(aicore_multi_view_recon_ctx* ctx);
/** Returns 1 only when the context owns a successfully loaded model. */
AICORE_CAPI int aicore_multi_view_recon_is_ready(
        const aicore_multi_view_recon_ctx* ctx);
/** Returns the last error message of the context (NULL when none). */
AICORE_CAPI const char* aicore_multi_view_recon_last_error(
        const aicore_multi_view_recon_ctx* ctx);
/** Releases any buffer returned by an aicore_multi_view_recon_* function
 *  (JSON/RGB helpers). Safe on NULL. */
AICORE_CAPI void aicore_multi_view_recon_free_buffer(void* p);

/** Load an image file as tightly-packed RGB (HWC, 3 bytes/pixel).
 *  Compatibility helper for path-driven callers; the typed hot path is
 *  aicore_multi_view_recon_run_images with borrowed aicore_image_view values.
 *  Caller frees \p out_rgb with aicore_multi_view_recon_free_buffer. */
AICORE_CAPI int aicore_multi_view_recon_load_path_rgb(const char* image_path,
                                                      uint8_t** out_rgb,
                                                      int32_t* out_width,
                                                      int32_t* out_height);

/** ---- typed inference ----
 *
 *  Multi-view inference from DECODED images. Every view must be non-NULL
 *  with positive dimensions, a known format and row_stride_bytes >=
 *  width * channels (else -1); the selected resize mode's preprocessing
 *  (balanced/max_size: white padding of mixed sizes; square: black
 *  center-pad) runs inside. n_views >= 1;
 *  the compute cost grows quadratically with the view count (full
 *  inter-frame attention), so keep batches modest. Returns 0 on success,
 *  -1 on contract/validation errors, -2 on runtime/inference errors and -3
 *  when the device cannot hold this many views at this resolution (the
 *  graph buffer or the estimated per-op backend scratch exceeds free device
 *  memory; nothing ran, the context stays usable, so retrying with fewer
 *  views is valid). Inspect aicore_multi_view_recon_last_error.
 *
 *  The result is owned by the context and stays valid until the next run
 *  call or aicore_multi_view_recon_free. All accessors below are borrowed,
 *  read-only views of that store — never freed by the caller. */
AICORE_CAPI int aicore_multi_view_recon_run_images(
        aicore_multi_view_recon_ctx* ctx,
        const aicore_image_view* views,
        int32_t n_views);

/** Parity feed: preprocessed frames, n_views*3*height*width floats in
 *  [0,1], torch (n,3,H,W) order — the bit-exact --bin contract of the
 *  upstream CLI. Same result store contract as run_images. */
AICORE_CAPI int aicore_multi_view_recon_run_frames(
        aicore_multi_view_recon_ctx* ctx,
        const float* frames_f32,
        int32_t n_views,
        int32_t height,
        int32_t width);

/** Number of views of the most recent successful run (0 before the first
 *  run or after a failed call left no result). */
AICORE_CAPI int32_t aicore_multi_view_recon_result_view_count(
        const aicore_multi_view_recon_ctx* ctx);
/** Dense-output geometry of the most recent run: vggt_omega resolves to the
 *  preprocessed input resolution; the other builders resolve to the
 *  patch-aligned grid (moge2/moge3 instead resolve to the out-size option
 *  when it is set). 0 before the first run. */
AICORE_CAPI int32_t
aicore_multi_view_recon_result_height(const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t
aicore_multi_view_recon_result_width(const aicore_multi_view_recon_ctx* ctx);
/** Normalized general.architecture of the loaded GGUF ("vggt_omega",
 *  "vggt", "pi3", "pi3x", "pi4", "mapanything", "dust3r", "moge2",
 *  "moge3", "loopmap"; "" when not ready). */
AICORE_CAPI const char* aicore_multi_view_recon_result_architecture(
        const aicore_multi_view_recon_ctx* ctx);

/** Per-view RESIZED content size (w, h) BEFORE the centered pad to the
 *  common grid (white; black in "square" mode), expressed in PIXELS OF THE
 *  RESULT GRID (scaled proportionally when the MoGe out-size option
 *  differs from the preprocessing grid). Pixels outside the valid
 *  rect are padded filler — consumers must skip them when
 *  unprojecting/fusing (the model sees filler there and its predictions
 *  are not meaningful). Returns 0 on success; -1 on invalid arguments. */
AICORE_CAPI int aicore_multi_view_recon_result_view_valid_size(
        const aicore_multi_view_recon_ctx* ctx,
        int32_t view,
        int32_t* w,
        int32_t* h);

/** Dense depth [n*H*W] view-major. vggt family: the dedicated depth head
 *  (exp of logits). pi3 family and pi4: camera-frame z of the local points.
 *  dust3r: camera-frame z of the pointmaps. mapanything: metric distance
 *  ALONG the ray (not z). moge2/moge3: metric camera-frame z. NULL until the
 *  first successful run. */
AICORE_CAPI const float* aicore_multi_view_recon_result_depth(
        const aicore_multi_view_recon_ctx* ctx);
/** Confidence [n*H*W]. vggt family: depth_conf = 1+exp(logits) (>= 1).
 *  pi3 family: RAW logits (apply sigmoid for probabilities). pi4: sigmoid
 *  probability (0..1). dust3r: 1+exp. NULL when the model has none (moge2/
 *  moge3 publish a binary mask through result_mask; loopmap has no
 *  confidence head). */
AICORE_CAPI const float* aicore_multi_view_recon_result_conf(
        const aicore_multi_view_recon_ctx* ctx);
/** Per-view local pointmaps [n*H*W*3] (camera frame, xyz); dust3r views
 *  live in view1's frame. mapanything: UNIT camera-frame ray directions
 *  instead (upstream reuses the buffer; result_points = c2w applied to
 *  ray * result_depth). moge2/moge3: METRIC camera-frame points rebuilt from
 *  depth + intrinsics and multiplied by result_scale. */
AICORE_CAPI const float* aicore_multi_view_recon_result_local_points(
        const aicore_multi_view_recon_ctx* ctx);
/** World/common-frame pointmaps [n*H*W*3]. mapanything: the common-frame
 *  points. vggt-1b: the official point head (view0 frame). dust3r: view2's
 *  pointmap in view1's frame. NULL when the model has no point head. */
AICORE_CAPI const float* aicore_multi_view_recon_result_points(
        const aicore_multi_view_recon_ctx* ctx);
/** Preprocessed model-input RGB8 image of view \p view_index: interleaved
 *  RGB (3 bytes/pixel, row-major) at the preprocessing grid, equal to the
 *  upstream load_images pixels (uint8 round trip of the resized input).
 *  out_height / out_width receive that grid's size (may be NULL). Returns a
 *  borrowed pointer valid until the next run call or
 *  aicore_multi_view_recon_free; NULL when no result is available or
 *  view_index is out of range. Architectures that resize their output
 *  (MoGe out_size) may report a preprocessing grid distinct from
 *  result_height / result_width. */
AICORE_CAPI const unsigned char* aicore_multi_view_recon_result_processed_rgb(
        const aicore_multi_view_recon_ctx* ctx,
        int32_t view_index,
        int32_t* out_height,
        int32_t* out_width);
/** mapanything: non-ambiguous mask [n*H*W] (sigmoid probability).
 *  moge2/moge3: binary validity mask [n*H*W] (0/1; includes the depth > 0
 *  gate on moge3). */
AICORE_CAPI const float* aicore_multi_view_recon_result_mask(
        const aicore_multi_view_recon_ctx* ctx);
/** mapanything, pi4 and moge2/moge3: metric scale (exp of the scale head,
 *  [1]); pi4 and moge2/moge3 already fold it into result_local_points and
 *  result_depth. */
AICORE_CAPI const float* aicore_multi_view_recon_result_scale(
        const aicore_multi_view_recon_ctx* ctx);
/** Camera outputs of the most recent run; pose_stride is 9 (vggt family and
 *  loopmap), 16 (pi3 family) or 0 (dust3r, moge2/moge3: NULL pose). See the
 *  header comment for the per-family layout contract. */
AICORE_CAPI const float* aicore_multi_view_recon_result_pose(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_result_pose_stride(
        const aicore_multi_view_recon_ctx* ctx);
/** vggt-omega text-alignment variant only: L2-normalized language-aligned
 *  embedding; *out_dim receives the dimension (2048), 0 otherwise. */
AICORE_CAPI const float* aicore_multi_view_recon_result_text_embedding(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_dim);
/** moge2/moge3/loopmap: per-view pinhole intrinsics [n*4] as (fx, fy, cx,
 *  cy) in PIXELS of the result grid (normalized fx * width, fy * height,
 *  cx = width / 2, cy = height / 2). NULL for the other architectures. */
AICORE_CAPI const float* aicore_multi_view_recon_result_intrinsics(
        const aicore_multi_view_recon_ctx* ctx);
/** moge3 only: L2-normalized per-pixel normals [n*H*W*3] (zero outside the
 *  validity mask). NULL for moge2 and every other architecture. */
AICORE_CAPI const float* aicore_multi_view_recon_result_normal(
        const aicore_multi_view_recon_ctx* ctx);
/** pi4 tracking only (options tracking enabled, >= 2 views); NULL otherwise.
 *  tracks [n*H*W*2]: (x, y) pixel coordinates in the full-resolution grid
 *  relative to the query frame; visibility / track_conf [n*H*W]: sigmoid
 *  probabilities; dynamic_mask [n*H*W]: sigmoid probabilities; tracks_3d
 *  [n*H*W*3]: metric world points sampled at the track coordinates, NaN
 *  outside the frame. */
AICORE_CAPI const float* aicore_multi_view_recon_result_tracks(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const float* aicore_multi_view_recon_result_visibility(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const float* aicore_multi_view_recon_result_track_conf(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const float* aicore_multi_view_recon_result_dynamic_mask(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const float* aicore_multi_view_recon_result_tracks_3d(
        const aicore_multi_view_recon_ctx* ctx);
/** LoopMap only: official row-major camera-to-world 4x4 [n*16] relative to
 *  view 0 for the selected decoded pass. NULL for the other architectures. */
AICORE_CAPI const float* aicore_multi_view_recon_result_camera_to_world(
        const aicore_multi_view_recon_ctx* ctx);
/** LoopMap adaptive-stopping endpoint of the most recent run: K_stop, whether
 *  the rule fired, the passes actually executed and the evaluated transition
 *  signals (cumulative across continuations). 0 / NULL for the other
 *  architectures. */
AICORE_CAPI int32_t aicore_multi_view_recon_result_stop_step(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t
aicore_multi_view_recon_result_stopped(const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_result_executed_steps(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const float* aicore_multi_view_recon_result_signals(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_count);
/** LoopMap decoded passes (ascending step): pass count, the step of pass
 *  `index`, and selection of which pass the typed result accessors expose
 *  (default: the K_stop primary pass). select returns 0 on success. */
AICORE_CAPI int32_t aicore_multi_view_recon_result_loop_pass_count(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_result_loop_pass_step(
        const aicore_multi_view_recon_ctx* ctx, int32_t index);
AICORE_CAPI int aicore_multi_view_recon_result_select_loop_pass(
        aicore_multi_view_recon_ctx* ctx, int32_t index);
/** LoopMap only: per-refinement-pass wall-clock timings of the most recent
 *  run in execution order (each entry covers one executed pass, including
 *  its stopping-rule readback and any decode on that pass). *out_count
 *  receives the entry count (0 otherwise); NULL when none. */
AICORE_CAPI const double* aicore_multi_view_recon_result_loop_pass_ms(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_count);
/** LoopMap only: 1-based step number of per-pass timing entry `index`
 *  (0 when out of range). */
AICORE_CAPI int32_t aicore_multi_view_recon_result_loop_pass_timing_step(
        const aicore_multi_view_recon_ctx* ctx, int32_t index);

/** ABI version of aicore_multi_view_recon_loop_timings (bump on breaking
 *  changes). */
#define AICORE_MULTI_VIEW_RECON_LOOP_TIMINGS_ABI_VERSION 1u
/** LoopMap loop-phase timings of the most recent run in milliseconds with
 *  the upstream loopmap-cli meta.json timing_ms keys (build_graphs, encode,
 *  refine_total, decode_total, inference_total). The caller initializes
 *  struct_size and abi_version; mismatches are rejected. LoopMap only:
 *  returns -1 for other architectures or before the first successful run. */
typedef struct aicore_multi_view_recon_loop_timings {
    size_t struct_size;   /**< sizeof(aicore_multi_view_recon_loop_timings) */
    uint32_t abi_version; /**< AICORE_MULTI_VIEW_RECON_LOOP_TIMINGS_ABI_VERSION
                           */
    double build_graphs_ms;
    double encode_ms;
    double refine_total_ms;
    double decode_total_ms;
    double inference_total_ms;
} aicore_multi_view_recon_loop_timings;
AICORE_CAPI int aicore_multi_view_recon_result_loop_timings(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_loop_timings* out);
/** LoopMap only: weight-staging accounting and device memory of the most
 *  recent runtime construction. weights_buffer_bytes is the total staged
 *  backend buffer; w8a16_resident_bytes is the INT8-resident W8A16 trunk
 *  payload (0 on the staging-dequant reference); w8a16_f16_bytes is the
 *  F16-equivalent size of those weights; device_free/total_bytes are
 *  sampled right after graph construction (0 when the backend does not
 *  report it). 0 for other architectures or before a run. */
AICORE_CAPI uint64_t aicore_multi_view_recon_result_weights_buffer_bytes(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI uint64_t aicore_multi_view_recon_result_w8a16_resident_bytes(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI uint64_t aicore_multi_view_recon_result_w8a16_f16_bytes(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI uint64_t aicore_multi_view_recon_result_device_free_bytes(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI uint64_t aicore_multi_view_recon_result_device_total_bytes(
        const aicore_multi_view_recon_ctx* ctx);

/** Per-stage wall-clock timings of the most recent run as the common
 *  pipeline contract (preprocess = decode/resize/normalize + graph-input
 *  preparation; inference = upload + graph execution + readback;
 *  postprocess = typed-result construction; e2e = entry to ready result).
 *  Returns 0 on success, -1 when no inference has run yet. */
AICORE_CAPI int aicore_multi_view_recon_last_pipeline_timings(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_pipeline_timings* out_timings);

/** Preprocessing resize mode of the most recent run ("balanced",
 *  "max_size", "max_size_nocrop", "square", "strict", "stretch" or
 *  "crop_resize"). Empty string before a model is loaded. */
AICORE_CAPI const char* aicore_multi_view_recon_result_resize_mode(
        const aicore_multi_view_recon_ctx* ctx);
/** Effective preprocessing image resolution used by the most recent run
 *  (clamped to a patch multiple; 0 before the first run). */
AICORE_CAPI int32_t aicore_multi_view_recon_result_image_size(
        const aicore_multi_view_recon_ctx* ctx);

/** ---- Ground-truth accuracy evaluation ----
 *
 *  Scores a multi-view result against a WAI benchmark scene
 *  (<scene>/scene_meta.json plus <scene>/depth/<frame>.exr). The metrics are
 *  computed on the CPU from the typed result arrays: depth metrics use the
 *  official recon-alignment protocol (per-scene average-distance normalization
 *  over camera-frame points unprojected with the cropped GT intrinsics; dust3r
 *  has no global pose and scores its pair-wise common view-0 frame instead,
 *  comparing the radial distance and common-frame pointmaps); pose metrics
 *  use the official MapAnything ETH3D protocol (per-scene average-distance
 *  normalization over view-0 common-frame points, Horn/Umeyama alignment of
 *  the normalized camera centers, relative pose errors and AUC@5/15/30);
 *  cloud metrics use camera-frame Chamfer/F-score (tau=0.05 normalized
 *  units) plus depth-derived normal consistency; intrinsics use the cropped
 *  GT pinhole K; ray metrics (mapanything only) compare the predicted ray
 *  directions against GT back-projected rays; mask metrics report the IoU of
 *  the predicted validity mask (moge2/moge3 binary, mapanything sigmoid)
 *  against the GT valid-depth mask; normal metrics compare the MoGe-3 normal
 *  head against GT depth-derived normals; tracking metrics report the pi4
 *  tracks_3d Chamfer against the GT cloud when tracking is enabled. */
#define AICORE_MULTI_VIEW_RECON_EVAL_ABI_VERSION 2u

/** One structured evaluation metric: stable group ("depth", "pose",
 *  "intrinsics", "cloud", "ray", "mask", "normal", "tracking"), stable
 *  name and value. valid is 0 when the metric is not applicable (value is
 *  NaN). */
typedef struct aicore_multi_view_recon_metric {
    const char* group;
    const char* name;
    double value;
    int32_t valid;
} aicore_multi_view_recon_metric;

/** LoopMap per-decoded-pass evaluation entry (step is 1-based). signal_rmse
 *  is the latent-token RMSE transition signal at this pass (< 0 when no
 *  signal was evaluated: pass 1). */
typedef struct aicore_multi_view_recon_eval_pass {
    int32_t step;
    int32_t is_kstop;
    double signal_rmse;
    aicore_multi_view_recon_metric* metrics;
    int32_t metric_count;
} aicore_multi_view_recon_eval_pass;

/** Evaluation report owned by the caller after a successful evaluate call;
 *  free with aicore_multi_view_recon_eval_result_free. Callers initialize
 *  struct_size and abi_version before the call. */
typedef struct aicore_multi_view_recon_eval_result {
    size_t struct_size;
    uint32_t abi_version;
    aicore_multi_view_recon_metric* metrics;
    int32_t metric_count;
    aicore_multi_view_recon_eval_pass* passes;
    int32_t pass_count;
    int32_t matched_views;
    int32_t gt_frames;
    double gt_scale_factor;
    double pred_scale_factor;
    char* architecture;
    char* protocol;
} aicore_multi_view_recon_eval_result;

/** Options shared by the context and snapshot evaluation entry points. */
typedef struct aicore_multi_view_recon_eval_options {
    size_t struct_size;
    uint32_t abi_version;
    /** GT scene directory (containing scene_meta.json) or the
     *  scene_meta.json path itself. */
    const char* gt_path;
    /** Ordered input image paths matching the result views; each view is
     *  mapped to its GT frame by file stem / frame_name. NULL or a shorter
     *  list falls back to scene_meta frame order. */
    const char* const* view_paths;
    int32_t n_view_paths;
    /** LoopMap: evaluate every retained decoded pass and fill passes[]. */
    int32_t evaluate_loop_passes;
    int32_t flags; /**< reserved, 0 */
} aicore_multi_view_recon_eval_options;

/** Snapshot input for evaluating an owned result without a live context
 *  (Python MultiViewResult.evaluate). All dense arrays are borrowed for the
 *  call; view-major layout matches the result accessors. */
typedef struct aicore_multi_view_recon_eval_input {
    size_t struct_size;
    uint32_t abi_version;
    const char* architecture;
    int32_t n_views;
    int32_t height;
    int32_t width;
    const float* depth;           /**< n*H*W z-depth, EXCEPT mapanything:
                                   *   ray distance (local_points are unit
                                   *   ray directions). */
    const float* local_points;    /**< n*H*W*3 or NULL; mapanything rays. */
    const float* points;          /**< n*H*W*3 or NULL common-frame points. */
    const float* mask;            /**< n*H*W or NULL. */
    const float* camera_to_world; /**< n*16 row-major c2w or NULL. */
    const float* intrinsics;      /**< n*4 (fx, fy, cx, cy) or NULL. */
    const int32_t* valid_sizes;   /**< n*2 (w, h) content rect or NULL. */
    const char* resize_mode;      /**< preprocessing mode of the result. */
    int32_t image_size;           /**< preprocessing image resolution. */
    int32_t patch_size;           /**< model patch size. */
    const float* normal;          /**< n*H*W*3 L2-normalized per-pixel normals
                                   *   or NULL (moge3 only). */
    const float* tracks_3d;       /**< n*H*W*3 pi4 tracking world-frame
                                   *   points (NaN off-frame) or NULL. */
} aicore_multi_view_recon_eval_input;

/** Sets struct_size/abi_version on a caller-owned options struct and zeroes
 *  the fields. */
AICORE_CAPI void aicore_multi_view_recon_eval_options_init(
        aicore_multi_view_recon_eval_options* options);
/** Scores the current context result (and optionally its LoopMap decoded
 *  passes) against GT. Returns 0 on success; -1 on invalid arguments, missing
 *  or unreadable GT scene, or no matched GT frame. On success *out owns its
 *  metric arrays and strings until aicore_multi_view_recon_eval_result_free. */
AICORE_CAPI int aicore_multi_view_recon_evaluate_against_gt(
        const aicore_multi_view_recon_ctx* ctx,
        const aicore_multi_view_recon_eval_options* options,
        aicore_multi_view_recon_eval_result* out);
/** Snapshot variant of aicore_multi_view_recon_evaluate_against_gt. */
AICORE_CAPI int aicore_multi_view_recon_evaluate_input_against_gt(
        const aicore_multi_view_recon_eval_input* input,
        const aicore_multi_view_recon_eval_options* options,
        aicore_multi_view_recon_eval_result* out);
/** Releases every buffer owned by *result and zeroes it; safe on NULL. */
AICORE_CAPI void aicore_multi_view_recon_eval_result_free(
        aicore_multi_view_recon_eval_result* result);

#define AICORE_MULTI_VIEW_RECON_MEMORY_ABI_VERSION 1u

enum aicore_multi_view_recon_memory_field {
    AICORE_MVR_MEM_WEIGHTS = 1u << 0,
    AICORE_MVR_MEM_GRAPH = 1u << 1,
    AICORE_MVR_MEM_TRACKER = 1u << 2,
    AICORE_MVR_MEM_SCRATCH = 1u << 3,
    AICORE_MVR_MEM_DEVICE = 1u << 4,
};

/** Runtime-measured memory facts of the most recent successful run: the
 *  backend buffers actually allocated for its graph geometry (staged
 *  weights, the gallocr compute buffer for `views` views, the optional pi4
 *  tracker buffer, the per-op scratch upper bound) and the device's current
 *  free/total memory. These are measurements, not a static per-frame
 *  estimate; inspect valid_fields because backends without memory reporting
 *  (CPU) leave AICORE_MVR_MEM_DEVICE clear. Returns 0 on success, -1 when no
 *  run has built a runtime yet or on invalid arguments. */
typedef struct aicore_multi_view_recon_memory_info {
    uint32_t abi_version;
    uint32_t valid_fields; /* enum aicore_multi_view_recon_memory_field */
    int32_t views;         /* views the graph buffer was built for */
    uint32_t reserved;
    uint64_t weights_bytes;
    uint64_t graph_bytes;
    uint64_t tracker_bytes;
    uint64_t scratch_bound_bytes;
    uint64_t device_free_bytes;
    uint64_t device_total_bytes;
} aicore_multi_view_recon_memory_info;

AICORE_CAPI int aicore_multi_view_recon_last_memory_info(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_multi_view_recon_memory_info* out_info);

/** Model introspection. */
/** GGUF patch size (14 for the vggt/pi3/moge families, 16 for
 *  pi4/dust3r/loopmap). */
AICORE_CAPI int32_t
aicore_multi_view_recon_context_patch_size(aicore_multi_view_recon_ctx* ctx);
/** Checkpoint's nominal preprocessing resolution (512 for vggt-omega, pi4,
 *  dust3r and loopmap; 518 for the others including moge2/moge3; 0 when not
 *  ready). */
AICORE_CAPI int32_t aicore_multi_view_recon_context_default_image_size(
        aicore_multi_view_recon_ctx* ctx);
/** Backend-RESOLVED device name (surfaces silent CPU fallbacks). Owned by
 *  the context; copy before freeing. */
AICORE_CAPI const char* aicore_multi_view_recon_context_device(
        const aicore_multi_view_recon_ctx* ctx);
/** Effective CPU thread count after the auto (<=0) resolution. */
AICORE_CAPI int aicore_multi_view_recon_context_threads(
        const aicore_multi_view_recon_ctx* ctx);
/** LoopMap only: resolved sequence-parallel rank count (0 for other
 *  architectures or a NULL context). */
AICORE_CAPI int32_t aicore_multi_view_recon_context_num_gpus(
        const aicore_multi_view_recon_ctx* ctx);
/** LoopMap only: resolved inference schedule of the loaded context (empty
 *  string / 0 for other architectures). accelerate_preset is one of
 *  "off", "balanced", "sparse", "low_vram"; accelerate_backend is
 *  "native" when accelerated (native ggml path for upstream auto/pytorch/
 *  triton) or "off"; memory_preset is one of "off", "on", "offload",
 *  "low_vram", "balanced-auto"; retained_outputs is -1 (auto) or 0/1/2;
 *  quantize_weights is the resolved W8A16 flag. */
AICORE_CAPI const char* aicore_multi_view_recon_context_accelerate_preset(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const char* aicore_multi_view_recon_context_accelerate_backend(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI const char* aicore_multi_view_recon_context_memory_preset(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_context_accelerated(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_context_quantize_weights(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_context_retained_outputs(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_context_chunk_tokens(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_context_host_offload_above_patches(
        const aicore_multi_view_recon_ctx* ctx);

/** Returns a JSON summary of the loaded model and the latest run.
 *  Caller frees with aicore_multi_view_recon_free_buffer. */
AICORE_CAPI char* aicore_multi_view_recon_info_json(
        aicore_multi_view_recon_ctx* ctx);

/** Warms up the backend for `device` (thin wrapper of aicore_warmup_backend
 *  kept for task-symmetric plugin code). */
AICORE_CAPI int aicore_multi_view_recon_warmup_backend(const char* device);
/** Releases process-wide MultiViewRecon runtime resources it owns (idempotent;
 *  delegates to aicore_runtime_shutdown and never destroys live contexts). */
AICORE_CAPI void aicore_multi_view_recon_shutdown(void);
/** Returns the local model cache directory (…/extract/multi_view_recon_models).
 *  Caller frees with aicore_multi_view_recon_free_buffer. */
AICORE_CAPI char* aicore_multi_view_recon_model_cache_dir(void);

/** Published GGUF catalog (Hugging Face Asher-1/multi_view_recon). */
typedef struct aicore_multi_view_recon_model_entry {
    const char* filename;
    const char* download_url;
    const char* display_name;
    const char* quant_note;
    const char* license_note;
    /** Model-variant grouping key shared by the quantization rows of one
     *  checkpoint family ("vggt-omega-1b-512", "mapanything", ...). The
     *  qMultiViewRecon dialog renders one page per distinct variant, ordered by
     *  the catalog (first variant = the accuracy pick). */
    const char* variant;
    int64_t size_bytes; /**< exact published size (0 = unknown) */
    /** Official-parity inference defaults for this variant, sourced from
     *  the upstream repos' own reconstruction recipes:
     *  - resize mode: "balanced" (omega / mapanything / pi3 / dust3r
     *    load_and_preprocess_images) or "square" (original VGGT
     *    load_and_preprocess_images_square: center-pad to square, resize).
     *  - confidence filter: "normalized" (threshold on the family-unified
     *    sigmoid(logit) scale, [0,1)) or "percentile" (drop the lowest N
     *    percent of confidences, the official MapAnything gradio semantics;
     *    then default_min_conf is a percentage 0..99). */
    const char* default_resize_mode;
    const char* conf_filter;
    float default_min_conf;
} aicore_multi_view_recon_model_entry;

/** Number of catalog entries (12 variants, 2-3 published quantizations each:
 *  31 rows). */
AICORE_CAPI int aicore_multi_view_recon_model_count(void);
/** Catalog entry at `index` (NULL when out of range). Returned pointers are
 *  stable for the process lifetime. */
AICORE_CAPI const aicore_multi_view_recon_model_entry*
aicore_multi_view_recon_model_at(int index);
/** Index of the entry the catalog declares as its default (the visible
 *  "(recommended)" row). Returns 0 for empty/unknown views. */
AICORE_CAPI int aicore_multi_view_recon_model_default_index(void);
/** Returns the catalog entry whose filename matches (NULL when not
 *  found). */
AICORE_CAPI const aicore_multi_view_recon_model_entry*
aicore_multi_view_recon_model_by_filename(const char* filename);
/** Returns the base URL of the published model repo. */
AICORE_CAPI const char* aicore_multi_view_recon_model_download_base(void);

#ifdef __cplusplus
} /* extern "C" */
#endif
