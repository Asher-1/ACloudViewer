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
// https://github.com/Asher-1/MultiViewRecon). ONE context type serves nine
// model architectures routed by the GGUF general.architecture key:
//   vggt_omega (3 published variants) / vggt / pi3 / pi3x / pi4 / mapanything /
//   dust3r / moge2 / moge3.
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
//
// Thread-safety: a context is single-threaded. Use one context per consumer,
// or serialize access externally.
//
// Naming boundary: the task serves nine architectures, so every symbol it
// owns uses the multi_view_recon spelling. The tokens below that spell one
// model are data, not leftovers: "mapanything" is the literal GGUF
// general.architecture value and the published file-name prefix
// (mapanything-{f16,q8_0,q5_K}.gguf) of one of those families and "MapAnything"
// names that upstream project's own recipe. Renaming any of them would
// de-sync the catalog from its 29 pinned assets.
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
 *  full frame) or "square" (original VGGT
 *  load_and_preprocess_images_square: black center-pad to a square, no
 *  aspect crop; result_view_valid_size reports the centered content
 *  rect). NULL/empty keeps the current value; any other value makes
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
 *  "moge3"; "" when not ready). */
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
 *  moge3 publish a binary mask through result_mask instead). */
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
/** Camera outputs of the most recent run; pose_stride is 9 (vggt family),
 *  16 (pi3 family) or 0 (dust3r, moge2/moge3: NULL pose). See the header
 *  comment for the per-family layout contract. */
AICORE_CAPI const float* aicore_multi_view_recon_result_pose(
        const aicore_multi_view_recon_ctx* ctx);
AICORE_CAPI int32_t aicore_multi_view_recon_result_pose_stride(
        const aicore_multi_view_recon_ctx* ctx);
/** vggt-omega text-alignment variant only: L2-normalized language-aligned
 *  embedding; *out_dim receives the dimension (2048), 0 otherwise. */
AICORE_CAPI const float* aicore_multi_view_recon_result_text_embedding(
        const aicore_multi_view_recon_ctx* ctx, int32_t* out_dim);
/** moge2/moge3 only: per-view pinhole intrinsics [n*4] as (fx, fy, cx, cy)
 *  in PIXELS of the result grid (normalized fx * width, fy * height,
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

/** Per-stage wall-clock timings of the most recent run as the common
 *  pipeline contract (preprocess = decode/resize/normalize + graph-input
 *  preparation; inference = upload + graph execution + readback;
 *  postprocess = typed-result construction; e2e = entry to ready result).
 *  Returns 0 on success, -1 when no inference has run yet. */
AICORE_CAPI int aicore_multi_view_recon_last_pipeline_timings(
        const aicore_multi_view_recon_ctx* ctx,
        aicore_pipeline_timings* out_timings);

/** Model introspection. */
/** GGUF patch size (14 for the vggt/pi3 families, 16 for pi4/dust3r). */
AICORE_CAPI int32_t
aicore_multi_view_recon_context_patch_size(aicore_multi_view_recon_ctx* ctx);
/** Checkpoint's nominal preprocessing resolution (512 for vggt-omega, pi4
 *  and dust3r, 518 for the others including moge2/moge3; 0 when not ready). */
AICORE_CAPI int32_t aicore_multi_view_recon_context_default_image_size(
        aicore_multi_view_recon_ctx* ctx);
/** Backend-RESOLVED device name (surfaces silent CPU fallbacks). Owned by
 *  the context; copy before freeing. */
AICORE_CAPI const char* aicore_multi_view_recon_context_device(
        const aicore_multi_view_recon_ctx* ctx);
/** Effective CPU thread count after the auto (<=0) resolution. */
AICORE_CAPI int aicore_multi_view_recon_context_threads(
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

/** Number of catalog entries (11 variants, 2-3 published quantizations each:
 *  29 rows). */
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
