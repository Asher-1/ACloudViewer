// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// SAM 2 / SAM 2.1 / SAM 3 image & video segmentation C API.
//
// The ggml engine under core/AICore/src/tasks/sam3/ is an in-tree port of
// sam3-ggml (https://github.com/Asher-1/sam3-ggml), a single-file C++14
// library running Segment Anything 2 / 2.1 / 3 on CPU, CUDA, Vulkan and
// Metal through the project's selected tensor backend.
// The upstream source is MIT licensed.
//
// Supported models (all GGUF, published in the cloudViewer_downloads "sam"
// release): sam3-* (full text+detector), sam3-visual-* (no text encoder),
// sam2* / sam2.1* (Hiera backbone, visual-only). sam3-f32 is intentionally
// not published (too large) and not in the catalog.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "aicore/export.h"
#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Returns the ABI version of the SAM3 C API (bump on breaking ABI
 *  changes). */
AICORE_CAPI int aicore_sam3_abi_version(void);

typedef struct aicore_sam3_ctx aicore_sam3_ctx;
typedef struct aicore_sam3_options aicore_sam3_options;
typedef struct aicore_sam3_tracker_ctx aicore_sam3_tracker_ctx;

/** Model family, mirroring sam3_model_type upstream. */
enum aicore_sam3_model_type {
    AICORE_SAM3_MODEL_SAM3 = 0,        /**< full SAM3 (ViT + text detector) */
    AICORE_SAM3_MODEL_SAM3_VISUAL = 1, /**< SAM3 visual-only (no text) */
    AICORE_SAM3_MODEL_SAM_HQ = 3,      /**< SAM-HQ ViT-B/L/H */
    AICORE_SAM3_MODEL_SAM2 = 2,        /**< SAM2 / SAM2.1 Hiera */
    AICORE_SAM3_MODEL_SAM = 4,         /**< original SAM ViT */
    AICORE_SAM3_MODEL_SAM_MED2D = 5,   /**< SAM-Med2D ViT-B */
    AICORE_SAM3_MODEL_EDGE_SAM = 6,    /**< EdgeSAM RepViT-M1 */
    AICORE_SAM3_MODEL_EFFICIENTVIT_SAM = 7, /**< EfficientViT-SAM L0/L1 */
    AICORE_SAM3_MODEL_GECO = 8, /**< SAM-HQ ViT-H exemplar counting */
};

/** Creates a default options struct (device "auto", threads 0 = backend
 *  default). Release with aicore_sam3_options_free. */
AICORE_CAPI aicore_sam3_options* aicore_sam3_options_new(void);
/** Releases an options struct created by aicore_sam3_options_new. */
AICORE_CAPI void aicore_sam3_options_free(aicore_sam3_options* opts);
/** Selects the inference device: NULL or "auto" (platform order: Metal ->
 *  CPU on macOS, CUDA -> CPU on Linux/Windows), "cpu", "cuda", "vulkan",
 *  "metal" (macOS). GPU names also accept the ":0" suffix. */
AICORE_CAPI void aicore_sam3_options_set_device(aicore_sam3_options* opts,
                                                const char* device);
/** CPU thread count; <= 0 picks the backend default. */
AICORE_CAPI void aicore_sam3_options_set_threads(aicore_sam3_options* opts,
                                                 int n_threads);
/** Override the encoder input resolution (0 = model default, e.g. 1008 for
 *  SAM3, 1024 for SAM2.1). */
AICORE_CAPI void aicore_sam3_options_set_encode_img_size(
        aicore_sam3_options* opts, int img_size);
/** Original SAM affine input canvas height, before padding to 1024 square.
 *  Default 684 matches the standalone adapter; 682 matches YOLOv5-MobileSAM.
 *  The canvas width stays 1024. Applies only to original SAM models.
 *  Returns 0 on success, -1 for NULL options or heights outside [1, 1024]. */
AICORE_CAPI int aicore_sam3_options_set_original_sam_input_height(
        aicore_sam3_options* opts, int height);
/** SAM2 execution contract. Native preserves the existing resize and backend
 *  attention choices. X-AnyLabeling reuses the same model and graph with
 *  float Pillow bilinear resizing and F32 matrix operands/accumulation.
 *  CAMERA matches the original X-AnyLabeling camera predictor: OpenCV byte
 *  resizing, exact GELU, F32 convolution/attention and BF16 memory rounding. */
typedef enum {
    AICORE_SAM2_PROFILE_NATIVE = 0,
    AICORE_SAM2_PROFILE_XANYLABELING = 1,
    AICORE_SAM2_PROFILE_CAMERA = 2
} aicore_sam2_profile;
/** Select a SAM2 profile at context creation (default NATIVE).
 *  Returns 0 on success, -1 for NULL options or an unknown profile. */
AICORE_CAPI int aicore_sam3_options_set_sam2_profile(aicore_sam3_options* opts,
                                                     int profile);
/** Text-detection score threshold (default 0.5). */
AICORE_CAPI void aicore_sam3_options_set_score_threshold(
        aicore_sam3_options* opts, float score_threshold);
/** Text-detection NMS IoU threshold (default 0.1). */
AICORE_CAPI void aicore_sam3_options_set_nms_threshold(
        aicore_sam3_options* opts, float nms_threshold);
/** Video tracker association IoU threshold (default 0.1). */
AICORE_CAPI void aicore_sam3_options_set_assoc_iou_threshold(
        aicore_sam3_options* opts, float iou_threshold);
/** Video tracker hotstart delay in frames (default 15). */
AICORE_CAPI void aicore_sam3_options_set_hotstart_delay(
        aicore_sam3_options* opts, int frames);
/** Video tracker max keep-alive for lost instances (default 30). */
AICORE_CAPI void aicore_sam3_options_set_max_keep_alive(
        aicore_sam3_options* opts, int frames);
/** Video tracker recondition interval (default 16). */
AICORE_CAPI void aicore_sam3_options_set_recondition_every(
        aicore_sam3_options* opts, int frames);
/** Video tracker hole-fill area threshold (default 16). */
AICORE_CAPI void aicore_sam3_options_set_fill_hole_area(
        aicore_sam3_options* opts, int area);

/** Load a SAM3 GGUF (sam3 / sam3-visual / sam2 / sam2.1 / sam-hq / sam family;
 * the model type is detected from GGUF metadata). Returns NULL on failure;
 * inspect aicore_sam3_last_error() for the reason. */
AICORE_CAPI aicore_sam3_ctx* aicore_sam3_load_opts(
        const char* gguf_path, const aicore_sam3_options* opts);
/** Releases a context returned by aicore_sam3_load_opts; safe on NULL. */
AICORE_CAPI void aicore_sam3_free(aicore_sam3_ctx* ctx);
/** Returns 1 only when the context owns a successfully loaded model. */
AICORE_CAPI int aicore_sam3_is_ready(const aicore_sam3_ctx* ctx);
/** Returns the last error message of the context (empty when none). */
AICORE_CAPI const char* aicore_sam3_last_error(const aicore_sam3_ctx* ctx);
/** Returns the error from the most recent load attempt on the calling thread.
 *  This remains available when aicore_sam3_load_opts returns NULL. */
AICORE_CAPI const char* aicore_sam3_last_load_error(void);
/** Updates the score threshold used when subsequently creating a tracker.
 *  Returns 0 on success, -1 for a NULL context or a value outside [0, 1]. */
AICORE_CAPI int aicore_sam3_set_score_threshold(aicore_sam3_ctx* ctx,
                                                float score_threshold);
/** Releases any buffer returned by an aicore_sam3_* function (unified entry
 *  point). Safe on NULL. */
AICORE_CAPI void aicore_sam3_free_buffer(void* p);

/** Model introspection. */
/** Model family of the loaded model (see aicore_sam3_model_type). */
AICORE_CAPI int aicore_sam3_context_model_type(const aicore_sam3_ctx* ctx);
/** 1 when the model has no text/detector path (sam3-visual / sam2 / sam-hq). */
AICORE_CAPI int aicore_sam3_context_visual_only(const aicore_sam3_ctx* ctx);
/** Backend-RESOLVED name ("CUDA", "Vulkan", "Metal", "CPU"); owned by ctx. */
AICORE_CAPI const char* aicore_sam3_context_backend_name(
        const aicore_sam3_ctx* ctx);
/** Effective CPU thread count after the auto (<=0) resolution. */
AICORE_CAPI int aicore_sam3_context_threads(const aicore_sam3_ctx* ctx);
/** SAM2 execution profile selected at context creation; -1 for NULL. */
AICORE_CAPI int aicore_sam3_context_sam2_profile(const aicore_sam3_ctx* ctx);

/** Encode an image through the ViT backbone (+ FPN neck when \p pvs_only is
 *  0). Call once per image before aicore_sam3_segment_pcs / _pvs.
 *  \p rgb is a borrowed RGB24 view (row stride >= 3*width) valid during the
 *  call. Returns 0 on success, -1 on failure. */
AICORE_CAPI int aicore_sam3_encode_rgb(aicore_sam3_ctx* ctx,
                                       const uint8_t* rgb,
                                       int32_t width,
                                       int32_t height,
                                       size_t row_stride_bytes,
                                       int pvs_only);
/* Structured-memory twin of aicore_sam3_encode_rgb (F-01 batch A); the view
 * must be AICORE_IMAGE_RGB8, other formats reject via last_error. */
AICORE_CAPI int aicore_sam3_encode_image_view(aicore_sam3_ctx* ctx,
                                              const aicore_image_view* image,
                                              int pvs_only);
/** 1 when the context has a successfully encoded image. */
AICORE_CAPI int aicore_sam3_has_encoded_image(const aicore_sam3_ctx* ctx);

/** Geometry primitives (image pixel coordinates). */
typedef struct aicore_sam3_point {
    float x;
    float y;
} aicore_sam3_point;

typedef struct aicore_sam3_box {
    float x0; /**< top-left x */
    float y0; /**< top-left y */
    float x1; /**< bottom-right x */
    float y1; /**< bottom-right y */
} aicore_sam3_box;

/** GeCo exemplar counting uses the last successful image encode. Boxes use
 *  source-image pixels and must have positive area within the image. The
 *  result owns normalized raw candidates and source-pixel NMS outputs;
 *  no segmentation masks or text prompts are involved. NULL reports an error
 *  through last_error. A non-NULL result may contain zero boxes.
 *  Last pipeline timings cover this decoder call, excluding the cached encode.
 */
typedef struct aicore_sam3_count_result aicore_sam3_count_result;
AICORE_CAPI aicore_sam3_count_result* aicore_sam3_count_exemplars(
        aicore_sam3_ctx* ctx, const aicore_sam3_box* boxes, int n_boxes);
/** RGB8 stride-aware counting. Reuses features only for identical image
 *  dimensions and content. Common pipeline timings include a fresh encode;
 *  legacy preprocess_ms reports encode elapsed time (zero on a cache hit). */
AICORE_CAPI aicore_sam3_count_result* aicore_sam3_count_image_view(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_box* boxes,
        int n_boxes,
        const aicore_image_view* image);
AICORE_CAPI void aicore_sam3_count_result_free(
        aicore_sam3_count_result* result);
AICORE_CAPI int aicore_sam3_count_result_size(
        const aicore_sam3_count_result* result);
AICORE_CAPI int aicore_sam3_count_result_box(
        const aicore_sam3_count_result* result,
        int index,
        aicore_sam3_box* box,
        float* score);
/** Candidates retain decoder order, before relative threshold and NMS. */
AICORE_CAPI int aicore_sam3_count_candidate_size(
        const aicore_sam3_count_result* result);
AICORE_CAPI int aicore_sam3_count_candidate_box(
        const aicore_sam3_count_result* result,
        int index,
        aicore_sam3_box* normalized_box,
        float* score);
/** Release cached image features while retaining the loaded model. */
AICORE_CAPI int aicore_sam3_clear_image(aicore_sam3_ctx* ctx);

/** Non-owning view of a binary mask (0/255, 1 byte per pixel). */
typedef struct aicore_sam3_plane_view {
    const void* data;
    int32_t width;
    int32_t height;
    size_t row_stride_bytes;
} aicore_sam3_plane_view;

/** Text-prompt detection (PCS) prompt: text + optional exemplar boxes. */
typedef struct aicore_sam3_pcs_prompt {
    const char* text;                     /**< prompt, e.g. "cat" */
    const aicore_sam3_box* pos_exemplars; /**< NULL when none */
    int n_pos_exemplars;
    const aicore_sam3_box* neg_exemplars; /**< NULL when none */
    int n_neg_exemplars;
    float score_threshold; /**< <= 0 uses the context default */
    float nms_threshold;   /**< <= 0 uses the context default */
} aicore_sam3_pcs_prompt;

/** Point/box segmentation (PVS) prompt. */
typedef struct aicore_sam3_pvs_prompt {
    const aicore_sam3_point* pos_points; /**< NULL when none */
    int n_pos_points;
    const aicore_sam3_point* neg_points; /**< NULL when none */
    int n_neg_points;
    aicore_sam3_box box;
    int use_box;   /**< 1 = box prompt active */
    int multimask; /**< 1 = return all 3 candidates with their IoU scores */
} aicore_sam3_pvs_prompt;

/** Typed segmentation result (detections + masks). */
typedef struct aicore_sam3_seg_result aicore_sam3_seg_result;

/** SAM2 automatic point-grid mask generation. Initialize with
 *  aicore_sam3_amg_options_default(). Thresholds follow X-AnyLabeling's SAM2
 *  generator; min_region_area also supplies the UI contour-area cutoff. */
typedef struct aicore_sam3_amg_options {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t points_per_side;
    float pred_iou_threshold;
    float stability_threshold;
    float stability_offset;
    float box_nms_threshold;
    float mask_threshold;
    int32_t min_region_area;
} aicore_sam3_amg_options;

AICORE_CAPI void aicore_sam3_amg_options_default(
        aicore_sam3_amg_options* options);
/** Encode once, decode each grid point, then filter and deduplicate masks.
 *  The borrowed image must be RGB8. Grid points run serially to bound device
 *  memory. A bound runtime cancellation token aborts without partial results.
 *  NULL reports an error through last_error; an empty result is successful.
 *  Use the XANYLABELING profile for the corresponding official SAM2 workflow.
 *  Release the result with aicore_sam3_seg_result_free(). */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_generate_masks_image_view(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_amg_options* options,
        const aicore_image_view* image);

/** Run text-prompted segmentation on a borrowed RGB buffer. The image is
 *  encoded if needed (pvs_only=0 so the detector neck runs). Returns NULL on
 *  failure; inspect aicore_sam3_last_error() for the reason. The result is
 *  valid until aicore_sam3_seg_result_free(). */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_segment_pcs_rgb(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_pcs_prompt* prompt,
        const uint8_t* rgb,
        int32_t width,
        int32_t height,
        size_t row_stride_bytes);
/** Run point/box segmentation on a borrowed RGB buffer (encode with
 *  pvs_only=1 when the detector neck is not needed). */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_segment_pvs_rgb(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_pvs_prompt* prompt,
        const uint8_t* rgb,
        int32_t width,
        int32_t height,
        size_t row_stride_bytes);

/** Borrowed stride-aware RGB image views. The view is never modified. */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_segment_pcs_image_view(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_pcs_prompt* prompt,
        const aicore_image_view* image);
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_segment_pvs_image_view(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_pvs_prompt* prompt,
        const aicore_image_view* image);

/** Crop to the prompt box with fractional padding, translate all prompts,
 *  and restore every candidate mask and box to the original RGB8 image.
 *  Crop bounds truncate box coordinates and padding before clipping, matching
 *  X-AnyLabeling. Without a box this runs ordinary full-image segmentation.
 *  Padding must be finite and nonnegative; invalid/empty crops return NULL.
 *  The image and prompt remain borrowed and unchanged. */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_segment_pvs_crop_image_view(
        aicore_sam3_ctx* ctx,
        const aicore_sam3_pvs_prompt* prompt,
        const aicore_image_view* image,
        double padding_ratio);

/** Number of detections in the segment result. */
AICORE_CAPI int aicore_sam3_seg_det_count(const aicore_sam3_seg_result* res);
/** Detection box of the i-th detection (shallow copy). */
AICORE_CAPI aicore_sam3_box
aicore_sam3_seg_det_box_at(const aicore_sam3_seg_result* res, int index);
/** Detection score of the i-th detection. */
AICORE_CAPI float aicore_sam3_seg_det_score_at(
        const aicore_sam3_seg_result* res, int index);
/** IoU score of the i-th detection. */
AICORE_CAPI float aicore_sam3_seg_det_iou_at(const aicore_sam3_seg_result* res,
                                             int index);
/** Instance id of the i-th detection (-1 for one-shot image results). */
AICORE_CAPI int aicore_sam3_seg_det_instance_id_at(
        const aicore_sam3_seg_result* res, int index);
/** Mask of the i-th detection (borrowed; valid while res lives; 0/255 at
 *  original image resolution). */
AICORE_CAPI aicore_sam3_plane_view
aicore_sam3_seg_mask_at(const aicore_sam3_seg_result* res, int index);
/** Release a segment result. Safe on NULL. */
AICORE_CAPI void aicore_sam3_seg_result_free(aicore_sam3_seg_result* res);

/** ---- Video tracking ---- */

/** Create a tracker bound to the context's model. The tracker owns its own
 *  inference state (independent from the image-mode state). Returns NULL on
 *  failure. */
AICORE_CAPI aicore_sam3_tracker_ctx* aicore_sam3_tracker_create(
        aicore_sam3_ctx* ctx);
/** Returns the last tracker-specific error (empty when none). */
AICORE_CAPI const char* aicore_sam3_tracker_last_error(
        const aicore_sam3_tracker_ctx* tracker);
/** Set (or clear, with an empty string) the text prompt of a text-prompted
 *  tracker. Must be called before the first track_frame; the tracker
 *  re-reads it on every frame. No-op on visual-only trackers. */
AICORE_CAPI void aicore_sam3_tracker_set_text_prompt(
        aicore_sam3_tracker_ctx* tracker, const char* text);
/** Releases a tracker (safe on NULL). */
AICORE_CAPI void aicore_sam3_tracker_free(aicore_sam3_tracker_ctx* tracker);
/** Track a frame: encode, detect (text models) or propagate (visual-only),
 *  and update the memory bank. Returns NULL on failure. */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_track_frame(
        aicore_sam3_tracker_ctx* tracker,
        const uint8_t* rgb,
        int32_t width,
        int32_t height,
        size_t row_stride_bytes);
/** Visual-only propagation: encode + propagate all tracked instances
 *  (no detection step). Returns NULL on failure. */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_propagate_frame(
        aicore_sam3_tracker_ctx* tracker,
        const uint8_t* rgb,
        int32_t width,
        int32_t height,
        size_t row_stride_bytes);
/** Add a tracked instance from PVS prompts on the current frame. The frame
 *  must have been processed by track_frame/propagate_frame or encoded via
 *  aicore_sam3_encode_rgb. Returns the assigned instance id, or -1. */
AICORE_CAPI int aicore_sam3_tracker_add_instance(
        aicore_sam3_tracker_ctx* tracker, const aicore_sam3_pvs_prompt* prompt);
/** Run PVS on the tracker's currently-encoded frame *without* advancing the
 *  tracker state (upstream main_video.cpp re-runs sam3_segment_pvs right
 *  after add_instance to obtain the display mask). The frame must have been
 *  processed by aicore_sam3_track_frame / _propagate_frame first; returns
 *  NULL when the tracker has no encoded frame or the prompt is invalid.
 *  Release the result with aicore_sam3_seg_result_free. */
AICORE_CAPI aicore_sam3_seg_result* aicore_sam3_tracker_segment_pvs(
        aicore_sam3_tracker_ctx* tracker, const aicore_sam3_pvs_prompt* prompt);
/** Add a tracked instance from an existing binary mask (0/255 view) on the
 *  current frame. Returns the assigned instance id, or -1. */
AICORE_CAPI int aicore_sam3_tracker_add_instance_from_mask(
        aicore_sam3_tracker_ctx* tracker, const aicore_sam3_plane_view* mask);
/** Refine a tracked instance with interactive points. Returns 0 on success,
 *  -1 on failure. */
AICORE_CAPI int aicore_sam3_refine_instance(aicore_sam3_tracker_ctx* tracker,
                                            int instance_id,
                                            const aicore_sam3_point* pos_points,
                                            int n_pos_points,
                                            const aicore_sam3_point* neg_points,
                                            int n_neg_points);
/** Current frame index of the tracker. */
AICORE_CAPI int aicore_sam3_tracker_frame_index(
        const aicore_sam3_tracker_ctx* tracker);
/** Reset the tracker, clearing all instances and memory. */
AICORE_CAPI void aicore_sam3_tracker_reset(aicore_sam3_tracker_ctx* tracker);

/** ---- Timings ---- */

/** Per-stage wall-clock timings of the most recent inference, in
 *  milliseconds. preprocess covers the letterbox/CHW conversion, inference
 *  covers the ggml graph compute, postprocess covers mask/box extraction,
 *  e2e covers all of the above. All fields stay 0 until the first call. */
typedef struct aicore_sam3_timings {
    double preprocess_ms;
    double inference_ms;
    double postprocess_ms;
    double e2e_ms;
} aicore_sam3_timings;

/** Copy the most recent successful inference timings into out_timings.
 *  Returns 0 on success, -1 when ctx has never run an inference. */
AICORE_CAPI int aicore_sam3_last_timings(const aicore_sam3_ctx* ctx,
                                         aicore_sam3_timings* out_timings);
/** Common timing contract adapter for the most recent image inference. */
AICORE_CAPI int aicore_sam3_last_pipeline_timings(
        const aicore_sam3_ctx* ctx, aicore_pipeline_timings* out_timings);
/** Copy timings from the most recent tracker inference. */
AICORE_CAPI int aicore_sam3_tracker_last_timings(
        const aicore_sam3_tracker_ctx* tracker,
        aicore_sam3_timings* out_timings);
/** Common timing contract adapter for the most recent tracker inference. */
AICORE_CAPI int aicore_sam3_tracker_last_pipeline_timings(
        const aicore_sam3_tracker_ctx* tracker,
        aicore_pipeline_timings* out_timings);

/** ---- Model catalog (published assets and local conversion presets) ---- */

typedef struct aicore_sam3_model_entry {
    const char* filename;     /**< e.g. "sam3-f16.gguf" */
    const char* download_url; /**< full URL, or NULL for local conversion */
    const char* display_name; /**< human-readable */
    const char* quant_note;   /**< quantization description */
    const char*
            model_family; /**< sam3, sam3-visual, sam2.1, sam2, sam-hq, sam */
    int64_t size_bytes;   /**< exact asset size */
    int visual_only;      /**< 1 = no text prompt support */
} aicore_sam3_model_entry;

/** Number of catalog entries. */
AICORE_CAPI int aicore_sam3_model_count(void);
/** Returns the catalog entry at `index` (NULL when out of range). Returned
 *  pointers are stable for the process lifetime. */
AICORE_CAPI const aicore_sam3_model_entry* aicore_sam3_model_at(int index);
/** Returns the catalog entry whose filename matches (NULL when not
 *  found). */
AICORE_CAPI const aicore_sam3_model_entry* aicore_sam3_model_by_filename(
        const char* filename);
/** Returns the base URL of the published model release. */
AICORE_CAPI const char* aicore_sam3_model_download_base(void);

/** Returns the local model cache directory
 *  ({CLOUDVIEWER_DATA_ROOT|~}/cloudViewer_data/extract/sam3_models).
 *  Caller frees with aicore_sam3_free_buffer. */
AICORE_CAPI char* aicore_sam3_model_cache_dir(void);

/** ---- Process-wide helpers ---- */

/** ---- Benchmark ---- */

/**
 * Run repeated PVS (encode + point/box segment) benchmarks against a fake
 * RGB frame of the given size, returning average wall-clock timings.
 *
 * \p n_warmup and \p n_iter control the number of warm-up and timed
 * iterations respectively (both >= 1).  The frame is filled with a fixed
 * gray pixel value and each iteration segments a point prompt at the image
 * center, so results are consistent and do not depend on image content.
 *
 * Returns 0 on success, -1 if the context has no loaded model.  On success
 * \p out_avg receives the per-iteration averages.
 */
AICORE_CAPI int aicore_sam3_benchmark(aicore_sam3_ctx* ctx,
                                      int32_t img_width,
                                      int32_t img_height,
                                      int n_warmup,
                                      int n_iter,
                                      aicore_sam3_timings* out_avg);

/** ---- Profile ---- */

/** Entry kind of aicore_sam3_profile_encoder output. */
enum aicore_sam3_profile_kind {
    AICORE_SAM3_PROFILE_PREFIX =
            0, /**< ViT prefix sub-stage (patch embed ... ln_pre) */
    AICORE_SAM3_PROFILE_BLOCK = 1, /**< ViT block sub-stage (norm1 ... mlp) */
};

/** One measured stage of the ViT encoder. */
typedef struct aicore_sam3_profile_entry {
    int kind;  /**< aicore_sam3_profile_kind */
    int index; /**< prefix: sam3_vit_prefix_stage value; block: block index */
    int stage; /**< block: sam3_vit_block_stage value; prefix: same as index */
    double avg_ms; /**< average wall-clock time over n_iter timed runs */
} aicore_sam3_profile_entry;

/**
 * Profile the ViT image encoder stage by stage (the same sub-graphs the
 * upstream sam3-ggml profile tool measures): each prefix sub-stage and each
 * ViT block sub-stage is run as its own ggml graph and timed.  Stages whose
 * backend does not support the sub-graph are skipped (they simply do not
 * appear in the output).
 *
 * \p n_warmup and \p n_iter control warm-up and timed iterations (both >= 1).
 * \p out_entries receives up to \p max_entries stage timings; \p n_entries_out
 * is set to the number written (NULL allowed for both when only probing).
 *
 * Returns 0 on success, -1 if the context has no loaded model.
 */
AICORE_CAPI int aicore_sam3_profile_encoder(
        aicore_sam3_ctx* ctx,
        int n_warmup,
        int n_iter,
        aicore_sam3_profile_entry* out_entries,
        int max_entries,
        int* n_entries_out);

/** ---- Quantize ---- */

/**
 * Quantize a SAM3 / SAM2 GGUF from F32/F16 to q4_0 / q4_1 / q8_0.
 *
 * Only matmul (2D) weights whose leading dimension is block-aligned and whose
 * name is not an embedding / bias / norm parameter are quantized — the same
 * rule set the upstream sam3-ggml quantize tool applies. SAM2 Q8 retains the
 * high-resolution Hiera stages and prompt decoder in their source floating
 * type; regenerate from F32/F16, since quantized weights cannot recover lost
 * precision. Metadata (arch, hparams, tokenizer) is copied and the quantization
 * policy and `sam3.ftype` KV are updated so the output loads
 * identically through aicore_sam3_load_opts.
 *
 * Supported types: "q4_0", "q4_1", "q8_0".
 * Returns 0 on success, -1 on failure.
 */
AICORE_CAPI int aicore_sam3_quantize_gguf(const char* input_gguf,
                                          const char* output_gguf,
                                          const char* type_name);

/** Warms up the backend for `device`; returns 0 on success. */
AICORE_CAPI int aicore_sam3_warmup_backend(const char* device);
/** Releases process-wide SAM3 backend resources (idempotent). */
AICORE_CAPI void aicore_sam3_shutdown(void);

#ifdef __cplusplus
}
#endif
