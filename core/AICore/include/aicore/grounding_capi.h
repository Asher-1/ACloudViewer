// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "aicore/export.h"
#include "aicore/image_view.h"
#include "aicore/pipeline_timing.h"
#include "aicore/sam3_capi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AICORE_GROUNDING_ABI_VERSION 1u
typedef struct aicore_grounding_ctx aicore_grounding_ctx;

typedef struct aicore_grounding_options {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* model_path;
    const char* device;
    int32_t threads;
} aicore_grounding_options;

/** Borrowed source-image rectangle, with positive area. */
typedef struct aicore_grounding_rect {
    float x1, y1, x2, y2;
} aicore_grounding_rect;

/** Image, UTF-8 strings and exemplar storage are borrowed for infer_image.
 * GroundingDINO requires text and accepts no visual exemplars or keywords.
 * OpenVision permits empty text with exemplars; keywords use the upstream
 * comma-separated word filter and require every selected token to pass. */
typedef struct aicore_grounding_request {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* text;
    const char* keywords;
    float box_threshold;  /**< finite, 0..1 */
    float text_threshold; /**< GroundingDINO phrase selection, finite, 0..1 */
    const aicore_grounding_rect* exemplars;
    size_t exemplar_count;
} aicore_grounding_request;

typedef enum aicore_grounding_proposal_mode {
    AICORE_GROUNDING_PROPOSAL_COARSE = 0,
    AICORE_GROUNDING_PROPOSAL_FINE = 1
} aicore_grounding_proposal_mode;

/** UPN learned prompts require neither text nor visual exemplars. Thresholds
 * describe their actual operations; the frozen UPN YAML interchanges their
 * names when initializing score and NMS thresholds. */
typedef struct aicore_grounding_proposal_request {
    uint32_t struct_size;
    uint32_t abi_version;
    aicore_grounding_proposal_mode mode;
    float score_threshold; /**< finite, 0..1; inclusive */
    float iou_threshold;   /**< finite, 0..1; zero disables NMS */
} aicore_grounding_proposal_request;

typedef struct aicore_grounding_detection {
    const char* label; /**< OpenVision boxes use AUTOLABEL_OBJECT. */
    float score;
    aicore_grounding_rect box; /**< upstream integer source-image pixels */
} aicore_grounding_detection;

/** Independent owned result; remains valid after context destruction.
 * Raw boxes use normalized cxcywh. Raw logits are query-major with the
 * actual conditioned token count, without the source's -inf padding to 256.
 * Raw query ordering may change when nearly equal proposal scores reorder.
 */
typedef struct aicore_grounding_result {
    uint32_t struct_size;
    uint32_t abi_version;
    const aicore_grounding_detection* detections;
    size_t detection_count;
    const int32_t* token_ids;
    size_t token_count;
    const float* boxes_cxcywh;
    const float* token_logits;
    size_t query_count;
    aicore_pipeline_timings timings;
    void* private_owner;
} aicore_grounding_result;

/** Empty text/exemplars select direct SAM prompting. Otherwise each retained
 * detector box prompts SAM and point_prompt is ignored. All storage is
 * borrowed. OpenVision requires a SAM2 context with the floating-point resize
 * profile. */
typedef struct aicore_grounding_segment_request {
    uint32_t struct_size;
    uint32_t abi_version;
    aicore_grounding_request detection;
    aicore_sam3_pvs_prompt point_prompt;
    /** Direct prompting only: crop to the box plus padding, translate all
     * prompts, and return a mask in the original image coordinates. A missing
     * box or detector prompting keeps the full image. Disabled by default. */
    int crop_to_box;
    double crop_padding_ratio; /**< Nonnegative; the upstream default is 0.2. */
} aicore_grounding_segment_request;

typedef struct aicore_grounding_segment {
    aicore_grounding_detection detection;
    float mask_score;
    aicore_sam3_plane_view mask;
} aicore_grounding_segment;

/** Independent owned masks/labels, valid after both contexts are destroyed.
 * Exactly the candidate with the highest predicted IoU is retained per prompt.
 * Detector query order is preserved; no contour or UI geometry is imposed. */
typedef struct aicore_grounding_segment_result {
    uint32_t struct_size;
    uint32_t abi_version;
    const aicore_grounding_segment* segments;
    size_t segment_count;
    aicore_pipeline_timings timings;
    void* private_owner;
} aicore_grounding_segment_result;

/** Task-owned converted models. Strings have process lifetime; download_url
 * is NULL until the exact converted artifact is published. */
typedef struct aicore_grounding_preset_entry {
    const char* filename;
    const char* family;
    const char* display_name;
    const char* quantization;
    const char* sha256;
    uint64_t size_bytes;
    float box_threshold;
    const char* download_url;
} aicore_grounding_preset_entry;

/** Composition recipes reference existing task catalogs; they do not duplicate
 * model URLs, digests or cache ownership. Strings have process lifetime. */
typedef struct aicore_grounding_pipeline_entry {
    const char* id;
    const char* display_name;
    const char* detector_filename;
    const char* segmenter_filename;
    const char* default_output_mode;
} aicore_grounding_pipeline_entry;

AICORE_CAPI aicore_grounding_options aicore_grounding_default_options(void);
AICORE_CAPI aicore_grounding_request aicore_grounding_default_request(void);
AICORE_CAPI aicore_grounding_proposal_request
aicore_grounding_default_proposal_request(void);
/** Returns an unready context with last_error on load failure; NULL only on
 * context allocation failure. Calls on one context must be serialized. */
AICORE_CAPI aicore_grounding_ctx* aicore_grounding_create(
        const aicore_grounding_options* options);
AICORE_CAPI void aicore_grounding_free(aicore_grounding_ctx* ctx);
AICORE_CAPI int aicore_grounding_ready(const aicore_grounding_ctx* ctx);
AICORE_CAPI const char* aicore_grounding_last_error(
        const aicore_grounding_ctx* ctx);
AICORE_CAPI const char* aicore_grounding_context_device(
        const aicore_grounding_ctx* ctx);
AICORE_CAPI const char* aicore_grounding_context_family(
        const aicore_grounding_ctx* ctx);
/** Returns 0 on success, 1 on cooperative cancellation, -1 on error. Output
 * is NULL on failure. No inference state is shared between task contexts. */
AICORE_CAPI int aicore_grounding_infer_image(
        aicore_grounding_ctx* ctx,
        const aicore_image_view* image,
        const aicore_grounding_request* request,
        aicore_grounding_result** output);
AICORE_CAPI void aicore_grounding_result_free(aicore_grounding_result* result);
/** UPN only. Returns the same owned result with OBJECT labels, integer boxes
 * and scores rounded to two decimals. token_ids is NULL and token_count is
 * zero; token_logits contains one learned-prompt logit per raw query. Return,
 * cancellation and ownership contracts match infer_image. */
AICORE_CAPI int aicore_grounding_propose_image(
        aicore_grounding_ctx* ctx,
        const aicore_image_view* image,
        const aicore_grounding_proposal_request* request,
        aicore_grounding_result** output);
/** Both contexts are borrowed and must be serialized by the caller. Returns
 * 0 on success, 1 on cancellation, -1 on error, with NULL output on failure.
 * The composed timing excludes context loading and includes every task call. */
AICORE_CAPI int aicore_grounding_segment_image(
        aicore_grounding_ctx* ctx,
        aicore_sam3_ctx* segmenter,
        const aicore_image_view* image,
        const aicore_grounding_segment_request* request,
        aicore_grounding_segment_result** output);
AICORE_CAPI void aicore_grounding_segment_result_free(
        aicore_grounding_segment_result* result);
AICORE_CAPI int aicore_grounding_last_pipeline_timings(
        const aicore_grounding_ctx* ctx, aicore_pipeline_timings* output);
AICORE_CAPI int aicore_grounding_preset_count(void);
AICORE_CAPI const aicore_grounding_preset_entry* aicore_grounding_preset_at(
        int index);
AICORE_CAPI int aicore_grounding_pipeline_count(void);
AICORE_CAPI const aicore_grounding_pipeline_entry* aicore_grounding_pipeline_at(
        int index);
AICORE_CAPI const aicore_grounding_pipeline_entry*
aicore_grounding_pipeline_by_id(const char* id);
/** Owned shared extract/grounding_models path; no directory creation. */
AICORE_CAPI char* aicore_grounding_model_cache_dir(void);
AICORE_CAPI void aicore_grounding_free_buffer(char* buffer);
/** Delegates to the common runtime; live contexts remain valid. */
AICORE_CAPI void aicore_grounding_shutdown(void);

#ifdef __cplusplus
}
#endif
