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

#ifdef __cplusplus
extern "C" {
#endif

#define AICORE_VISION_LANGUAGE_ABI_VERSION 1u
typedef struct aicore_vision_language_ctx aicore_vision_language_ctx;

typedef enum aicore_vision_language_input_kind {
    AICORE_VISION_LANGUAGE_IMAGE = 0,
    AICORE_VISION_LANGUAGE_TEXT = 1,
    AICORE_VISION_LANGUAGE_REGION = 2
} aicore_vision_language_input_kind;

typedef enum aicore_vision_language_output_kind {
    AICORE_VISION_LANGUAGE_REGIONS = 0,
    AICORE_VISION_LANGUAGE_DESCRIPTION = 1,
    AICORE_VISION_LANGUAGE_REGION_LABEL = 2,
    AICORE_VISION_LANGUAGE_REGION_DESCRIPTION = 3
} aicore_vision_language_output_kind;

/** Upstream UI tasks. Strings are process-lifetime borrows. This catalog owns
 * task identities and required conditioning; it performs no model loading. */
typedef struct aicore_vision_language_task_entry {
    const char* id;
    const char* token;
    const char* display_name;
    uint32_t input_kind;
    uint32_t output_kind;
} aicore_vision_language_task_entry;

/** Task-owned converted models. SHA-256 and size identify the converted GGUF;
 * download_url is NULL until the exact artifact is published. */
typedef struct aicore_vision_language_preset_entry {
    const char* filename;
    const char* display_name;
    const char* quantization;
    const char* sha256;
    uint64_t size_bytes;
    const char* download_url;
} aicore_vision_language_preset_entry;

AICORE_CAPI int aicore_vision_language_task_count(void);
AICORE_CAPI const aicore_vision_language_task_entry*
aicore_vision_language_task_at(int index);
AICORE_CAPI const aicore_vision_language_task_entry*
aicore_vision_language_task_by_id(const char* id);
AICORE_CAPI int aicore_vision_language_preset_count(void);
AICORE_CAPI const aicore_vision_language_preset_entry*
aicore_vision_language_preset_at(int index);
/** Shared extract/florence2_models path; owned buffer, no directory creation.
 */
AICORE_CAPI char* aicore_vision_language_model_cache_dir(void);
AICORE_CAPI void aicore_vision_language_free_buffer(char* buffer);

/** Florence preserves the official F32 activation computation. F16 GGUF is
 * a storage format; weights are expanded once to F32 on the selected device.
 * F16 storage therefore does not imply half-size resident weights. */
typedef struct aicore_vision_language_options {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* model_path;
    const char* device;
    int32_t threads;
} aicore_vision_language_options;

/** Strings and image storage are borrowed only through infer_image. Region
 * coordinates use source-image pixels; the task owns their quantization. */
typedef struct aicore_vision_language_request {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* task;       /**< e.g. <CAPTION>, <OD>, <OCR_WITH_REGION>. */
    const char* text_input; /**< optional text/region conditioning */
    int32_t max_new_tokens; /**< 1..1024; default 1024 */
    int32_t num_beams;      /**< 1..16; default 3, deterministic search */
    int32_t has_region;
    float region[4]; /**< xmin, ymin, xmax, ymax when has_region is nonzero */
} aicore_vision_language_request;

typedef enum aicore_vision_language_geometry {
    AICORE_VISION_LANGUAGE_BOX = 1,     /**< two opposite corners */
    AICORE_VISION_LANGUAGE_POLYGON = 2, /**< unclosed vertex sequence */
    AICORE_VISION_LANGUAGE_QUAD = 3     /**< four OCR corners */
} aicore_vision_language_geometry;

typedef struct aicore_vision_language_point {
    float x;
    float y;
} aicore_vision_language_point;

typedef struct aicore_vision_language_region {
    uint32_t geometry;
    uint32_t group_index; /**< polygon components retain their instance */
    const char* label;    /**< UTF-8 label or OCR transcription */
    const aicore_vision_language_point* points;
    size_t point_count;
} aicore_vision_language_region;

/** Independently owned result, valid after the context is freed. Release
 * exactly once with result_free. Text is the processor's pure-text result;
 * structured tasks return regions and an empty text. Raw generation retains
 * special tokens for reproducible exports. */
typedef struct aicore_vision_language_result {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* text;
    const char* raw_text;
    const aicore_vision_language_region* regions;
    size_t region_count;
    const int32_t* token_ids;
    size_t token_count;
    aicore_pipeline_timings timings;
    void* private_owner;
} aicore_vision_language_result;

AICORE_CAPI aicore_vision_language_options
aicore_vision_language_default_options(void);
AICORE_CAPI aicore_vision_language_request
aicore_vision_language_default_request(void);
AICORE_CAPI aicore_vision_language_ctx* aicore_vision_language_create(
        const aicore_vision_language_options* options);
AICORE_CAPI void aicore_vision_language_free(aicore_vision_language_ctx* ctx);
AICORE_CAPI int aicore_vision_language_ready(
        const aicore_vision_language_ctx* ctx);
AICORE_CAPI const char* aicore_vision_language_last_error(
        const aicore_vision_language_ctx* ctx);
AICORE_CAPI const char* aicore_vision_language_context_device(
        const aicore_vision_language_ctx* ctx);
/** Calls on one context must be serialized. Returns 0 on success, 1 on
 * cooperative cancellation, -1 on error. Output is NULL on failure. */
AICORE_CAPI int aicore_vision_language_infer_image(
        aicore_vision_language_ctx* ctx,
        const aicore_image_view* image,
        const aicore_vision_language_request* request,
        aicore_vision_language_result** output);
AICORE_CAPI void aicore_vision_language_result_free(
        aicore_vision_language_result* result);
AICORE_CAPI int aicore_vision_language_last_pipeline_timings(
        const aicore_vision_language_ctx* ctx, aicore_pipeline_timings* output);
/** Delegates to the shared runtime; live contexts remain valid. */
AICORE_CAPI void aicore_vision_language_shutdown(void);

#ifdef __cplusplus
}
#endif
