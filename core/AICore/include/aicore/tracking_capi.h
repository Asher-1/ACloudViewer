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

#define AICORE_TRACKING_ABI_VERSION 1u

typedef struct aicore_tracking_ctx aicore_tracking_ctx;

/** Initialize using config_init before overriding fields. Strings are UTF-8.
 * Association and native GMC execute on the CPU. Detector/ReID inference is
 * external and may use any of its supported backends. No model is loaded. */
typedef struct aicore_tracking_config {
    uint32_t struct_size;
    uint32_t abi_version;
    char tracker_type[16];
    char gmc_method[24];
    char model[512];
    float track_high_thresh;
    float track_low_thresh;
    float new_track_thresh;
    int32_t track_buffer;
    float match_thresh;
    int32_t fuse_score;
    int32_t delta_t;
    float inertia;
    int32_t use_byte;
    float proximity_thresh;
    float appearance_thresh;
    int32_t with_reid;
    float alpha_fixed_emb;
    int32_t reset_velocity_offset_occ;
    int32_t reset_pos_offset_occ;
    float enlarge_bbox_occ;
    float dampen_motion_occ;
    int32_t active_occ_to_lost_thresh;
    float occ_cover_thresh;
    int32_t occ_reappear_window;
    float init_iou_suppress;
    float lost_match_thr;
    float penalty_p;
    float penalty_q;
    float reduce_step;
    float iou_weight;
    float reid_weight;
    float conf_weight;
    float angle_weight;
    float tai_thr;
    int32_t min_track_len;
} aicore_tracking_config;

/** Center coordinates in original pixels; angle=-10 means axis aligned.
 * score must be finite, widths/heights positive. idx joins masks/keypoints.
 */
typedef struct aicore_tracking_detection {
    float cx, cy, w, h, angle, score;
    int32_t class_id, idx;
} aicore_tracking_detection;

typedef struct aicore_tracking_box {
    aicore_tracking_detection detection;
    int32_t track_id;
} aicore_tracking_box;

/** Borrowed inputs, read synchronously. Counts may be zero (advance time).
 * embeddings, when supplied, have detection_count rows and embedding_dim
 * finite floats per row, separated by embedding_stride_bytes. Recoveries
 * carry no embeddings. image may be NULL; real image stride/format is honored.
 * Image dimensions and nonempty embedding dimensions remain constant until
 * reset. source_id and generation are echoed; they do not reset state
 * implicitly. */
typedef struct aicore_tracking_input {
    uint32_t struct_size;
    uint32_t abi_version;
    const aicore_tracking_detection* detections;
    size_t detection_count;
    const aicore_tracking_detection* recoveries;
    size_t recovery_count;
    const aicore_image_view* image;
    const float* embeddings;
    size_t embedding_dim;
    size_t embedding_stride_bytes;
    uint64_t source_id;
    uint64_t generation;
} aicore_tracking_input;

/** Owned result; free exactly once with result_free. Valid after reset/free.
 * Initialize to zero before update. Never reuse a result before freeing it. */
typedef struct aicore_tracking_result {
    aicore_tracking_box* boxes;
    size_t count;
    uint64_t source_id;
    uint64_t generation;
    aicore_pipeline_timings timings;
} aicore_tracking_result;

AICORE_CAPI int aicore_tracking_abi_version(void);
AICORE_CAPI int aicore_tracking_config_init(const char* tracker_type,
                                            aicore_tracking_config* config);
AICORE_CAPI int aicore_tracking_config_from_yaml(
        const char* path, aicore_tracking_config* config);
AICORE_CAPI aicore_tracking_ctx* aicore_tracking_create(
        const aicore_tracking_config* config);
AICORE_CAPI void aicore_tracking_free(aicore_tracking_ctx* ctx);
AICORE_CAPI int aicore_tracking_is_ready(const aicore_tracking_ctx* ctx);
AICORE_CAPI const char* aicore_tracking_last_error(
        const aicore_tracking_ctx* ctx);
/** 0 success, -1 invalid/error, -2 cancelled. Invalid inputs preserve state.
 * update/reset/free require caller serialization on each context. Independent
 * contexts may run concurrently. Allocation/algorithm failures reset state.
 * cancel alone is thread safe. update checks cancellation before computation
 * and before publishing its result. A cancelled update
 * publishes no result, resets all track/GMC state, and stays cancelled until
 * reset. The caller waits for update to return before freeing its context. */
AICORE_CAPI int aicore_tracking_update(aicore_tracking_ctx* ctx,
                                       const aicore_tracking_input* input,
                                       aicore_tracking_result* result);
AICORE_CAPI int aicore_tracking_reset(aicore_tracking_ctx* ctx);
AICORE_CAPI void aicore_tracking_cancel(aicore_tracking_ctx* ctx);
AICORE_CAPI void aicore_tracking_result_free(aicore_tracking_result* result);

#ifdef __cplusplus
}
#endif
