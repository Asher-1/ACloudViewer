// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE object detection C API (first-party ggml port of the X-AnyLabeling
// D-FINE service: D-FINE-S on COCO-80, 640x640, NMS-free).
//
// The engine lives in core/AICore/src/tasks/dfine/ and is accelerated by ggml
// with the AICore runtime backends (CPU / CUDA / Vulkan / Metal). The model is
// loaded from an AICore GGUF container produced by
// core/AICore/tools/convert_dfine_onnx_gguf.py; ACloudViewer never links ONNX
// Runtime.
//
// Contract mirrored from the upstream dfine.py service:
//   - preprocess: aspect-preserving bilinear resize, centred paste on a black
//     640x640 canvas, pixels scaled by 1/255 without mean/std;
//   - postprocess: score threshold only (the model has no NMS stage); boxes
//     are mapped back to original-image pixels with the centred pad and the
//     resize ratio, and clipped to the image.
// dfine_seg.py instead stretches to 640x640, applies class-aware NMS, and
// returns binary instance masks at the original image size. RT-DETRv2 reuses
// this executor with OpenCV linear RGB stretch, original target width/height,
// strict confidence filtering and unpadded source-coordinate boxes. The GGUF
// owns that task distinction; callers query context_has_segmentation.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "aicore/export.h"
#include "aicore/image_view.h"
#include "aicore/model_catalog_capi.h"
#include "aicore/pipeline_timing.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Returns the ABI version of the D-FINE C API (bump on breaking ABI
 *  changes). */
AICORE_CAPI int aicore_dfine_abi_version(void);

typedef struct aicore_dfine_ctx aicore_dfine_ctx;
typedef struct aicore_dfine_options aicore_dfine_options;

/** Creates a default options struct (device "auto", threads 0 = backend
 *  default, no class filter). Release with aicore_dfine_options_free. */
AICORE_CAPI aicore_dfine_options* aicore_dfine_options_new(void);
/** Releases an options struct created by aicore_dfine_options_new. */
AICORE_CAPI void aicore_dfine_options_free(aicore_dfine_options* opts);
/** Selects the inference device: NULL or "auto", "cpu", "gpu", "vulkan"
 *  (optionally ":N"), "cuda" (Linux/Windows), "metal" (macOS). */
AICORE_CAPI void aicore_dfine_options_set_device(aicore_dfine_options* opts,
                                                 const char* device);
/** CPU thread count; <= 0 picks the backend default. */
AICORE_CAPI void aicore_dfine_options_set_threads(aicore_dfine_options* opts,
                                                  int n_threads);
/** Set the class allowlist for detection. Only detections whose class_id is
 *  in \p class_ids survive post-processing; NULL / n=0 means "detect all
 *  classes" (the default). The array is copied. */
AICORE_CAPI void aicore_dfine_options_set_class_filter(
        aicore_dfine_options* opts, const uint32_t* class_ids, size_t n);

/** Update a loaded context's class allowlist before post-processing/NMS.
 * The array is copied; n=0 restores all classes. Returns -1 for an invalid
 * context, a missing nonempty array, or an out-of-range class id.
 * Call between inference calls on the context's owning thread. */
AICORE_CAPI int aicore_dfine_set_class_filter(aicore_dfine_ctx* ctx,
                                              const uint32_t* class_ids,
                                              size_t n);

/** Load a D-FINE GGUF produced by convert_dfine_onnx_gguf.py. The
 *  returned context is valid even when the model could not be loaded: then
 *  aicore_dfine_is_ready() returns 0 and aicore_dfine_last_error() carries the
 *  reason. Returns NULL only when the context itself cannot be allocated. */
AICORE_CAPI aicore_dfine_ctx* aicore_dfine_load_opts(
        const char* gguf_path, const aicore_dfine_options* opts);
/** Releases a context returned by aicore_dfine_load_opts; safe on NULL. */
AICORE_CAPI void aicore_dfine_free(aicore_dfine_ctx* ctx);
/** Returns 1 only when the context owns a successfully loaded model. */
AICORE_CAPI int aicore_dfine_is_ready(const aicore_dfine_ctx* ctx);
/** Returns the last error message of the context (empty when none). */
AICORE_CAPI const char* aicore_dfine_last_error(const aicore_dfine_ctx* ctx);

/** Releases any buffer returned by an aicore_dfine_* function. Safe on NULL. */
AICORE_CAPI void aicore_dfine_free_buffer(void* p);

/** Run detection on a borrowed, stride-aware decoded image (RGB/RGBA/GRAY/
 *  BGR/BGRA). \p threshold <= 0 selects the model's configured confidence
 *  threshold; \p top_k = 0 keeps every detection above the threshold.
 *  Results stay owned by the context until the next detect call and are read
 *  with aicore_dfine_detection_at. Returns 0 on success, non-zero on failure
 *  (see aicore_dfine_last_error). */
AICORE_CAPI int aicore_dfine_detect_image(aicore_dfine_ctx* ctx,
                                          const aicore_image_view* image,
                                          float threshold,
                                          uint32_t top_k);

/** Detection record of the most recent detect call, in original-image pixel
 *  coordinates (xyxy). The returned class_name pointer remains valid until
 *  the context is freed. */
typedef struct aicore_dfine_detection {
    uint32_t class_id;
    const char* class_name;
    float score;
    float x1, y1, x2, y2;
} aicore_dfine_detection;

/** Number of detections from the most recent detect call; -1 on invalid ctx. */
AICORE_CAPI int aicore_dfine_detection_count(const aicore_dfine_ctx* ctx);
/** Copies detection \p index into \p out. Returns 0 on success, -1 when \p
 *  index is out of range or an argument is NULL. */
AICORE_CAPI int aicore_dfine_detection_at(const aicore_dfine_ctx* ctx,
                                          int index,
                                          aicore_dfine_detection* out);
/** Returns 1 for a loaded segmentation model, 0 otherwise. */
AICORE_CAPI int aicore_dfine_context_has_segmentation(
        const aicore_dfine_ctx* ctx);
/** Returns 1 for a loaded oriented-box model, 0 otherwise. Its ordinary
 * detection record contains the enclosing axis-aligned rectangle. */
AICORE_CAPI int aicore_dfine_context_has_oriented_boxes(
        const aicore_dfine_ctx* ctx);
/** Oriented geometry in original-image pixels. The angle is in radians,
 * with the same image-coordinate convention as the exported model. */
typedef struct aicore_dfine_oriented_box {
    float cx, cy, width, height, angle_radians;
} aicore_dfine_oriented_box;
/** Copies oriented geometry for detection index. Returns 0 on success,
 * -1 for a non-oriented context, invalid index or NULL argument. */
AICORE_CAPI int aicore_dfine_detection_oriented_box(
        const aicore_dfine_ctx* ctx, int index, aicore_dfine_oriented_box* out);
/** Sets segmentation NMS IoU in (0, 1]; <= 0 restores the GGUF default.
 * Returns 0 on success, -1 on invalid arguments. */
AICORE_CAPI int aicore_dfine_set_iou_threshold(aicore_dfine_ctx* ctx,
                                               float iou);
/** Copies the binary mask (0/255, original-image resolution) for detection
 * index. With buf=NULL and buf_size=0, returns the required byte count.
 * Returns 0 for a detection-only model and -1 for invalid arguments or an
 * undersized buffer. Width/height may be NULL. Storage remains context-owned
 * until the next inference; the caller owns the copied bytes. */
AICORE_CAPI int aicore_dfine_detection_mask(const aicore_dfine_ctx* ctx,
                                            int index,
                                            unsigned char* buf,
                                            int buf_size,
                                            int32_t* width,
                                            int32_t* height);
/** Stage timings of the most recent detect call (preprocess / inference /
 *  postprocess; valid_fields reports only the stages that ran). Returns 0 on
 *  success, -1 on invalid arguments. */
AICORE_CAPI int aicore_dfine_last_pipeline_timings(
        const aicore_dfine_ctx* ctx, aicore_pipeline_timings* out);

/** Model introspection. */
/** Visit dfine.class_names at a UTF-8 GGUF path without loading weights or a
 * backend. Returns the stored slot count, or -1 for invalid arguments,
 * unreadable metadata or a missing/non-string-array vocabulary. No callbacks
 * occur on metadata failure. All header storage is released before return. */
AICORE_CAPI int aicore_dfine_model_class_names(
        const char* path, aicore_model_class_name_fn receive, void* user);
/** GGUF-declared model variant (e.g. "dfine_s_obj2coco"). */
AICORE_CAPI const char* aicore_dfine_context_variant(
        const aicore_dfine_ctx* ctx);
/** Model input resolution (square, from GGUF metadata; 640 for D-FINE). */
AICORE_CAPI uint32_t
aicore_dfine_context_image_size(const aicore_dfine_ctx* ctx);
/** Number of classes the model was trained on. */
AICORE_CAPI uint32_t
aicore_dfine_context_num_classes(const aicore_dfine_ctx* ctx);
/** Class names of the loaded model, indexed by class_id (read-only, owned by
 *  ctx). Returns NULL when no model is loaded; \p out_count receives the
 *  class count (0 on NULL ctx). */
AICORE_CAPI const char* const* aicore_dfine_context_class_names(
        aicore_dfine_ctx* ctx, uint32_t* out_count);
/** Backend-RESOLVED device name ("CUDA0", "Vulkan0", "cpu", ...). */
AICORE_CAPI const char* aicore_dfine_context_device(aicore_dfine_ctx* ctx);
/** Effective CPU thread count after the auto (<=0) resolution. */
AICORE_CAPI int aicore_dfine_context_threads(aicore_dfine_ctx* ctx);

/** Warms up the backend for `device`; returns 0 on success. */
AICORE_CAPI int aicore_dfine_warmup_backend(const char* device);
/** Releases process-wide D-FINE backend resources through the common runtime
 *  shutdown; never destroys live contexts (idempotent). */
AICORE_CAPI void aicore_dfine_shutdown(void);
/** Returns the local model cache directory. Caller frees with
 *  aicore_dfine_free_buffer. */
AICORE_CAPI char* aicore_dfine_model_cache_dir(void);

/** Published GGUF catalog. The download URL is the X-AnyLabeling release asset
 *  of the pinned ONNX source; the GGUF is produced by the first-party
 *  converter and published by ACloudViewer (see the task README). */
typedef struct aicore_dfine_model_entry {
    const char* filename;
    const char* download_url;
    const char* display_name;
    const char* quant_note;
    const char* license_note;
    // Suggested annotation threshold; appended to this read-only catalog.
    float confidence_threshold;
    int segmentation_capable;
} aicore_dfine_model_entry;

/** Number of published catalog entries. */
AICORE_CAPI int aicore_dfine_model_count(void);
/** Returns the catalog entry at `index` (NULL when out of range). */
AICORE_CAPI const aicore_dfine_model_entry* aicore_dfine_model_at(int index);
/** Index of the entry the catalog declares as its default. */
AICORE_CAPI int aicore_dfine_model_default_index(void);
/** Returns the catalog entry whose filename matches (NULL when not found). */
AICORE_CAPI const aicore_dfine_model_entry* aicore_dfine_model_by_filename(
        const char* filename);
/** Whether the catalog model returns oriented boxes (0 for unknown names). */
AICORE_CAPI int aicore_dfine_model_has_oriented_boxes(const char* filename);
/** Returns the base URL of the published model release. */
AICORE_CAPI const char* aicore_dfine_model_download_base(void);

#ifdef __cplusplus
}
#endif
