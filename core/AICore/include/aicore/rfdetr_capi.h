// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// RF-DETR object detection / segmentation C API (in-tree port of
// rf-detr.cpp: https://github.com/mudler/rf-detr.cpp).
//
// The engine lives in core/AICore/src/tasks/rfdetr/ and is accelerated by
// ggml with CPU / CUDA / Vulkan / Metal backends (device auto-pick follows
// the AICore runtime order, e.g. CUDA -> Vulkan -> CPU on Linux).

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

/** Returns the ABI version of the RF-DETR C API (bump on breaking ABI
 *  changes). */
AICORE_CAPI int aicore_rfdetr_abi_version(void);

typedef struct aicore_rfdetr_ctx aicore_rfdetr_ctx;
typedef struct aicore_rfdetr_options aicore_rfdetr_options;

/** Creates a default options struct (device "auto", threads 0 = backend
 *  default). Release with aicore_rfdetr_options_free. */
AICORE_CAPI aicore_rfdetr_options* aicore_rfdetr_options_new(void);
/** Releases an options struct created by aicore_rfdetr_options_new. */
AICORE_CAPI void aicore_rfdetr_options_free(aicore_rfdetr_options* opts);
/** Selects the inference device: NULL or "auto", "cpu", "gpu", "vulkan"
 *  (optionally ":N"), "cuda" (Linux/Windows). */
AICORE_CAPI void aicore_rfdetr_options_set_device(aicore_rfdetr_options* opts,
                                                  const char* device);
/** CPU thread count; <= 0 picks the backend default. */
AICORE_CAPI void aicore_rfdetr_options_set_threads(aicore_rfdetr_options* opts,
                                                   int n_threads);

/** Set the class allowlist (whitelist) for detection. Only detections whose
 *  class_id is in \p class_ids survive post-processing; NULL / n=0 means
 *  "detect all classes" (the default). The array is copied — the caller may
 *  free it after this call. Useful when a model was trained on many classes
 *  (e.g. COCO 80) but the user only cares about a subset. */
AICORE_CAPI void aicore_rfdetr_options_set_class_filter(
        aicore_rfdetr_options* opts, const uint32_t* class_ids, size_t n);

/** Load an RF-DETR GGUF (detection or segmentation variant). Returns NULL on
 *  failure; inspect aicore_rfdetr_last_error() for the reason. */
AICORE_CAPI aicore_rfdetr_ctx* aicore_rfdetr_load_opts(
        const char* gguf_path, const aicore_rfdetr_options* opts);
/** Releases a context returned by aicore_rfdetr_load_opts; safe on NULL. */
AICORE_CAPI void aicore_rfdetr_free(aicore_rfdetr_ctx* ctx);
/** Returns 1 only when the context owns a successfully loaded model. */
AICORE_CAPI int aicore_rfdetr_is_ready(const aicore_rfdetr_ctx* ctx);
/** Returns the last error message of the context (empty when none). */
AICORE_CAPI const char* aicore_rfdetr_last_error(const aicore_rfdetr_ctx* ctx);

/** Releases any buffer returned by an aicore_rfdetr_* function (string or
 *  float array; unified entry point). Safe on NULL. */
AICORE_CAPI void aicore_rfdetr_free_buffer(void* p);

/** Load an image file as tightly-packed RGB (HWC, 3 bytes/pixel). Caller frees
 *  \p out_rgb with aicore_rfdetr_free_buffer. */
AICORE_CAPI int aicore_rfdetr_load_path_rgb(const char* image_path,
                                            uint8_t** out_rgb,
                                            int32_t* out_width,
                                            int32_t* out_height);

/** Run detection. JSON output:
 *  {"model": "<variant>", "segmentation": 0|1,
 *   "image_size": N, "num_classes": N, "num_queries": N,
 *   "detections":[{"class_id":N,"class_name":"..","score":F,
 *                  "box":[x1,y1,x2,y2]}, ...]}
 *  Boxes are in original-image pixel coordinates. For segmentation models the
 *  per-detection binary mask can be fetched via aicore_rfdetr_detection_mask()
 *  (raw bytes, preferred) or aicore_rfdetr_detection_mask_png() after this
 *  call. */
AICORE_CAPI char* aicore_rfdetr_detect_path_json(aicore_rfdetr_ctx* ctx,
                                                 const char* image_path,
                                                 float threshold,
                                                 uint32_t top_k);
/** Same as aicore_rfdetr_detect_path_json but on a borrowed RGB buffer
 *  (HWC, 3 bytes/pixel). */
AICORE_CAPI char* aicore_rfdetr_detect_rgb_json(aicore_rfdetr_ctx* ctx,
                                                const uint8_t* rgb,
                                                int32_t width,
                                                int32_t height,
                                                float threshold,
                                                uint32_t top_k);
/** Typed hot-path detection. Populates the borrowed detection store without
 *  allocating a JSON envelope; read records with aicore_rfdetr_detection_at. */
AICORE_CAPI int aicore_rfdetr_detect_rgb(aicore_rfdetr_ctx* ctx,
                                         const uint8_t* rgb,
                                         int32_t width,
                                         int32_t height,
                                         float threshold,
                                         uint32_t top_k);
/** Stride-aware equivalent; accepts RGB/RGBA/GRAY/BGR/BGRA borrowed views. */
AICORE_CAPI int aicore_rfdetr_detect_image(aicore_rfdetr_ctx* ctx,
                                           const aicore_image_view* image,
                                           float threshold,
                                           uint32_t top_k);

/** Number of detections from the most recent detect call. Returns 0 when no
 *  detect has run or the model has no segmentation head; -1 on invalid ctx. */
AICORE_CAPI int aicore_rfdetr_detection_count(const aicore_rfdetr_ctx* ctx);
/** Borrowed detection record from the most recent detect call. The returned
 *  class_name pointer remains valid until the next detect or context free. */
typedef struct aicore_rfdetr_detection {
    uint32_t class_id;
    const char* class_name;
    float score;
    float x1, y1, x2, y2;
} aicore_rfdetr_detection;
AICORE_CAPI int aicore_rfdetr_detection_at(const aicore_rfdetr_ctx* ctx,
                                           int index,
                                           aicore_rfdetr_detection* out);
AICORE_CAPI int aicore_rfdetr_last_pipeline_timings(
        const aicore_rfdetr_ctx* ctx, aicore_pipeline_timings* out);

/** Raw thresholded binary mask (0/255, row-major) of detection \p index, at
 *  the dimensions returned by out_width/out_height. Legacy models keep head
 *  resolution; X-AnyLabeling exports resize float logits to the original
 *  image before thresholding, matching their source adapter. Two-call sizing:
 *  pass NULL/0 to get the required byte length (>=1), then pass a buffer of
 *  that size. \p out_width / \p out_height receive the mask dimensions and
 *  may be NULL. Returns the required size, 0 when the model has no
 *  segmentation head or the detection has no mask, and -1 on invalid args. */
AICORE_CAPI int aicore_rfdetr_detection_mask(aicore_rfdetr_ctx* ctx,
                                             int index,
                                             unsigned char* buf,
                                             int buf_size,
                                             int32_t* out_width,
                                             int32_t* out_height);

/** PNG-encoded binary mask (0=background, 255=foreground) of detection
 *  \p index (same geometry as
 *  aicore_rfdetr_detection_mask; the PNG form is encoded on demand for
 *  metadata/export callers — the hot video path should use the raw API).
 *  Two-call sizing: pass NULL/0 to get the required byte length (>=1), then
 *  pass a buffer of that size. Returns the required size, 0 when the model
 *  has no segmentation head or the detection has no mask, and -1 on invalid
 *  arguments. */
AICORE_CAPI int aicore_rfdetr_detection_mask_png(aicore_rfdetr_ctx* ctx,
                                                 int index,
                                                 unsigned char* buf,
                                                 int buf_size);

/** Model introspection. */
/** GGUF-declared model variant (e.g. "rf-detr" / "rf-detr-seg"). */
AICORE_CAPI const char* aicore_rfdetr_context_variant(
        const aicore_rfdetr_ctx* ctx);
/** Model input resolution (square, from GGUF metadata). */
AICORE_CAPI uint32_t
aicore_rfdetr_context_image_size(const aicore_rfdetr_ctx* ctx);
/** Number of classes the model was trained on. */
AICORE_CAPI uint32_t
aicore_rfdetr_context_num_classes(const aicore_rfdetr_ctx* ctx);
/** 1 when the model has a segmentation head. */
AICORE_CAPI int aicore_rfdetr_context_has_segmentation(
        const aicore_rfdetr_ctx* ctx);
/** Class names of the loaded model, indexed by class_id (read-only, owned by
 *  ctx — stable until the context is freed; copy strings before freeing).
 *  Returns NULL when no model is loaded; \p out_count receives the number
 *  of classes (0 on NULL ctx). */
AICORE_CAPI const char* const* aicore_rfdetr_context_class_names(
        aicore_rfdetr_ctx* ctx, uint32_t* out_count);
/** Visit rfdetr.class_names at a UTF-8 GGUF path without loading weights or a
 * backend. Empty slots retain their original class_id. Returns the stored slot
 * count, or -1 for invalid arguments, unreadable metadata or a
 * missing/non-string array vocabulary. No callbacks occur on metadata failure.
 * All header storage is released before return. */
AICORE_CAPI int aicore_rfdetr_model_class_names(
        const char* path, aicore_model_class_name_fn receive, void* user);
/** Backend-RESOLVED device name ("CUDA0", "Vulkan0", "cpu", ...).
 * Differs from the requested device when the GPU lease can't be acquired —
 * surfaces silent CPU fallbacks. Owned by ctx; copy before freeing. */
AICORE_CAPI const char* aicore_rfdetr_context_device(aicore_rfdetr_ctx* ctx);
/** Effective CPU thread count after the auto (<=0) resolution. */
AICORE_CAPI int aicore_rfdetr_context_threads(aicore_rfdetr_ctx* ctx);

/** Returns a JSON summary of the loaded model. Caller frees with
 *  aicore_rfdetr_free_buffer. */
AICORE_CAPI char* aicore_rfdetr_info_json(aicore_rfdetr_ctx* ctx);
/** Warms up the backend for `device`; returns 0 on success. */
AICORE_CAPI int aicore_rfdetr_warmup_backend(const char* device);
/** Releases process-wide RF-DETR backend resources (idempotent). */
AICORE_CAPI void aicore_rfdetr_shutdown(void);
/** Returns the local model cache directory. Caller frees with
 *  aicore_rfdetr_free_buffer. */
AICORE_CAPI char* aicore_rfdetr_model_cache_dir(void);

/** Published GGUF catalog (cloudViewer_downloads RF-DETR-GGUF release). */
typedef struct aicore_rfdetr_model_entry {
    const char* filename;
    const char* download_url;
    const char* display_name;
    const char* quant_note;
    const char* license_note;
    int segmentation_capable;
    // Suggested annotation threshold; appended to this read-only catalog.
    float confidence_threshold;
} aicore_rfdetr_model_entry;

/** Number of published catalog entries (all model roles). */
AICORE_CAPI int aicore_rfdetr_model_count(void);
/** Returns the catalog entry at `index` (NULL when out of range). */
AICORE_CAPI const aicore_rfdetr_model_entry* aicore_rfdetr_model_at(int index);
/** Index of the entry the catalog declares as its default — the row
 *  carrying the visible "(recommended)" marker. UI combos should select
 *  this row when no explicit user choice is persisted. */
AICORE_CAPI int aicore_rfdetr_model_default_index(void);
/** Number of catalog entries usable for detection. */
AICORE_CAPI int aicore_rfdetr_detection_model_count(void);
/** Returns the detection-capable catalog entry at `index` (NULL when out
 *  of range). */
AICORE_CAPI const aicore_rfdetr_model_entry* aicore_rfdetr_detection_model_at(
        int index);
/** Number of catalog entries with a segmentation head. */
AICORE_CAPI int aicore_rfdetr_segmentation_model_count(void);
/** Returns the segmentation-capable catalog entry at `index` (NULL when
 *  out of range). */
AICORE_CAPI const aicore_rfdetr_model_entry*
aicore_rfdetr_segmentation_model_at(int index);
/** Returns the catalog entry whose filename matches (NULL when not
 *  found). */
AICORE_CAPI const aicore_rfdetr_model_entry* aicore_rfdetr_model_by_filename(
        const char* filename);
/** Returns the base URL of the published model release. */
AICORE_CAPI const char* aicore_rfdetr_model_download_base(void);

#ifdef __cplusplus
}
#endif
