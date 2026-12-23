// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Shared SkySeg C API: native ggml sky segmentation used by the LoopMap viewer
// filters and any other sky-mask consumer. The published weights are the
// lingbot-map-skyseg-* GGUFs from the shared AICore model catalog. All
// inference runs on the CPU backend (the same execution mode as the upstream
// Python skyseg/onnxruntime CPU path).
//
// A context owns the model and its CPU backend and is not thread-safe; use
// one context per consumer thread or serialize calls externally.

#pragma once

#include <stdint.h>

#include "aicore/export.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AICORE_SKYSEG_ABI_VERSION 1
AICORE_CAPI int aicore_skyseg_abi_version(void);

typedef struct aicore_skyseg_ctx aicore_skyseg_ctx;

/** Loads a SkySeg GGUF (published lingbot-map-skyseg-*.gguf). Returns an
 *  error-carrying context even when the file cannot be loaded; check
 *  aicore_skyseg_is_ready() and aicore_skyseg_last_error(). NULL only on
 *  allocation failure. */
AICORE_CAPI aicore_skyseg_ctx* aicore_skyseg_load(const char* gguf_path);
AICORE_CAPI void aicore_skyseg_free(aicore_skyseg_ctx* ctx);
AICORE_CAPI int aicore_skyseg_is_ready(const aicore_skyseg_ctx* ctx);
AICORE_CAPI const char* aicore_skyseg_last_error(const aicore_skyseg_ctx* ctx);

/** Computes the non-sky keep mask for one RGB8 image. \p stride_bytes is the
 *  row stride of \p rgb (at least width * 3); \p mask_out receives
 *  width * height bytes: 255 = non-sky (keep), 0 = sky. The postprocess
 *  follows the upstream LoopMap viewer (loopmap/utils/sky.py): min-max
 *  normalized uint8 response, bilinear resize back, pixel < 32 is non-sky.
 *  Returns 0 on success, -1 on invalid arguments or inference failure. */
AICORE_CAPI int aicore_skyseg_non_sky_mask(aicore_skyseg_ctx* ctx,
                                           const uint8_t* rgb,
                                           int width,
                                           int height,
                                           int stride_bytes,
                                           uint8_t* mask_out);

/* ---- published catalog / cache helpers ---- */

/** Default published skyseg filename (static string, never NULL; empty when
 *  the catalog has no skyseg entry). */
AICORE_CAPI const char* aicore_skyseg_default_filename(void);
/** Catalog download URL for a published skyseg filename (NULL when unknown). */
AICORE_CAPI const char* aicore_skyseg_model_url(const char* filename);
/** Published byte size for a skyseg filename (0 when unknown). */
AICORE_CAPI uint64_t aicore_skyseg_model_size_bytes(const char* filename);
/** Published SHA-256 (hex) for a skyseg filename (NULL when unknown). */
AICORE_CAPI const char* aicore_skyseg_model_sha256(const char* filename);
/** Local cache directory for the published skyseg GGUFs. Caller frees with
 *  aicore_skyseg_free_string(). */
AICORE_CAPI char* aicore_skyseg_model_cache_dir(void);
/** Frees strings returned by this API. NULL-safe. */
AICORE_CAPI void aicore_skyseg_free_string(char* text);

#ifdef __cplusplus
}
#endif
