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

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aicore_asset_cancel_token aicore_asset_cancel_token;

typedef enum aicore_asset_status {
    AICORE_ASSET_OK = 0,
    AICORE_ASSET_INVALID_ARGUMENT = 1,
    AICORE_ASSET_LOCKED = 2,
    AICORE_ASSET_TRANSFER_FAILED = 3,
    AICORE_ASSET_CANCELLED = 4,
    AICORE_ASSET_INTEGRITY_FAILED = 5,
    AICORE_ASSET_IO_FAILED = 6,
    AICORE_ASSET_ARCHIVE_FAILED = 7
} aicore_asset_status;

typedef struct aicore_asset_catalog_entry {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* task;
    const char* asset_id;
    const char* relative_path;
    const char* download_url;
    const char* sha256;
    uint64_t size_bytes;
} aicore_asset_catalog_entry;

#define AICORE_ASSET_CATALOG_ENTRY_ABI_VERSION 1u

/** Number of borrowed entries in the aggregate native model catalog. */
AICORE_CAPI int aicore_asset_catalog_count(void);

/** Borrowed model catalog entry, stable for the process lifetime. */
AICORE_CAPI const aicore_asset_catalog_entry* aicore_asset_catalog_at(
        int index);

/** Expanded example recipes as a borrowed UTF-8 JSON array. Recipes reference
 * native model/sample IDs; the catalog contains no duplicate URLs or digests.
 * Returns NULL on invalid compiled recipe metadata. No I/O is performed. */
AICORE_CAPI const char* aicore_example_catalog_json(void);

/** Optional operation-local diagnostic callback. The string is borrowed only
 * for the callback duration; callbacks run on the calling thread. */
typedef void (*aicore_asset_log_fn)(void* user_data, const char* message);

typedef struct aicore_asset_request {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* const* urls;
    uint32_t url_count;
    const char* destination_path;
    const char* sha256;
    uint64_t expected_size_bytes;
    uint64_t minimum_size_bytes;
    uint32_t maximum_attempts;
    /* Overall transfer deadline. Zero/default allows up to two hours for
     * catalogued multi-gigabyte model assets. */
    uint32_t timeout_seconds;
    uint32_t require_gguf_magic;
    uint32_t reserved;
    aicore_asset_log_fn log;
    void* log_user_data;
    /* Borrowed curl proxy URL. NULL uses curl's environment defaults.
     * An empty string requests a direct connection. */
    const char* proxy_url;
    /* Optional borrowed UTF-8 local source, mutually exclusive with URLs.
     * Its bytes are rehashed while copying; a source ledger is not trusted. */
    const char* source_path;
} aicore_asset_request;

#define AICORE_ASSET_REQUEST_ABI_VERSION 1u
#define AICORE_ASSET_REQUEST_INIT      \
    {sizeof(aicore_asset_request),     \
     AICORE_ASSET_REQUEST_ABI_VERSION, \
     NULL,                             \
     0,                                \
     NULL,                             \
     NULL,                             \
     0,                                \
     0,                                \
     3,                                \
     7200,                             \
     0,                                \
     0,                                \
     NULL,                             \
     NULL,                             \
     NULL,                             \
     NULL}

/** Return nonzero to continue, zero to cancel the operation. */
typedef int (*aicore_asset_progress_fn)(void* user_data,
                                        uint64_t completed,
                                        uint64_t total);

typedef struct aicore_asset_extract_options {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t maximum_uncompressed_bytes;
    uint64_t maximum_entries;
} aicore_asset_extract_options;

#define AICORE_ASSET_EXTRACT_OPTIONS_ABI_VERSION 1u
#define AICORE_ASSET_EXTRACT_OPTIONS_INIT                              \
    {sizeof(aicore_asset_extract_options),                             \
     AICORE_ASSET_EXTRACT_OPTIONS_ABI_VERSION, UINT64_C(107374182400), \
     UINT64_C(1000000)}

/** Create and destroy an independently cancellable operation token. */
AICORE_CAPI aicore_asset_cancel_token* aicore_asset_cancel_token_create(void);
AICORE_CAPI void aicore_asset_cancel_token_cancel(
        aicore_asset_cancel_token* token);
AICORE_CAPI void aicore_asset_cancel_token_destroy(
        aicore_asset_cancel_token* token);

/**
 * Prepare one pinned file from HTTP(S) URLs or a local source.
 *
 * The service uses the shared <destination>.download.lock protocol, resumes a
 * pinned .part file when the server supports ranges, verifies TLS and SHA-256,
 * and records the existing .cvintegrity ledger after atomic promotion. A
 * SHA-256 pin is required. Error text is copied to the caller's buffer when
 * one is supplied. Local sources use bounded streaming into a sibling
 * temporary file and the same destination lock and publication transaction;
 * cancellation, checksum or commit failure preserves the previous asset.
 */
AICORE_CAPI aicore_asset_status
aicore_asset_prepare_file(const aicore_asset_request* request,
                          aicore_asset_progress_fn progress,
                          void* progress_user_data,
                          aicore_asset_cancel_token* cancel_token,
                          char* error_buffer,
                          size_t error_capacity);

/**
 * Verify a cached file against its catalog identity, reusing verified ledger
 * evidence when size and modification time have not changed.
 */
AICORE_CAPI int aicore_asset_is_verified(const char* path,
                                         const char* sha256,
                                         uint64_t exact_size_bytes,
                                         uint64_t minimum_size_bytes,
                                         int require_gguf_magic);

/** Nonblocking stat/ledger check for UI paths. Never hashes or changes cache
 * records; an unverified legacy file returns false until explicit preparation.
 */
AICORE_CAPI int aicore_asset_has_verified_record(const char* path,
                                                 const char* sha256,
                                                 uint64_t minimum_size_bytes,
                                                 int require_gguf_magic);

typedef struct aicore_asset_archive_member {
    const char* relative_path;
    const char* sha256;
    uint64_t size_bytes;
} aicore_asset_archive_member;

typedef struct aicore_sample_catalog_entry {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* asset_id;
    const char* relative_path;
    const char* download_url;
    const char* sha256;
    uint64_t size_bytes;
    const char* const* tasks;
    size_t task_count;
    const aicore_asset_archive_member* members;
    size_t member_count;
} aicore_sample_catalog_entry;

#define AICORE_SAMPLE_CATALOG_ENTRY_ABI_VERSION 1u

/** Borrowed runtime sample metadata, stable for the process lifetime. */
AICORE_CAPI int aicore_sample_catalog_count(void);
AICORE_CAPI const aicore_sample_catalog_entry* aicore_sample_catalog_at(
        int index);

/** Explicitly prepare a registered sample under data_root/{download,extract}.
 * A NULL/empty root selects the existing CloudViewer data root. No network or
 * extraction occurs when every consumed member is already verified. */
AICORE_CAPI aicore_asset_status
aicore_sample_prepare(const char* asset_id,
                      const char* data_root,
                      aicore_asset_progress_fn progress,
                      void* progress_user_data,
                      aicore_asset_cancel_token* cancel_token,
                      char* error_buffer,
                      size_t error_capacity);

/** Publish pinned ZIP/tar members into a shared extraction root. All
 * members are verified before publication. On failure, restore every replaced
 * file and integrity record; unrelated cached models and samples remain
 * untouched. NULL members with count zero publishes every regular member of
 * the digest-verified archive, recording per-file SHA-256 during ingestion.
 * Progress reports an unknown total during extraction, then the number of
 * members published and their total before the transaction commits.
 * Returning zero during publication rolls back the transaction. */
AICORE_CAPI aicore_asset_status
aicore_asset_extract_archive_members(const char* archive_path,
                                     const char* archive_sha256,
                                     const char* destination_root,
                                     const aicore_asset_archive_member* members,
                                     size_t member_count,
                                     aicore_asset_progress_fn progress,
                                     void* progress_user_data,
                                     aicore_asset_cancel_token* cancel_token,
                                     char* error_buffer,
                                     size_t error_capacity);

/**
 * Extract a verified ZIP/tar archive into a sibling staging directory and
 * atomically publish the result. Unsafe paths, symlinks, duplicate members,
 * excessive expansion and CRC failures are rejected. The archive's SHA-256 must
 * match.
 */
AICORE_CAPI aicore_asset_status
aicore_asset_extract_archive(const char* archive_path,
                             const char* archive_sha256,
                             const char* destination_directory,
                             const aicore_asset_extract_options* options,
                             aicore_asset_progress_fn progress,
                             void* progress_user_data,
                             aicore_asset_cancel_token* cancel_token,
                             char* error_buffer,
                             size_t error_capacity);

#ifdef __cplusplus
}
#endif
