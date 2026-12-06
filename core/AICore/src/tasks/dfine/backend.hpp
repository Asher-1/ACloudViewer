// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// D-FINE compute-side backend bundle, owned by the dfine session. Mirrors the
// rfdetr bundle: the AICore runtime device resolution (BackendLease +
// ggml_common) replaces any compile-time backend dispatch, "auto" follows the
// platform order (CUDA -> Vulkan -> CPU on Linux/Windows, Metal -> CPU on
// macOS), and every physical backend handle is shared process-wide through
// the lease registry. The three device segments share one WeightStore; each
// segment owns a persistent allocator so its buffers survive across
// inferences: on GPU builds a per-segment scheduler spanning [gpu, cpu]
// routes each op to the GPU with CPU fallback, on CPU builds a per-segment
// gallocr. One shared allocator cannot serve the three segment graphs:
// switching graphs reallocates/frees its buffers while the other segments'
// tensors keep their old data pointers (ggml_gallocr_init_tensor skips
// tensors whose data is already set), leaving stale device pointers.

#pragma once

#include <string>

#include "ggml-backend.h"

#include "common/ggml_backend_registry.hpp"

namespace dfine {

struct BackendCtx {
    aicore::runtime::BackendLease cpu_lease;
    aicore::runtime::BackendLease gpu_lease; /* optional */

    ggml_backend_t cpu = nullptr; /* lease handle; never null after init */
    ggml_backend_t gpu = nullptr; /* lease handle; null on CPU-only sessions */
    int n_threads = 1;

    /* Persistent per-segment graph allocators for the CPU-only path.
     * Lazily created on first use, freed in free_backend_ctx before the
     * leases. */
    ggml_gallocr_t galloc[3] = {nullptr, nullptr, nullptr};

    /* Per-segment schedulers spanning [gpu, cpu] when gpu != nullptr.
     * Each segment graph keeps its own buffers across inferences. */
    ggml_backend_sched_t sched[3] = {nullptr, nullptr, nullptr};
    /* Hash capacity each scheduler was created with (ggml asserts
     * hash size >= nodes + leafs). */
    size_t sched_graph_size[3] = {0, 0, 0};

    /* Resolved device display name ("CUDA0", "Vulkan0 (...)" or "cpu"). */
    std::string device_name;

    /* Frees the sched/gallocrs before the lease members release the
     * process-shared backend handles. */
    ~BackendCtx();
    BackendCtx() = default;
    BackendCtx(const BackendCtx&) = delete;
    BackendCtx& operator=(const BackendCtx&) = delete;
    /* The sched/gallocr raw pointers are owned: a move must transfer them
     * and null the source, otherwise the moved-from destructor frees the
     * destination's scheduler (use-after-free on the next alloc). */
    BackendCtx(BackendCtx&& other) noexcept;
    BackendCtx& operator=(BackendCtx&& other) noexcept;
};

/* Initialize the bundle for device_request ("auto" | "cpu" | "cuda" |
 * "vulkan" | "metal" | "gpu", optionally ":N"). On failure returns an empty
 * BackendCtx (cpu == nullptr) and writes the reason to *error. */
BackendCtx init_backend_ctx(int n_threads, const std::string& device_request,
                            std::string* error);

/* Release a BackendCtx. Safe on a zero-initialized struct. */
void free_backend_ctx(BackendCtx& ctx);

/* Buffer type the model weights are realized on: the GPU default buffer
 * type when a GPU is active (weights live in VRAM), else the CPU host
 * buffer type. Never null on an initialized BackendCtx. */
ggml_backend_buffer_type_t backend_ctx_weight_buft(const BackendCtx& ctx);

/* Allocate buffers for one segment graph (seg = 0..2 selects the persistent
 * per-segment allocator/scheduler). Call this, then ggml_backend_tensor_set
 * the inputs/uploads, then backend_ctx_graph_compute with the same seg.
 * Returns false on allocation failure. */
bool backend_ctx_graph_alloc(BackendCtx& ctx, ggml_cgraph* graph, int seg);

/* Run the graph on the segment's allocator/scheduler. Honors the AICore
 * cancel token (returns GGML_STATUS_ABORTED without launching compute);
 * otherwise returns the ggml_status. */
int backend_ctx_graph_compute(BackendCtx& ctx, ggml_cgraph* graph, int seg);

}  // namespace dfine