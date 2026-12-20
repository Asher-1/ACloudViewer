// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MultiViewRecon ggml runtime - backend facade over the shared AICore lease
// registry (template: tasks/gkd/gkd_backend.cpp).
//
// The upstream cpp_ggml graph computes the WHOLE graph on one backend
// (verified gate matrix: f32/f16/q8_0/q5_K x CPU/CUDA/Vulkan), so unlike the
// gkd scheduler bundle this facade keeps the upstream single-backend shape:
// the lease supplies the physical handle, the graph allocates weights and
// computes on that handle, and the session holds lease.lock() around every
// graph pass (the lease registry serializes access to shared physical
// devices process-wide).
#pragma once

#include <string>

#include "common/ggml_backend_registry.hpp"

struct ggml_backend;
typedef struct ggml_backend* ggml_backend_t;
struct ggml_cgraph;

namespace multi_view_recon {

/* Compute backend for one session. `handle` points into process-shared
 * BackendLease state and stays valid while the lease is held. `name` is
 * exactly "CPU" for the CPU backend (the graph builders test
 * `be.name == "CPU"` for F16-weight staging decisions) and the resolved
 * device display name otherwise. */
struct Backend {
    aicore::runtime::BackendLease lease;
    ggml_backend_t handle = nullptr;
    std::string name = "CPU";
    int n_threads = 1;

    bool valid() const { return handle != nullptr; }

    /* Submit one graph and report the device status. ggml returns the status
     * of the submission only: ggml-metal synchronizes inside
     * ggml_backend_graph_compute and records a command buffer the driver
     * killed (macOS "Impacting Interactivity") in its context, so the failure
     * surfaces on the NEXT submission. An unchecked compute therefore
     * publishes the killed graph's all-zero tensors as a result. */
    bool compute(struct ggml_cgraph* graph, const char* stage);

    /* Probe the recorded device failure state after the final readback of a
     * run: a command buffer killed on the LAST graph has no next submission to
     * report it. An empty graph is the cheapest probe ggml exposes and is
     * Metal-only, the one backend that defers that report. */
    bool healthy();

    /* Whether the backend's default compute buffer type is host-addressable.
     * Metal allocates shared (unified-memory) buffers by default; when
     * GGML_METAL_SHARED_BUFFERS_DISABLE selects the private buffer type the
     * buffers are device-only. Queried from the live buffer type, never the
     * process environment. */
    bool host_mapped_buffers() const;
};

/* Initialize the compute backend for device_request ("auto" | "cpu" |
 * "cuda" | "vulkan" | ...). "auto" follows the platform order (CUDA ->
 * Vulkan -> CPU on Linux/Windows, Metal -> CPU on macOS). On failure
 * returns an invalid Backend (handle == nullptr) and fills *error. */
Backend init_backend(const std::string& device_request,
                     int n_threads,
                     std::string* error);

/* Release a Backend. Safe to call on a default-constructed struct. */
void free_backend(Backend& be);

}  // namespace multi_view_recon
