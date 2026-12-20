// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MultiViewRecon ggml runtime - backend facade implementation over the shared
// AICore lease registry (template: tasks/gkd/gkd_backend.cpp).

#include "tasks/multi_view_recon/multi_view_recon_backend.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <thread>

#include "ggml-backend.h"
#include "ggml.h"
#include "tasks/multi_view_recon/multi_view_recon_common.hpp"

namespace multi_view_recon {

namespace {

// ggml-metal is the only backend that reports a killed command buffer through
// the NEXT submission (ggml_metal_synchronize sets has_error and
// ggml_metal_graph_compute returns GGML_STATUS_FAILED from then on). The empty
// probe graph exists for that deferred report, so it is built for Metal only:
// an empty submission is a no-op there and has never been exercised on the
// other backends. The lease device id is canonical ("metal", "metal:1", ...).
bool defers_failure_report(const std::string& name) {
    return name.rfind("metal", 0) == 0;
}

}  // namespace

Backend init_backend(const std::string& device_request,
                     int n_threads,
                     std::string* error) {
    Backend be;
    // threads <= 0 means the backend default: the upstream cpp_ggml runtime
    // sizes the CPU threadpool from hardware_concurrency() (the graphs are
    // large ViT transformer stacks, so single-thread CPU inference is ~Nx
    // slower than the upstream reference). GPU leases ignore the count.
    be.n_threads =
            (n_threads > 0)
                    ? n_threads
                    : (int)std::max(1u, std::thread::hardware_concurrency());

    be.lease = aicore::runtime::acquire_backend_lease(device_request,
                                                      be.n_threads, error);
    be.handle = be.lease.handle();
    if (!be.handle) {
        return be;
    }
    // The graph builders stage F16 weights differently on the CPU backend;
    // the lease device string is lowercase, the graph test expects "CPU".
    be.name = be.lease.is_cpu() ? "CPU" : be.lease.device();
    log_info("backend: %s", be.name.c_str());
    return be;
}

void free_backend(Backend& be) {
    be.handle = nullptr;
    be.name.clear();
    be.lease.reset();
}

bool Backend::compute(struct ggml_cgraph* graph, const char* stage) {
    const enum ggml_status status = ggml_backend_graph_compute(handle, graph);
    if (status != GGML_STATUS_SUCCESS) {
        log_error("%s: device submission failed (%s)", stage,
                  ggml_status_to_string(status));
        return false;
    }
    return true;
}

bool Backend::healthy() {
    // The probe graph lives for this call only: the main runtime owns a
    // Backend without ever calling free_backend (only the encoder runtime
    // does), so nothing here may outlive the call.
    if (handle == nullptr || !defers_failure_report(name)) return true;
    struct ggml_init_params params = {ggml_graph_overhead(), nullptr, true};
    struct ggml_context* probe_ctx = ggml_init(params);
    if (probe_ctx == nullptr) return true;
    struct ggml_cgraph* probe_graph = ggml_new_graph(probe_ctx);
    const enum ggml_status status =
            probe_graph != nullptr
                    ? ggml_backend_graph_compute(handle, probe_graph)
                    : GGML_STATUS_SUCCESS;
    ggml_free(probe_ctx);
    if (status != GGML_STATUS_SUCCESS) {
        log_error("device submission failed (%s)",
                  ggml_status_to_string(status));
        return false;
    }
    return true;
}

bool Backend::host_mapped_buffers() const {
    if (handle == nullptr) return false;
    ggml_backend_buffer_type_t buft =
            ggml_backend_get_default_buffer_type(handle);
    const char* buft_name =
            buft != nullptr ? ggml_backend_buft_name(buft) : nullptr;
    // ggml-metal's shared (unified-memory) compute buffer type carries the
    // bare device name; the private type selected by
    // GGML_METAL_SHARED_BUFFERS_DISABLE carries the "_Private" suffix.
    return buft_name != nullptr &&
           std::strstr(buft_name, "_Private") == nullptr;
}

}  // namespace multi_view_recon
