// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MapAnything ggml runtime - backend facade implementation over the shared
// AICore lease registry (template: tasks/gkd/gkd_backend.cpp).

#include "tasks/map_anything/map_anything_backend.hpp"

#include <algorithm>
#include <string>
#include <thread>

#include "tasks/map_anything/map_anything_common.hpp"

namespace map_anything {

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

}  // namespace map_anything
