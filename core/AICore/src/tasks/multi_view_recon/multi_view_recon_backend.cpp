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
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "common/ggml_backend_utils.hpp"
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
    return classify_backend_name(name) == BackendKind::Metal;
}

}  // namespace

Backend init_backend(const std::string& device_request,
                     int n_threads,
                     std::string* error) {
    Backend be;
    // threads <= 0 means the backend default: the upstream MultiViewRecon
    // runtime sizes the CPU threadpool from hardware_concurrency() (the graphs
    // are large ViT transformer stacks, so single-thread CPU inference is ~Nx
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

namespace {

int count_family_gpus(const std::string& family) {
    int count = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type =
                ggml_common::dev_type_cached(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU)
            continue;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char* reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (ggml_common::registry_backend_id(reg_name) == family) ++count;
    }
    return count;
}

}  // namespace

bool resolve_sequence_parallel_devices(const std::string& device_request,
                                       const std::string& resolved_device,
                                       int num_gpus,
                                       std::vector<std::string>* devices,
                                       std::string* error) {
    if (error) error->clear();
    if (devices) devices->clear();
    if (num_gpus <= 1) return true;
    if (!devices) {
        if (error) *error = "missing per-rank device list";
        return false;
    }
    auto fail = [error](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    auto reuse = [devices, num_gpus](const std::string& device) {
        devices->assign((size_t)num_gpus, device);
        return true;
    };

    ggml_common::load_backends_once();
    const std::string req = ggml_common::to_lower(
            device_request.empty() ? "auto" : device_request);
    const size_t colon = req.find(':');
    const std::string name =
            colon == std::string::npos ? req : req.substr(0, colon);
    const bool explicit_index = colon != std::string::npos;
    const int index = explicit_index ? std::atoi(req.c_str() + colon + 1) : 0;
    const std::string resolved = ggml_common::to_lower(resolved_device);
    const size_t resolved_colon = resolved.find(':');
    const std::string resolved_family =
            resolved_colon == std::string::npos
                    ? resolved
                    : resolved.substr(0, resolved_colon);

    auto assign_family = [&](const std::string& family) -> bool {
        if (family == "metal") return reuse("metal");
        if (family != "cuda" && family != "vulkan")
            return fail("num_gpus > 1 is not supported for device family '" +
                        family + "'");
        const int visible = count_family_gpus(family);
        if (visible < num_gpus) {
            const std::string label = family == "cuda" ? "CUDA" : "Vulkan";
            return fail("num_gpus " + std::to_string(num_gpus) + " needs " +
                        std::to_string(num_gpus) + " " + label +
                        " device(s), but only " + std::to_string(visible) +
                        " are visible; pass an explicit indexed device (e.g. "
                        "--device " +
                        family +
                        ":0) to run multiple ranks on one device for "
                        "protocol validation");
        }
        devices->resize((size_t)num_gpus);
        for (int r = 0; r < num_gpus; ++r)
            (*devices)[(size_t)r] = family + ":" + std::to_string(r);
        return true;
    };

    if (name == "cpu") return reuse("cpu");
    if (explicit_index) {
        if (name == "cuda" || name == "vulkan" || name == "metal")
            return reuse(name + ":" + std::to_string(index));
        return fail("num_gpus: unsupported device '" + device_request + "'");
    }
    if (name.empty() || name == "auto" || name == "gpu") {
        if (resolved.empty() || resolved == "cpu") return reuse("cpu");
        return assign_family(resolved_family);
    }
    if (name == "cuda" || name == "vulkan" || name == "metal")
        return assign_family(name);
    return fail("num_gpus: unsupported device '" + device_request +
                "' (want auto|cpu|cuda|vulkan|metal)");
}

bool Backend::compute(struct ggml_cgraph* graph, const char* stage) {
    const enum ggml_status status = ggml_backend_graph_compute(handle, graph);
    if (status == GGML_STATUS_ABORTED) {
        // An in-flight Metal graph aborted through the cancel callback:
        // report the interruption without flagging a device failure.
        log_info("%s: aborted", stage);
        return false;
    }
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
    // Metal-only: ggml-metal's shared (unified-memory) compute buffer type
    // carries the bare device name; the private type selected by
    // GGML_METAL_SHARED_BUFFERS_DISABLE carries the "_Private" suffix.
    // CUDA/Vulkan default buffer names also omit "_Private" but are
    // device-only, so backend_buffers_host_mapped gates on BackendKind first.
    return backend_buffers_host_mapped(kind(), buft_name);
}

}  // namespace multi_view_recon
