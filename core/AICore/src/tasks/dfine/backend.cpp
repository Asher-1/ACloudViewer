// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "tasks/dfine/backend.hpp"

#include <algorithm>

#include "aicore/runtime_capi.h"
#include "common/aicore_log.hpp"
#include "common/ggml_backend_utils.hpp"
#include "ggml-alloc.h"

namespace dfine {

namespace {
/* Hash capacity for the [gpu, cpu] scheduler. The largest audited segment
 * (encoder + query selection) has ~1.2k nodes plus ~0.5k leaves; the guard
 * in backend_ctx_graph_alloc recreates the sched larger if a future export
 * ever exceeds this. */
constexpr size_t kGraphSize = 8192;
}  // namespace

ggml_backend_buffer_type_t backend_ctx_weight_buft(const BackendCtx& ctx) {
    if (ctx.gpu) return ggml_backend_get_default_buffer_type(ctx.gpu);
    return ggml_backend_get_default_buffer_type(ctx.cpu);
}

BackendCtx init_backend_ctx(int n_threads,
                            const std::string& device_request,
                            std::string* error) {
    BackendCtx ctx{};
    ctx.n_threads = (n_threads > 0) ? n_threads : 1;

    ggml_common::load_backends_once();

    const std::string want = ggml_common::to_lower(
            device_request.empty() ? "auto" : device_request);
    const bool force_cpu = want == "cpu";

    if (!force_cpu) {
        ggml_common::GpuBackendGroup group =
                ggml_common::resolve_gpu_group(want);
        if (group.primary()) {
            ctx.gpu_lease = aicore::runtime::adopt_backend_lease(
                    group.gpus[0], group.names[0], ctx.n_threads);
            group.gpus[0] = nullptr;
            group.release();
            if (ctx.gpu_lease) {
                ctx.gpu = ctx.gpu_lease.handle();
                ctx.device_name = ctx.gpu_lease.device();
                AICORE_LOG_INFO("[dfine] ", "GPU backend: %s",
                                ctx.device_name.c_str());
            } else {
                AICORE_LOG_WARN("[dfine] ",
                                "failed to acquire GPU lease; using CPU");
            }
        } else if (want != "auto") {
            if (error) *error = "requested device not available: " + want;
        }
    }

    // CPU backend: the fallback and the sched's CPU half.
    std::string cpu_error;
    ctx.cpu_lease = aicore::runtime::acquire_backend_lease("cpu", ctx.n_threads,
                                                           &cpu_error);
    ctx.cpu = ctx.cpu_lease.handle();
    if (!ctx.cpu) {
        if (error) *error = "CPU backend init failed: " + cpu_error;
        free_backend_ctx(ctx);
        return ctx;
    }
    if (ctx.device_name.empty()) ctx.device_name = ctx.cpu_lease.device();

    if (ctx.gpu) {
        for (int i = 0; i < 3; ++i) {
            ctx.sched[i] =
                    ggml_common::new_gpu_sched({ctx.gpu}, ctx.cpu, kGraphSize);
            ctx.sched_graph_size[i] = kGraphSize;
            if (!ctx.sched[i]) break;
        }
        if (!ctx.sched[2]) {
            AICORE_LOG_WARN("[dfine] ", "%s; falling back to CPU-only",
                            ggml_common::kSchedNewFailedMsg);
            for (auto& s : ctx.sched) {
                if (s) ggml_backend_sched_free(s);
                s = nullptr;
            }
            for (auto& n : ctx.sched_graph_size) n = 0;
            ctx.gpu_lease.reset();
            ctx.gpu = nullptr;
        }
    }
    return ctx;
}

BackendCtx::~BackendCtx() { free_backend_ctx(*this); }

BackendCtx::BackendCtx(BackendCtx&& other) noexcept
    : cpu_lease(std::move(other.cpu_lease)),
      gpu_lease(std::move(other.gpu_lease)),
      cpu(other.cpu),
      gpu(other.gpu),
      n_threads(other.n_threads),
      device_name(std::move(other.device_name)) {
    for (int i = 0; i < 3; ++i) {
        galloc[i] = other.galloc[i];
        other.galloc[i] = nullptr;
        sched[i] = other.sched[i];
        other.sched[i] = nullptr;
        sched_graph_size[i] = other.sched_graph_size[i];
        other.sched_graph_size[i] = 0;
    }
    other.cpu = nullptr;
    other.gpu = nullptr;
}

BackendCtx& BackendCtx::operator=(BackendCtx&& other) noexcept {
    if (this != &other) {
        free_backend_ctx(*this);
        cpu_lease = std::move(other.cpu_lease);
        gpu_lease = std::move(other.gpu_lease);
        cpu = other.cpu;
        gpu = other.gpu;
        n_threads = other.n_threads;
        for (int i = 0; i < 3; ++i) {
            galloc[i] = other.galloc[i];
            other.galloc[i] = nullptr;
            sched[i] = other.sched[i];
            other.sched[i] = nullptr;
            sched_graph_size[i] = other.sched_graph_size[i];
            other.sched_graph_size[i] = 0;
        }
        device_name = std::move(other.device_name);
        other.cpu = nullptr;
        other.gpu = nullptr;
    }
    return *this;
}

void free_backend_ctx(BackendCtx& ctx) {
    // Allocators/sched own buffers created on the backends: free them first.
    for (auto& g : ctx.galloc) {
        if (g) ggml_gallocr_free(g);
        g = nullptr;
    }
    for (int i = 0; i < 3; ++i) {
        if (ctx.sched[i]) ggml_backend_sched_free(ctx.sched[i]);
        ctx.sched[i] = nullptr;
        ctx.sched_graph_size[i] = 0;
    }
    ctx.gpu = nullptr;
    ctx.cpu = nullptr;
    ctx.gpu_lease.reset();
    ctx.cpu_lease.reset();
    ctx.device_name.clear();
}

bool backend_ctx_graph_alloc(BackendCtx& ctx, ggml_cgraph* graph, int seg) {
    if (ctx.sched[seg]) {
        // ggml asserts hash size >= nodes + leafs; grow once if needed.
        const size_t required = size_t(ggml_graph_n_nodes(graph)) +
                                size_t(ggml_graph_size(graph));
        if (required > ctx.sched_graph_size[seg]) {
            ggml_backend_sched_free(ctx.sched[seg]);
            ctx.sched[seg] =
                    ggml_common::new_gpu_sched({ctx.gpu}, ctx.cpu, required);
            ctx.sched_graph_size[seg] = required;
            if (!ctx.sched[seg]) {
                AICORE_LOG_ERROR("[dfine] ", "%s",
                                 ggml_common::kSchedNewFailedMsg);
                return false;
            }
        }
        ggml_backend_sched_reset(ctx.sched[seg]);
        if (!ggml_backend_sched_alloc_graph(ctx.sched[seg], graph)) {
            AICORE_LOG_ERROR("[dfine] ", "sched alloc failed (segment %d)",
                             seg);
            return false;
        }
        return true;
    }
    ggml_gallocr_t& slot = ctx.galloc[seg];
    if (!slot) {
        slot = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx.cpu));
        if (!slot) {
            AICORE_LOG_ERROR("[dfine] ", "gallocr_new failed (segment %d)",
                             seg);
            return false;
        }
    }
    if (!ggml_gallocr_alloc_graph(slot, graph)) {
        AICORE_LOG_ERROR("[dfine] ", "gallocr alloc failed (segment %d)", seg);
        return false;
    }
    return true;
}

int backend_ctx_graph_compute(BackendCtx& ctx, ggml_cgraph* graph, int seg) {
    if (aicore_cancel_requested()) return (int)GGML_STATUS_ABORTED;
    if (ctx.sched[seg]) {
        ggml_status st =
                ggml_backend_sched_graph_compute(ctx.sched[seg], graph);
        ggml_backend_sched_synchronize(ctx.sched[seg]);
        return (int)st;
    }
    ggml_status st = ggml_backend_graph_compute(ctx.cpu, graph);
    ggml_backend_synchronize(ctx.cpu);
    return (int)st;
}

}  // namespace dfine