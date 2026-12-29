// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Ported from loopmap-ggml cpp_ggml/src/schedule.{hpp,cpp} (b466e4a ->
// 2523b8a / upstream 7b8a2a7 multi-hardware schedule alignment).
//
// Unified LoopMap inference-schedule presets (upstream loopmap 08f4522 +
// 7b8a2a7):
//   accelerate:        auto | balanced | sparse | low_vram | off
//   accelerate_backend: auto | triton | pytorch (AcceleratedInference.backend)
//   memory_efficient:  auto | on | offload | low_vram | off
// plus the per-channel INT8 trunk quantization ("W8A16") switch and the
// explicit extensions (budget / dense threshold / sampled-key floor /
// warm-start / seed / chunk size / offload threshold).
//
// Explicit accelerate presets are allowed on CPU (upstream 7b8a2a7 portable
// path; the native C++ accelerated path is the equivalent) while "auto"
// acceleration stays off on CPU. Metal is an Apple Silicon unified-memory
// backend, so memory "auto" disables host offload there (upstream MPS
// policy). accelerate_backend mirrors upstream AcceleratedInference.backend:
// auto/pytorch resolve to "native" on every backend; triton is accepted only
// on CUDA/Vulkan and rejected on CPU/Metal.
#pragma once

#include <limits>
#include <string>

namespace multi_view_recon {

// Backend classes used by the schedule resolver (mirrors upstream
// loopmap::BackendProfile from loopmap-ggml 2523b8a). The auto-pick order
// (CUDA -> Metal -> Vulkan -> CPU) is owned by the shared AICore backend
// runtime, not repeated here.
struct LoopMapBackendProfile {
    std::string name;  // ggml backend name, e.g. "CUDA0" / "Vulkan0" / "CPU"
    std::string kind;  // "cpu" | "cuda" | "vulkan" | "metal"
    bool accelerator = false;
    // Apple Silicon unified memory (upstream MPS policy).
    bool unified_memory = false;
    // CUDA / Vulkan are the Triton-capable native GPU classes; CPU and
    // Metal reject explicit accelerate_backend="triton" like upstream.
    bool triton_capable = false;
};

LoopMapBackendProfile loopmap_backend_profile(
        const std::string& backend_name);

struct LoopMapScheduleOptions {
    // User-facing presets (same names as the upstream Python CLI).
    std::string accelerate = "auto";
    std::string accelerate_backend = "auto";
    std::string memory_efficient = "auto";
    // Tri-state: -1 = follow the memory preset (default true on GPU), 0 = off
    // (--no-quantize-weights), 1 = request on.
    int quantize_weights = -1;

    // Optional explicit overrides of the resolved AcceleratedInference fields.
    // Sentinels keep "unset" distinct from valid values.
    double budget = -1.0;
    int dense_token_threshold = std::numeric_limits<int>::min();
    int min_sampled_keys = std::numeric_limits<int>::min();
    int warm_start_kmeans = -1;  // -1 unset, 0/1
    int seed = std::numeric_limits<int>::min();
    // Optional override of the resolved memory schedule fields.
    int chunk_tokens = -1;
    int host_offload_above_patches = std::numeric_limits<int>::min();
    // -1 auto (upstream loop: dense only on endpoint/decode passes), or the
    // explicit retained-outputs modes 0=dense, 1=camera, 2=none.
    int retained_outputs = std::numeric_limits<int>::min();
};

struct LoopMapResolvedSchedule {
    // AcceleratedInference (upstream loopmap.models.accelerated.config).
    bool accelerated = false;
    std::string accelerate_preset = "off";
    // Resolved accelerate implementation selector: "native" when accelerated
    // (the single native ggml accelerated path, equivalent to upstream's
    // resolved triton/pytorch backend), "off" when acceleration is disabled.
    std::string accelerate_backend = "off";
    double sparse_budget = 0.01;
    int dense_token_threshold = 53248;
    int min_sampled_keys = 2560;
    bool warm_start_kmeans = true;
    int accelerate_seed = 31;

    // MemoryEfficientInference (upstream memory_efficient_inference.py).
    // `memory_efficient` is the resolved chunked schedule; when acceleration
    // is active with memory_efficient="off", the accelerated path still runs
    // through the single-tile chunked inventory (upstream
    // unchunked_memory_for_tokens), signalled by chunk_tokens <= 0 ("one
    // unchunked tile"). `accelerated` remains the authoritative flag and the
    // runtime expands chunk_tokens to max(8192, N) at init.
    bool memory_efficient = false;
    std::string memory_preset = "off";
    int chunk_tokens = 65536;  // <= 0 = single unchunked tile
    int host_offload_above_patches = -1;  // -1 = never
    bool quantize_weights = false;

    // -1 = upstream automatic retained-outputs schedule (dense on endpoint /
    // decode passes when accelerated or memory-efficient, none otherwise);
    // 0=dense, 1=camera, 2=none are the explicit retained-outputs modes.
    int retained_outputs = -1;

    bool uses_chunked_schedule() const {
        return memory_efficient || accelerated;
    }
};

// Resolve user-facing schedule options for a backend profile. See
// loopmap_backend_profile() for CUDA/Vulkan/Metal/CPU classification.
// `sequence_parallel` matches the upstream LoopMapper.loop(
// sequence_parallel=True) / ParallelLoopMapper mode (it forces memory
// efficiency on CPU and rejects memory_efficient="off"). Returns false and
// fills `error` on invalid presets/accelerate_backend, triton on a
// non-Triton backend, out-of-range overrides, or sequence-parallel with
// memory efficiency disabled.
bool resolve_loopmap_schedule(const LoopMapScheduleOptions& in,
                              const LoopMapBackendProfile& backend,
                              bool sequence_parallel,
                              LoopMapResolvedSchedule& out,
                              std::string* error);

// Legacy boolean overload: true maps to a CUDA accelerator profile, false to
// CPU. Preserved for callers/tests that only distinguish GPU vs CPU.
bool resolve_loopmap_schedule(const LoopMapScheduleOptions& in,
                              bool gpu_backend, bool sequence_parallel,
                              LoopMapResolvedSchedule& out,
                              std::string* error);

// True when a ggml backend name denotes an accelerator backend (CUDA*,
// Vulkan*, Metal*); CPU is the only non-accelerator backend.
bool loopmap_backend_name_is_gpu(const std::string& name);

// True for unified-memory accelerators (Metal / Apple Silicon).
bool loopmap_backend_name_is_unified_memory(const std::string& name);

}  // namespace multi_view_recon
