// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Ported from loopmap-ggml cpp_ggml/src/schedule.cpp (b466e4a ->
// 2523b8a / upstream 7b8a2a7 multi-hardware schedule alignment).
#include "tasks/multi_view_recon/multi_view_recon_loopmap_schedule.hpp"

#include <cmath>

#include "tasks/multi_view_recon/multi_view_recon_backend_kind.hpp"

namespace multi_view_recon {

namespace {

constexpr int kDefaultDenseTokenThreshold = 53248;
constexpr int kDefaultMinSampledKeys = 2560;
constexpr int kLowVramDenseTokenThreshold = 32768;
constexpr int kLowVramMinSampledKeys = 1536;
constexpr int kDefaultChunkTokens = 65536;
constexpr int kLowVramChunkTokens = 16384;
constexpr int kDefaultOffloadAbovePatches = 1000000;
constexpr int kLowVramOffloadAbovePatches = 250000;

bool finite_budget(double v) { return std::isfinite(v) && v > 0.0 && v <= 1.0; }

std::string accel_preset_error(const std::string& preset) {
    return "Unknown accelerate preset '" + preset +
           "'; expected one of [auto, balanced, sparse, low_vram, off].";
}

std::string accel_backend_error(const std::string& backend) {
    return "Unknown accelerate backend '" + backend +
           "'; expected one of [auto, triton, pytorch].";
}

std::string memory_preset_error(const std::string& preset) {
    return "Unknown memory_efficient preset '" + preset +
           "'; expected one of [auto, on, offload, low_vram, off].";
}

}  // namespace

LoopMapBackendProfile loopmap_backend_profile(const std::string& backend_name) {
    LoopMapBackendProfile p;
    p.name = backend_name;
    switch (classify_backend_name(backend_name)) {
        case BackendKind::Cuda:
            p.kind = "cuda";
            p.accelerator = true;
            p.triton_capable = true;
            break;
        case BackendKind::Vulkan:
            p.kind = "vulkan";
            p.accelerator = true;
            p.triton_capable = true;
            break;
        case BackendKind::Metal:
            p.kind = "metal";
            p.accelerator = true;
            p.unified_memory = true;
            // Upstream maps Apple Silicon to MPS, which has no Triton
            // backend.
            break;
        case BackendKind::Cpu:
        case BackendKind::Other:
        default:
            p.kind = "cpu";
            break;
    }
    return p;
}

bool loopmap_backend_name_is_gpu(const std::string& name) {
    return loopmap_backend_profile(name).accelerator;
}

bool loopmap_backend_name_is_unified_memory(const std::string& name) {
    return loopmap_backend_profile(name).unified_memory;
}

bool resolve_loopmap_schedule(const LoopMapScheduleOptions& in,
                              const LoopMapBackendProfile& backend,
                              bool sequence_parallel,
                              LoopMapResolvedSchedule& out,
                              std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    out = LoopMapResolvedSchedule();

    // ---- accelerate preset + fields ----
    const std::string& acc = in.accelerate;
    if (acc != "auto" && acc != "balanced" && acc != "sparse" &&
        acc != "low_vram" && acc != "off") {
        return fail(accel_preset_error(acc));
    }
    if (in.accelerate_backend != "auto" && in.accelerate_backend != "triton" &&
        in.accelerate_backend != "pytorch") {
        return fail(accel_backend_error(in.accelerate_backend));
    }
    LoopMapResolvedSchedule r;
    if (acc == "auto") {
        // Upstream resolve_accelerated("auto"): off on non-accelerators,
        // balanced on accelerators (MPS/CUDA/ROCm/XPU/MLX).
        r.accelerate_preset = backend.accelerator ? "balanced" : "off";
        r.accelerated = backend.accelerator;
    } else if (acc == "off") {
        r.accelerate_preset = "off";
        r.accelerated = false;
    } else {
        // Upstream 7b8a2a7: explicit presets are accepted on CPU too (the
        // portable PyTorch backend there); native ggml accelerated inference
        // is the C++ equivalent and also runs on CPU.
        r.accelerated = true;
        r.accelerate_preset = acc;
    }
    if (r.accelerate_preset == "balanced") {
        r.sparse_budget = 0.01;
        r.dense_token_threshold = kDefaultDenseTokenThreshold;
        r.min_sampled_keys = kDefaultMinSampledKeys;
        r.warm_start_kmeans = true;
    } else if (r.accelerate_preset == "sparse") {
        r.sparse_budget = 0.01;
        r.dense_token_threshold = 0;
        r.min_sampled_keys = 2;
        r.warm_start_kmeans = true;
    } else if (r.accelerate_preset == "low_vram") {
        r.sparse_budget = 0.01;
        r.dense_token_threshold = kLowVramDenseTokenThreshold;
        r.min_sampled_keys = kLowVramMinSampledKeys;
        r.warm_start_kmeans = true;
    }
    r.accelerate_seed = 31;

    // ---- accelerate implementation backend selector ----
    // Upstream resolves "auto" to triton (CUDA/ROCm/XPU with usable Triton)
    // or pytorch (portable fallback: CPU/MPS/non-Triton GPUs). C++ ggml has
    // a single native accelerated backend on every backend, so "auto" and
    // "pytorch" resolve to "native"; explicit "triton" is accepted only on
    // the CUDA/Vulkan GPU class and rejected on CPU/Metal like upstream
    // rejects it on CPU/MPS.
    if (r.accelerated) {
        if (in.accelerate_backend == "triton" && !backend.triton_capable) {
            return fail(
                    "accelerate backend='triton' requires a CUDA/ROCm/XPU-"
                    "class GPU backend (CUDA or Vulkan), but the selected "
                    "backend is '" +
                    backend.name + "' (" + backend.kind +
                    "). Use accelerate backend='auto' or 'pytorch'.");
        }
        r.accelerate_backend = "native";
    } else {
        r.accelerate_backend = "off";
    }

    // Explicit extensions overwrite the preset fields (validated first).
    if (in.budget != -1.0) {
        if (!finite_budget(in.budget)) {
            return fail("accelerate.budget must be a finite float in (0, 1].");
        }
        r.sparse_budget = in.budget;
    }
    if (in.dense_token_threshold != std::numeric_limits<int>::min()) {
        if (in.dense_token_threshold < 0) {
            return fail(
                    "accelerate.dense_token_threshold must be an integer >= "
                    "0.");
        }
        r.dense_token_threshold = in.dense_token_threshold;
    }
    if (in.min_sampled_keys != std::numeric_limits<int>::min()) {
        if (in.min_sampled_keys < 2) {
            return fail("accelerate.min_sampled_keys must be an integer >= 2.");
        }
        r.min_sampled_keys = in.min_sampled_keys;
    }
    if (in.warm_start_kmeans != -1) {
        if (in.warm_start_kmeans != 0 && in.warm_start_kmeans != 1) {
            return fail("accelerate.warm_start_kmeans must be a bool.");
        }
        r.warm_start_kmeans = in.warm_start_kmeans != 0;
    }
    if (in.seed != std::numeric_limits<int>::min()) {
        r.accelerate_seed = in.seed;
    }

    // ---- memory_efficient preset + fields ----
    const std::string& mem = in.memory_efficient;
    if (mem != "auto" && mem != "on" && mem != "offload" && mem != "low_vram" &&
        mem != "off") {
        return fail(memory_preset_error(mem));
    }

    if (mem == "off") {
        r.memory_efficient = false;
        r.memory_preset = "off";
    } else if (mem == "auto") {
        if (!backend.accelerator && !sequence_parallel) {
            r.memory_efficient = false;
            r.memory_preset = "off";
        } else if (r.accelerate_preset == "low_vram") {
            r.memory_efficient = true;
            r.memory_preset = "low_vram";
            r.chunk_tokens = kLowVramChunkTokens;
            // Upstream resolve_memory_efficient("auto") disables host offload
            // on unified-memory devices (MPS; Metal in the native runtime).
            r.host_offload_above_patches =
                    backend.unified_memory ? -1 : kLowVramOffloadAbovePatches;
        } else if (backend.accelerator) {
            r.memory_efficient = true;
            r.memory_preset = "balanced-auto";
            r.chunk_tokens = kDefaultChunkTokens;
            r.host_offload_above_patches =
                    backend.unified_memory ? -1 : kDefaultOffloadAbovePatches;
        } else {
            // CPU + sequence_parallel: auto resolves to preset "on".
            r.memory_efficient = true;
            r.memory_preset = "on";
            r.chunk_tokens = kDefaultChunkTokens;
            r.host_offload_above_patches = -1;
        }
    } else if (mem == "on") {
        r.memory_efficient = true;
        r.memory_preset = "on";
        r.chunk_tokens = kDefaultChunkTokens;
        r.host_offload_above_patches = -1;
    } else if (mem == "offload") {
        r.memory_efficient = true;
        r.memory_preset = "offload";
        r.chunk_tokens = kDefaultChunkTokens;
        r.host_offload_above_patches = 0;
    } else if (mem == "low_vram") {
        r.memory_efficient = true;
        r.memory_preset = "low_vram";
        r.chunk_tokens = kLowVramChunkTokens;
        r.host_offload_above_patches = kLowVramOffloadAbovePatches;
    }

    // Upstream requires memory efficiency when sequence_parallel is enabled.
    if (sequence_parallel && !r.memory_efficient) {
        return fail(
                "sequence_parallel requires memory_efficient to be enabled.");
    }

    // When acceleration is on but memory_efficient is explicitly off, the
    // upstream accelerated path runs with one unchunked single-tile memory
    // schedule (unchunked_memory_for_tokens): chunk_tokens <= 0 tells the
    // runtime to expand it to max(8192, tokens). It still uses the chunked
    // graph inventory so the accelerated/sparse path is available.
    if (r.accelerated && !r.memory_efficient) {
        r.chunk_tokens = 0;
        r.host_offload_above_patches = -1;
    }
    if (in.chunk_tokens != -1) {
        if (in.chunk_tokens < 1) {
            return fail("memory_efficient.chunk_tokens must be >= 1.");
        }
        r.chunk_tokens = in.chunk_tokens;
    }
    if (in.host_offload_above_patches != std::numeric_limits<int>::min()) {
        if (in.host_offload_above_patches < -1) {
            return fail(
                    "memory_efficient.host_offload_above_patches must be >= -1 "
                    "(-1 = never).");
        }
        r.host_offload_above_patches = in.host_offload_above_patches;
    }

    // W8A16 trunk weight quantization: default on for accelerator + memory-
    // efficient models (LoopMapper.__init__: is_accelerator_device includes
    // MPS/Metal), off on CPU and when memory_efficient is disabled;
    // --no-quantize-weights forces it off.
    if (in.quantize_weights != -1 && in.quantize_weights != 0 &&
        in.quantize_weights != 1) {
        return fail("memory_efficient.quantize_weights must be a bool.");
    }
    r.quantize_weights = r.memory_efficient && backend.accelerator &&
                         in.quantize_weights != 0;

    // ---- retained outputs ----
    if (in.retained_outputs == std::numeric_limits<int>::min()) {
        r.retained_outputs = -1;  // upstream automatic schedule
    } else {
        if (in.retained_outputs < -1 || in.retained_outputs > 2) {
            return fail(
                    "retained_outputs must be auto (-1), dense (0), camera (1) "
                    "or none (2).");
        }
        r.retained_outputs = in.retained_outputs;
    }

    out = r;
    return true;
}

bool resolve_loopmap_schedule(const LoopMapScheduleOptions& in,
                              bool gpu_backend,
                              bool sequence_parallel,
                              LoopMapResolvedSchedule& out,
                              std::string* error) {
    LoopMapBackendProfile profile;
    if (gpu_backend) {
        profile.name = "CUDA0";
        profile.kind = "cuda";
        profile.accelerator = true;
        profile.triton_capable = true;
    } else {
        profile.name = "CPU";
        profile.kind = "cpu";
    }
    return resolve_loopmap_schedule(in, profile, sequence_parallel, out, error);
}

}  // namespace multi_view_recon
