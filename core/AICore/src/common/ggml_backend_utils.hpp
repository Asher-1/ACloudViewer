// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Private ggml backend initialization and discovery utilities.
// Extracted from common patterns in DA3 backend.cpp and free-splatter backend.cpp.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#if !defined(AICORE_BACKEND_DL)
#include "ggml-cpu.h"
#endif

#include "common/ggml_env_bridge.hpp"


#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif


namespace ggml_common {

// Convert string to lowercase (for device name comparison).
inline std::string to_lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Compatibility lookup for Vulkan extension symbols in older backend builds
// without registry exports. Keep the module resident for returned pointers.
inline void* vulkan_extension_symbol(const char* name) {
#if defined(__linux__) || defined(__APPLE__)
    if (void* symbol = dlsym(RTLD_DEFAULT, name)) return symbol;
    static void* module = dlopen("libggml-vulkan.so", RTLD_LAZY | RTLD_GLOBAL);
    return module ? dlsym(module, name) : nullptr;
#else
    (void)name;
    return nullptr;
#endif
}

// Default CPU threads = physical cores. SMT siblings only add contention for
// matmul-heavy work, so on x86 (logical == 2x physical) we halve -- but ONLY
// when SMT is actually on. ARM / Apple silicon have no SMT.
inline unsigned default_cpu_threads() {
    unsigned logical = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
    std::ifstream smt("/sys/devices/system/cpu/smt/active");
    int on = 0;
    if (smt >> on && on == 1) {
        return std::max(1u, logical / 2);
    }
#endif
    return logical;
}

// Parse a device request string: "cuda:1" -> ("cuda", 1); "vulkan" -> ("vulkan", 0).
inline void parse_device(const std::string& req, std::string& name, int& index) {
    const size_t colon = req.find(':');
    name  = to_lower(colon == std::string::npos ? req : req.substr(0, colon));
    index = (colon != std::string::npos) ? std::atoi(req.c_str() + colon + 1) : 0;
}

// Discover dynamically-loadable backends. For a GGML_BACKEND_DL build this
// loads every libggml-cpu-<isa>.so/dylib from the library directory.
// On macOS app bundles the executable is inside Contents/MacOS/ while backend
// dylibs live alongside the ggml runtime, so we resolve that library's
// directory and pass it to ggml_backend_load_all_from_path().
// Registers that the backends are loaded so later ggml env overrides (see
// aicore::apply_ggml_env_overrides) can warn about the snapshot semantics.
inline void load_backends_once() {
    static const bool done = [] {
#if defined(AICORE_BACKEND_DL)
        const char* search_dir = nullptr;
        static std::string dir;
        // Anchor to the ggml runtime, not this inline helper: standalone
        // probes embed the helper in bin/aicore_tests, while modules remain
        // beside libggml in bin. Shared-library and SDK consumers use the
        // same runtime-owned module location.
#if defined(__APPLE__) || defined(__linux__)
        Dl_info info;
        if (dladdr((void*)&ggml_backend_load_all_from_path, &info) &&
            info.dli_fname) {
            dir = info.dli_fname;
            auto pos = dir.find_last_of('/');
            if (pos != std::string::npos) {
                dir.resize(pos);
                search_dir = dir.c_str();
            }
        }
#elif defined(_WIN32)
        HMODULE module = nullptr;
        if (GetModuleHandleExW(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    reinterpret_cast<LPCWSTR>(&ggml_backend_load_all_from_path),
                    &module)) {
            std::wstring module_path(32768, L'\0');
            const DWORD size = GetModuleFileNameW(
                    module, module_path.data(),
                    static_cast<DWORD>(module_path.size()));
            if (size > 0 && size < module_path.size()) {
                module_path.resize(size);
                dir = std::filesystem::path(module_path)
                              .parent_path()
                              .u8string();
                search_dir = dir.c_str();
            }
        }
#endif
#ifndef NDEBUG
        if (search_dir) {
            fprintf(stderr, "[AICore] loading ggml backends from '%s'\n",
                    search_dir);
        }
#endif
        // Process-wide Vulkan runtime defaults must precede every device
        // initialization: ggml-vulkan snapshots its instance-level
        // variables once, at first device use (see ggml_env_bridge.hpp).
        // The log bridge goes first so backend registration issues are
        // already visible in the application log.
        aicore::install_ggml_log_bridge();
        aicore::apply_vulkan_runtime_defaults();
        ggml_backend_load_all_from_path(search_dir);
#else
        aicore::install_ggml_log_bridge();
        aicore::apply_vulkan_runtime_defaults();
        ggml_backend_load_all();
#endif
#ifndef NDEBUG
        fprintf(stderr, "[AICore] %zu ggml device(s) available\n",
                ggml_backend_dev_count());
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            fprintf(stderr, "[AICore] device[%zu]: name='%s' type=%d backend='%s'\n",
                    i, ggml_backend_dev_name(dev),
                    (int)ggml_backend_dev_type(dev),
                    ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)));
        }
#endif
        aicore::mark_ggml_backends_loaded();
        return true;
    }();
    (void)done;
}

// AICore's ggml log callback, for libraries whose logger setter also replaces
// ggml's process-wide logger (llama_log_set): handing them this callback keeps
// ggml routing identical while their messages follow the same policy.
inline ggml_log_callback log_bridge_callback() {
    return aicore::ggml_log_bridge_callback();
}

// Set CPU thread count through the backend registry.
// In a DL build the symbol lives in the variant .so, not the linked base;
// in a static build ggml_backend_cpu_set_n_threads is directly available.
inline void set_cpu_threads(ggml_backend_t be, int n_threads) {
#if defined(AICORE_BACKEND_DL)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto set_fn = (ggml_backend_set_n_threads_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_fn) set_fn(be, n_threads);
#else
    ggml_backend_cpu_set_n_threads(be, n_threads);
#endif
}

// Device type with a per-device cache. ggml-cuda's device get_type calls
// cudaGetDeviceProperties on EVERY query (~0.7 ms on a driver round trip);
// the OCR rec loop alone asked it three times per chunk through
// is_cpu_backend (2 ms of a 4.5 ms chunk). Device objects are registry-owned
// process-lifetime singletons with an immutable type, so caching by pointer
// is exact. The table stays tiny (one row per device).
inline enum ggml_backend_dev_type dev_type_cached(ggml_backend_dev_t dev) {
    struct Entry {
        ggml_backend_dev_t dev;
        enum ggml_backend_dev_type type;
    };
    static std::mutex mutex;
    static std::vector<Entry> table;
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (const Entry& e : table)
            if (e.dev == dev) return e.type;
    }
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    std::lock_guard<std::mutex> lock(mutex);
    for (const Entry& e : table)
        if (e.dev == dev) return e.type;
    table.push_back({dev, type});
    return type;
}

// Check if a backend is CPU type.
inline bool is_cpu_backend(ggml_backend_t be) {
    if (!be) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    return dev_type_cached(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

// Normalize user-facing device names to ggml registry names.
// ggml registers backends under short names (e.g. "Metal" → "MTL") that differ
// from the human-readable names used in our UI and config strings.
// Registry names are compared case-insensitively against the lowercased
// ggml_backend_reg_name: a capitalized token ("Vulkan") must not silently
// fall through to the first GPU of a different backend.
inline std::string normalize_backend_name(const std::string& name) {
    const std::string lower = to_lower(name);
    if (lower == "metal") return "mtl";
    return lower;
}

// Find an accelerator backend by name and optional index. Both discrete and
// integrated GPUs are valid (OpenCL commonly exposes only an iGPU).
// "gpu" picks the first available accelerator of any loaded backend.
inline ggml_backend_t find_gpu_backend(const std::string& want_name, int want_idx, std::string& resolved_name) {
    const std::string want_reg = (want_name == "gpu") ? "" : normalize_backend_name(want_name);
    int gpu_idx = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        if (!want_reg.empty()) {
            const char* reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
            if (!reg || to_lower(reg) != want_reg) continue;
        }
        if (gpu_idx++ != want_idx) continue;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (be) {
            resolved_name = ggml_backend_dev_name(dev);
            return be;
        }
    }
    return nullptr;
}

// First integrated GPU (iGPU), when no discrete GPU is available.
inline ggml_backend_t find_integrated_gpu_backend(std::string& resolved_name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (be) {
            resolved_name = ggml_backend_dev_name(dev);
            return be;
        }
    }
    return nullptr;
}

// Runtime auto-pick follows the build's backend order. When a CUDA backend
// was built (AICORE_CUDA_BUILT), CUDA precedes Vulkan on Linux/Windows so Auto
// and explicit "cuda" agree on the same backend family.
inline const char* const* auto_backend_ids() {
#if defined(__APPLE__)
    static const char* kOrder[] = {"metal", nullptr};
#elif defined(AICORE_CUDA_BUILT)
    static const char* kOrder[] = {"cuda", "vulkan", nullptr};
#else
    static const char* kOrder[] = {"vulkan", nullptr};
#endif
    return kOrder;
}

inline bool auto_includes_backend(const std::string& backend) {
    for (const char* const* p = auto_backend_ids(); *p; ++p) {
        if (backend == *p) return true;
    }
    return false;
}

inline std::string registry_backend_id(const char* reg_name) {
    const std::string name = to_lower(reg_name ? reg_name : "");
    if (name == "mtl" || name == "metal") return "metal";
    if (name.find("cuda") != std::string::npos) return "cuda";
    if (name.find("opencl") != std::string::npos) return "opencl";
    if (name.find("vulkan") != std::string::npos) return "vulkan";
    if (name.find("cpu") != std::string::npos) return "cpu";
    return name;
}

// Strict F32 belongs to a graph node. Vulkan's regular F32 accumulation
// still permits operand conversion to F16; the hint also requires F32 inputs.
inline ggml_tensor* mul_mat(ggml_context* ctx, ggml_tensor* a,
                            ggml_tensor* b, bool strict_f32) {
    if (strict_f32) {
        if (a->type != GGML_TYPE_F32) a = ggml_cast(ctx, a, GGML_TYPE_F32);
        if (b->type != GGML_TYPE_F32) b = ggml_cast(ctx, b, GGML_TYPE_F32);
    }
    ggml_tensor* out = ggml_mul_mat(ctx, a, b);
    if (strict_f32) {
        ggml_prec_set_acc(out, GGML_PREC_F32);
        ggml_mul_mat_set_hint(out, GGML_HINT_STRICT_F32);
    }
    return out;
}

// Metal's patched attention kernel and CPU accept unbounded sequences.
// Other GPU kernels retain the existing 65535-token safety limit.
inline int64_t flash_attention_sequence_limit(ggml_backend_t backend) {
    const auto device = ggml_backend_get_device(backend);
    const char* name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
    return is_cpu_backend(backend) || registry_backend_id(name) == "metal"
           ? INT64_MAX : 65535;
}

// Optional knobs for resolve_gpu_group(). All control stays interface-only:
// any ggml-side environment translation happens inside the common layer
// (see common/ggml_env_bridge.hpp), never in the calling task module.
struct GpuResolveOptions {
    // macOS only: scope the ggml-metal graph-optimizer/fusion disable
    // switches to the backend-creation window inside resolve_gpu_group
    // (ggml-metal's optimizer mis-handles the FreeSplatter graph). The
    // shell's values are restored before returning.
    bool disable_metal_graph_opt = false;
};

// All GPU backends for a device request. "auto" collects every GPU of the first
// auto-priority backend family (e.g. both cuda:0 and cuda:1); "cuda:1" selects one.
struct GpuBackendGroup {
    std::vector<ggml_backend_t> gpus;
    std::vector<std::string> names;

    ggml_backend_t primary() const {
        return gpus.empty() ? nullptr : gpus.front();
    }
    const std::string& primary_name() const {
        static const std::string kEmpty;
        return names.empty() ? kEmpty : names.front();
    }
    void release() {
        for (ggml_backend_t be : gpus) {
            if (be) ggml_backend_free(be);
        }
        gpus.clear();
        names.clear();
    }
};

inline GpuBackendGroup resolve_gpu_group(const std::string& device_req,
                                         const GpuResolveOptions& opts = {}) {
    load_backends_once();
    GpuBackendGroup group;
    std::string name;
    int want_idx = 0;
    parse_device(device_req, name, want_idx);

#ifdef __APPLE__
    // Interface-only metal-optimizer disable: the env-mechanism scope
    // (snapshot -> apply -> resolve -> restore) lives here in the common
    // layer, so the calling task module carries no environment references.
    const bool metal_env_scoped =
            opts.disable_metal_graph_opt &&
            (name.empty() || name == "auto" || name == "gpu" ||
             name == "metal");
    aicore::GgmlEnvSnapshot metal_env_snapshot;
    if (metal_env_scoped) {
        metal_env_snapshot = aicore::take_ggml_env_snapshot(
                {"GGML_METAL_GRAPH_OPTIMIZE_DISABLE",
                 "GGML_METAL_FUSION_DISABLE"});
        aicore::GgmlEnvOverrides disable;
        disable.metal_graph_optimize_disable = true;
        disable.metal_fusion_disable = true;
        aicore::apply_ggml_env_overrides(disable);
    }
#endif

    auto append_gpu = [&](ggml_backend_dev_t dev) {
        if (ggml_backend_t be = ggml_backend_dev_init(dev, nullptr)) {
            group.gpus.push_back(be);
            const char* dev_name = ggml_backend_dev_name(dev);
            group.names.push_back(dev_name ? dev_name : "gpu");
        }
    };

    const bool want_all_of_family =
            (name.empty() || name == "auto" || name == "gpu") && want_idx == 0;

    if (want_all_of_family) {
        for (const char* const* p = auto_backend_ids(); *p; ++p) {
            const std::string family = *p;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(dev);
                if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                    type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    continue;
                }
                const char* reg = ggml_backend_reg_name(
                        ggml_backend_dev_backend_reg(dev));
                if (registry_backend_id(reg) != family) continue;
                append_gpu(dev);
            }
            if (!group.gpus.empty()) break;
        }
        if (group.gpus.empty()) {
            std::string resolved;
            if (ggml_backend_t be = find_integrated_gpu_backend(resolved)) {
                group.gpus.push_back(be);
                group.names.push_back(resolved);
            }
        }
    } else if (name == "cpu") {
        return group;
    } else {
        std::string resolved;
        if (ggml_backend_t be = find_gpu_backend(name, want_idx, resolved)) {
            group.gpus.push_back(be);
            group.names.push_back(resolved);
        }
    }
#ifdef __APPLE__
    if (metal_env_scoped) {
        aicore::restore_ggml_env_snapshot(metal_env_snapshot);
    }
#endif
    return group;
}

// Shared message for scheduler-creation failures so a grep finds every
// CPU-only fallback / error site across the tasks.
inline constexpr const char* kSchedNewFailedMsg =
        "ggml_backend_sched_new failed";

inline ggml_backend_sched_t new_gpu_sched(
        const std::vector<ggml_backend_t>& gpus,
        ggml_backend_t cpu_backend,
        size_t graph_size,
        bool op_offload = true) {
    if (gpus.empty()) return nullptr;
    std::vector<ggml_backend_t> backs = gpus;
    if (cpu_backend) backs.push_back(cpu_backend);
    if (backs.size() < 2) return nullptr;
    return ggml_backend_sched_new(backs.data(), nullptr,
                                  static_cast<int>(backs.size()), graph_size,
                                  /*parallel=*/false, op_offload);
}

inline ggml_backend_t find_auto_backend(std::string& resolved_name) {
    for (const char* const* p = auto_backend_ids(); *p; ++p) {
        ggml_backend_t be = find_gpu_backend(*p, 0, resolved_name);
        if (be) return be;
    }
    return nullptr;
}

// Canonical identity comes from the selected registry device, never from a
// second backend initialization. Aliases must share the same execution lock.
inline std::string canonical_device_id(ggml_backend_dev_t selected) {
    if (!selected) return {};
    const std::string family = registry_backend_id(ggml_backend_reg_name(
            ggml_backend_dev_backend_reg(selected)));
    if (ggml_backend_dev_type(selected) == GGML_BACKEND_DEVICE_TYPE_CPU)
        return "cpu";
    int index = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(device);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
            type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        if (registry_backend_id(ggml_backend_reg_name(
                    ggml_backend_dev_backend_reg(device))) != family) continue;
        if (device == selected)
            return index ? family + ":" + std::to_string(index) : family;
        ++index;
    }
    return family;
}

// Resolve names with registry queries only. Preserve an unavailable explicit
// request so the caller reports an error instead of silently using the CPU.
inline std::string resolve_device_request(const std::string& device_req) {
    load_backends_once();
    std::string name;
    int want_idx = 0;
    parse_device(device_req, name, want_idx);
    if (name == "cpu") return "cpu";
    const bool automatic = name.empty() || name == "auto";
    const auto find = [want_idx](const std::string& family) {
        int index = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(device);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            if (family != "gpu" && registry_backend_id(ggml_backend_reg_name(
                        ggml_backend_dev_backend_reg(device))) != family) continue;
            if (index++ == want_idx) return canonical_device_id(device);
        }
        return std::string();
    };
    if (automatic) {
        for (const char* const* p = auto_backend_ids(); *p; ++p) {
            const std::string found = find(*p);
            if (!found.empty()) return found;
        }
        return "cpu";
    }
    const std::string found = find(name);
    return found.empty() ? device_req : found;
}

// Free/total device memory of the backend family a device request resolves
// to. Registry-level query: no backend instance is created. `valid` is false
// for CPU-only requests and when no accelerator matches.
struct GpuMemoryInfo {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    bool valid = false;
};

inline GpuMemoryInfo query_gpu_memory(const std::string& device_req) {
    load_backends_once();
    GpuMemoryInfo info;
    std::string name;
    int want_idx = 0;
    parse_device(device_req, name, want_idx);
    if (name == "cpu") return info;
    const bool auto_pick = name.empty() || name == "auto" || name == "gpu";
    // "auto" resolves through the same family priority as the runtime
    // (auto_backend_ids), so the admission check inspects the device the
    // session would actually have initialized.
    for (const char* const* family = auto_pick ? auto_backend_ids()
                                               : nullptr;
         auto_pick ? *family != nullptr : true; ) {
        const std::string want_reg =
                auto_pick ? normalize_backend_name(*family)
                          : normalize_backend_name(name);
        int gpu_idx = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            const char* reg =
                    ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
            if (!reg || to_lower(reg) != want_reg) continue;
            if (gpu_idx++ != want_idx) continue;
            ggml_backend_dev_memory(dev, &info.free_bytes,
                                    &info.total_bytes);
            info.valid = info.total_bytes > 0;
            return info;
        }
        if (!auto_pick) break;
        if (!*++family) break;
    }
    return info;
}

// Admission check for an incoming model of `bytes_needed` on the device a
// request resolves to. Returns false (with an actionable message) when the
// free memory cannot hold the weights plus a fixed compute headroom, so the
// caller can fail the load cleanly instead of hitting a fatal allocation
// abort deep inside a backend GEMM at inference time (observed as a
// GGML_ABORT from the cuBLAS path under VRAM pressure with several resident
// models). The headroom covers graph pools and GEMM workspaces.
inline bool gpu_admission_check(const std::string& device_req,
                                size_t bytes_needed, std::string* error) {
    const GpuMemoryInfo mem = query_gpu_memory(device_req);
    if (!mem.valid) return true;
    constexpr size_t kComputeHeadroom = size_t{512} << 20;
    const size_t required = bytes_needed + kComputeHeadroom;
    if (mem.free_bytes >= required) return true;
    if (error != nullptr) {
        char buf[224];
        std::snprintf(buf, sizeof buf,
                      "GPU memory headroom insufficient: need ~%zu MiB "
                      "(model %zu MiB + %zu MiB compute), free %zu MiB — "
                      "release other models or switch device",
                      required >> 20, bytes_needed >> 20,
                      kComputeHeadroom >> 20, mem.free_bytes >> 20);
        *error = buf;
    }
    return false;
}

}  // namespace ggml_common
