// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// MultiViewRecon backend-family classification.
//
// Single source of truth for "which backend is this?" decisions in the graph
// builders, LoopMap schedule and buffer checks. Kept dependency-free so
// hermetic capability tests can include it without ggml headers.

#pragma once

#include <string>

namespace multi_view_recon {

enum class BackendKind { Cpu, Cuda, Vulkan, Metal, Other };

// AICore lease device names are canonical lowercase ("cuda", "cuda:1",
// "vulkan", "metal"); Backend::name is exactly "CPU" for the CPU backend.
// Match the family prefix case-insensitively so upstream-style names
// ("CUDA0", "Metal") classify identically in tests and callers.
inline BackendKind classify_backend_name(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (const char c : name) {
        lower.push_back((c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c);
    }
    if (lower.rfind("cuda", 0) == 0) return BackendKind::Cuda;
    if (lower.rfind("vulkan", 0) == 0) return BackendKind::Vulkan;
    if (lower.rfind("metal", 0) == 0) return BackendKind::Metal;
    if (lower == "cpu") return BackendKind::Cpu;
    return BackendKind::Other;
}

// Whether the backend's default compute buffer type is host-addressable.
// Only Metal exposes shared (unified-memory) buffers by default; its private
// buffer type (GGML_METAL_SHARED_BUFFERS_DISABLE) carries the "_Private"
// suffix. CUDA/Vulkan default compute buffers are device-only even though
// their names also omit "_Private", so the backend kind is part of the
// predicate rather than being left to callers.
inline bool backend_buffers_host_mapped(BackendKind kind,
                                        const char* buffer_type_name) {
    if (kind != BackendKind::Metal || buffer_type_name == nullptr) return false;
    return std::string(buffer_type_name).find("_Private") == std::string::npos;
}

}  // namespace multi_view_recon
