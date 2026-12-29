// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Hermetic backend capability tests: the shared classifier must keep
// Metal-only gates (host-mapped buffers, Metal islands) false on
// CUDA/Vulkan/CPU so shared graph code cannot re-leak Metal assumptions.

#include <gtest/gtest.h>

#include "tasks/multi_view_recon/multi_view_recon_backend_kind.hpp"

namespace {

using multi_view_recon::backend_buffers_host_mapped;
using multi_view_recon::BackendKind;
using multi_view_recon::classify_backend_name;

TEST(MultiViewReconBackendCaps, ClassifiesLeaseDeviceNames) {
    EXPECT_EQ(classify_backend_name("CPU"), BackendKind::Cpu);
    EXPECT_EQ(classify_backend_name("cpu"), BackendKind::Cpu);
    EXPECT_EQ(classify_backend_name("cuda"), BackendKind::Cuda);
    EXPECT_EQ(classify_backend_name("cuda:0"), BackendKind::Cuda);
    EXPECT_EQ(classify_backend_name("CUDA0"), BackendKind::Cuda);
    EXPECT_EQ(classify_backend_name("vulkan"), BackendKind::Vulkan);
    EXPECT_EQ(classify_backend_name("vulkan:1"), BackendKind::Vulkan);
    EXPECT_EQ(classify_backend_name("Vulkan0"), BackendKind::Vulkan);
    EXPECT_EQ(classify_backend_name("metal"), BackendKind::Metal);
    EXPECT_EQ(classify_backend_name("metal:0"), BackendKind::Metal);
    EXPECT_EQ(classify_backend_name("Metal"), BackendKind::Metal);
    EXPECT_EQ(classify_backend_name("other"), BackendKind::Other);
    EXPECT_EQ(classify_backend_name(""), BackendKind::Other);
}

TEST(MultiViewReconBackendCaps, MetalOnlyGatesRejectNonMetalBackends) {
    for (const char* name :
         {"CPU", "cuda", "cuda:0", "vulkan", "vulkan:0", "other", ""}) {
        const BackendKind kind = classify_backend_name(name);
        EXPECT_NE(kind, BackendKind::Metal) << name;
        EXPECT_FALSE(backend_buffers_host_mapped(kind, "Metal")) << name;
    }
    for (const char* name : {"metal", "metal:0", "Metal"}) {
        EXPECT_EQ(classify_backend_name(name), BackendKind::Metal) << name;
    }
}

TEST(MultiViewReconBackendCaps, HostMappedBuffersAreMetalSharedOnly) {
    // CUDA/Vulkan default buffer names also omit "_Private" but are
    // device-only; only the Metal shared buffer type is host-addressable.
    EXPECT_FALSE(backend_buffers_host_mapped(BackendKind::Cuda, "CUDA"));
    EXPECT_FALSE(backend_buffers_host_mapped(BackendKind::Vulkan, "Vulkan"));
    EXPECT_FALSE(backend_buffers_host_mapped(BackendKind::Cpu, "CPU"));
    EXPECT_FALSE(backend_buffers_host_mapped(BackendKind::Other, "Metal"));
    EXPECT_TRUE(backend_buffers_host_mapped(BackendKind::Metal, "Metal"));
    EXPECT_TRUE(backend_buffers_host_mapped(BackendKind::Metal, "metal"));
    EXPECT_FALSE(
            backend_buffers_host_mapped(BackendKind::Metal, "Metal_Private"));
    EXPECT_FALSE(backend_buffers_host_mapped(BackendKind::Metal, nullptr));
}

}  // namespace
