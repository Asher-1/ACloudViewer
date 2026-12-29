// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
// Hermetic LoopMap schedule-resolver tests aligned with loopmap-ggml 2523b8a
// (upstream 7b8a2a7): CPU explicit accelerate presets, accelerate_backend
// selector rules, Metal unified-memory memory auto, and the default
// resolution on every backend class.

#include <gtest/gtest.h>

#include <string>

#include "tasks/multi_view_recon/multi_view_recon_loopmap_schedule.hpp"

namespace {

using multi_view_recon::loopmap_backend_profile;
using multi_view_recon::LoopMapBackendProfile;
using multi_view_recon::LoopMapResolvedSchedule;
using multi_view_recon::LoopMapScheduleOptions;
using multi_view_recon::resolve_loopmap_schedule;

LoopMapResolvedSchedule resolveOrFail(const LoopMapScheduleOptions& opts,
                                      const std::string& backend_name,
                                      bool sequence_parallel = false) {
    LoopMapResolvedSchedule rs;
    std::string error;
    EXPECT_TRUE(resolve_loopmap_schedule(opts,
                                         loopmap_backend_profile(backend_name),
                                         sequence_parallel, rs, &error))
            << backend_name << ": " << error;
    return rs;
}

TEST(LoopMapSchedule, BackendProfileClassification) {
    const LoopMapBackendProfile cuda = loopmap_backend_profile("CUDA0");
    EXPECT_EQ(cuda.kind, "cuda");
    EXPECT_TRUE(cuda.accelerator);
    EXPECT_FALSE(cuda.unified_memory);
    EXPECT_TRUE(cuda.triton_capable);

    const LoopMapBackendProfile vulkan = loopmap_backend_profile("vulkan0");
    EXPECT_EQ(vulkan.kind, "vulkan");
    EXPECT_TRUE(vulkan.accelerator);
    EXPECT_FALSE(vulkan.unified_memory);
    EXPECT_TRUE(vulkan.triton_capable);

    const LoopMapBackendProfile metal = loopmap_backend_profile("Metal");
    EXPECT_EQ(metal.kind, "metal");
    EXPECT_TRUE(metal.accelerator);
    EXPECT_TRUE(metal.unified_memory);
    EXPECT_FALSE(metal.triton_capable);

    const LoopMapBackendProfile cpu = loopmap_backend_profile("CPU");
    EXPECT_EQ(cpu.kind, "cpu");
    EXPECT_FALSE(cpu.accelerator);
    EXPECT_FALSE(cpu.unified_memory);
    EXPECT_FALSE(cpu.triton_capable);
}

TEST(LoopMapSchedule, DefaultAutoResolutionPerBackend) {
    const LoopMapScheduleOptions opts;
    for (const char* gpu : {"CUDA0", "Vulkan0"}) {
        const LoopMapResolvedSchedule rs = resolveOrFail(opts, gpu);
        EXPECT_EQ(rs.accelerate_preset, "balanced");
        EXPECT_TRUE(rs.accelerated);
        EXPECT_EQ(rs.accelerate_backend, "native");
        EXPECT_EQ(rs.memory_preset, "balanced-auto");
        EXPECT_TRUE(rs.memory_efficient);
        EXPECT_EQ(rs.chunk_tokens, 65536);
        EXPECT_EQ(rs.host_offload_above_patches, 1000000);
        EXPECT_TRUE(rs.quantize_weights);
        EXPECT_EQ(rs.retained_outputs, -1);
    }

    const LoopMapResolvedSchedule metal = resolveOrFail(opts, "Metal");
    EXPECT_EQ(metal.accelerate_preset, "balanced");
    EXPECT_TRUE(metal.accelerated);
    EXPECT_EQ(metal.accelerate_backend, "native");
    EXPECT_EQ(metal.memory_preset, "balanced-auto");
    EXPECT_EQ(metal.chunk_tokens, 65536);
    EXPECT_EQ(metal.host_offload_above_patches, -1);
    EXPECT_TRUE(metal.quantize_weights);

    const LoopMapResolvedSchedule cpu = resolveOrFail(opts, "CPU");
    EXPECT_EQ(cpu.accelerate_preset, "off");
    EXPECT_FALSE(cpu.accelerated);
    EXPECT_EQ(cpu.accelerate_backend, "off");
    EXPECT_EQ(cpu.memory_preset, "off");
    EXPECT_FALSE(cpu.memory_efficient);
    EXPECT_FALSE(cpu.quantize_weights);
    EXPECT_EQ(cpu.retained_outputs, -1);
}

TEST(LoopMapSchedule, CpuExplicitAcceleratePresetsAreAccepted) {
    for (const char* preset : {"balanced", "sparse", "low_vram"}) {
        LoopMapScheduleOptions opts;
        opts.accelerate = preset;
        const LoopMapResolvedSchedule rs = resolveOrFail(opts, "CPU");
        EXPECT_TRUE(rs.accelerated) << preset;
        EXPECT_EQ(rs.accelerate_preset, preset);
        EXPECT_EQ(rs.accelerate_backend, "native");
        EXPECT_EQ(rs.dense_token_threshold,
                  preset == "low_vram" ? 32768
                                       : (preset == "sparse" ? 0 : 53248));
        EXPECT_EQ(
                rs.min_sampled_keys,
                preset == "low_vram" ? 1536 : (preset == "sparse" ? 2 : 2560));
        // CPU single-process memory auto stays off; accelerated + memory off
        // emits the unchunked sentinel (expanded to max(8192, tokens)).
        EXPECT_FALSE(rs.memory_efficient);
        EXPECT_EQ(rs.memory_preset, "off");
        EXPECT_EQ(rs.chunk_tokens, 0);
        EXPECT_EQ(rs.host_offload_above_patches, -1);
        EXPECT_FALSE(rs.quantize_weights);
        EXPECT_TRUE(rs.uses_chunked_schedule());
    }

    LoopMapScheduleOptions opts;
    opts.accelerate = "off";
    const LoopMapResolvedSchedule off = resolveOrFail(opts, "CPU");
    EXPECT_FALSE(off.accelerated);
    EXPECT_EQ(off.accelerate_backend, "off");
    EXPECT_FALSE(off.uses_chunked_schedule());
}

TEST(LoopMapSchedule, AccelerateBackendSelector) {
    // "pytorch" resolves to the native path on every backend.
    for (const char* gpu : {"CUDA0", "Vulkan0", "Metal", "CPU"}) {
        LoopMapScheduleOptions opts;
        opts.accelerate = "balanced";
        opts.accelerate_backend = "pytorch";
        EXPECT_EQ(resolveOrFail(opts, gpu).accelerate_backend, "native") << gpu;
    }

    // Explicit triton is accepted on CUDA/Vulkan and rejected on CPU/Metal.
    for (const char* gpu : {"CUDA0", "Vulkan0"}) {
        LoopMapScheduleOptions opts;
        opts.accelerate = "balanced";
        opts.accelerate_backend = "triton";
        EXPECT_EQ(resolveOrFail(opts, gpu).accelerate_backend, "native") << gpu;
    }
    for (const char* backend : {"CPU", "Metal"}) {
        LoopMapScheduleOptions opts;
        opts.accelerate = "balanced";
        opts.accelerate_backend = "triton";
        LoopMapResolvedSchedule rs;
        std::string error;
        EXPECT_FALSE(resolve_loopmap_schedule(
                opts, loopmap_backend_profile(backend), false, rs, &error))
                << backend;
        EXPECT_NE(error.find("triton"), std::string::npos);
    }

    // Inactive acceleration resolves the selector to "off" without failing.
    LoopMapScheduleOptions cpu_auto;
    cpu_auto.accelerate_backend = "triton";
    EXPECT_EQ(resolveOrFail(cpu_auto, "CPU").accelerate_backend, "off");

    LoopMapScheduleOptions invalid;
    invalid.accelerate_backend = "bogus";
    LoopMapResolvedSchedule rs;
    std::string error;
    EXPECT_FALSE(resolve_loopmap_schedule(
            invalid, loopmap_backend_profile("CUDA0"), false, rs, &error));
    EXPECT_NE(error.find("accelerate backend"), std::string::npos);
}

TEST(LoopMapSchedule, MetalUnifiedMemoryAutoVsExplicitMemory) {
    LoopMapScheduleOptions low_vram;
    low_vram.accelerate = "low_vram";
    const LoopMapResolvedSchedule metal_low = resolveOrFail(low_vram, "Metal");
    EXPECT_EQ(metal_low.memory_preset, "low_vram");
    EXPECT_EQ(metal_low.chunk_tokens, 16384);
    EXPECT_EQ(metal_low.host_offload_above_patches, -1);
    EXPECT_TRUE(metal_low.quantize_weights);

    LoopMapScheduleOptions explicit_low;
    explicit_low.memory_efficient = "low_vram";
    const LoopMapResolvedSchedule metal_explicit =
            resolveOrFail(explicit_low, "Metal");
    EXPECT_EQ(metal_explicit.chunk_tokens, 16384);
    EXPECT_EQ(metal_explicit.host_offload_above_patches, 250000);

    LoopMapScheduleOptions override_opts;
    override_opts.host_offload_above_patches = 4096;
    override_opts.chunk_tokens = 8192;
    const LoopMapResolvedSchedule metal_override =
            resolveOrFail(override_opts, "Metal");
    EXPECT_EQ(metal_override.host_offload_above_patches, 4096);
    EXPECT_EQ(metal_override.chunk_tokens, 8192);
}

TEST(LoopMapSchedule, CpuSequenceParallelAndLegacyOverload) {
    const LoopMapScheduleOptions opts;
    const LoopMapResolvedSchedule sp = resolveOrFail(opts, "CPU", true);
    EXPECT_EQ(sp.memory_preset, "on");
    EXPECT_TRUE(sp.memory_efficient);
    EXPECT_EQ(sp.host_offload_above_patches, -1);
    EXPECT_FALSE(sp.accelerated);

    LoopMapScheduleOptions sp_off;
    sp_off.memory_efficient = "off";
    LoopMapResolvedSchedule rs;
    std::string error;
    EXPECT_FALSE(resolve_loopmap_schedule(
            sp_off, loopmap_backend_profile("CPU"), true, rs, &error));

    // Legacy bool overload: true is a discrete CUDA profile, false is CPU.
    LoopMapResolvedSchedule cpu;
    ASSERT_TRUE(resolve_loopmap_schedule(opts, false, false, cpu, &error));
    EXPECT_EQ(cpu.accelerate_preset, "off");
    LoopMapResolvedSchedule gpu;
    ASSERT_TRUE(resolve_loopmap_schedule(opts, true, false, gpu, &error));
    EXPECT_EQ(gpu.accelerate_preset, "balanced");
    EXPECT_EQ(gpu.host_offload_above_patches, 1000000);
}

TEST(LoopMapSchedule, GpuSequenceParallelResolvesMemoryEfficient) {
    const LoopMapScheduleOptions opts;
    for (const char* gpu : {"CUDA0", "Vulkan0"}) {
        const LoopMapResolvedSchedule sp = resolveOrFail(opts, gpu, true);
        EXPECT_TRUE(sp.memory_efficient);
        EXPECT_EQ(sp.memory_preset, "balanced-auto");
        EXPECT_EQ(sp.chunk_tokens, 65536);
        EXPECT_TRUE(sp.accelerated);
        EXPECT_EQ(sp.accelerate_preset, "balanced");
        EXPECT_EQ(sp.retained_outputs, -1);
    }
    LoopMapScheduleOptions sp_off;
    sp_off.memory_efficient = "off";
    LoopMapResolvedSchedule rs;
    std::string error;
    EXPECT_FALSE(resolve_loopmap_schedule(
            sp_off, loopmap_backend_profile("CUDA0"), true, rs, &error));
    EXPECT_NE(error.find("memory_efficient"), std::string::npos);
}

}  // namespace
