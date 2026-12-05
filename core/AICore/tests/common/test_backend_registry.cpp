// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "common/ggml_backend_registry.hpp"
#include "common/ggml_backend_utils.hpp"
#include "tasks/facedetect/backend.hpp"

TEST(BackendRegistry, CompatibleSessionsShareBackendAndRetainPeerOwnership) {
    std::string error;
    auto first = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(first) << error;
    EXPECT_EQ(ggml_common::flash_attention_sequence_limit(first.handle()),
              INT64_MAX);
    auto second = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(second) << error;
    EXPECT_EQ(first.handle(), second.handle());
    fd::Backend face_session(1, "cpu");
    EXPECT_EQ(face_session.handle(), second.handle());
    first.reset();
    ASSERT_TRUE(second);
    ASSERT_NE(second.handle(), nullptr);
    const auto lock = second.lock();
    EXPECT_TRUE(lock.owns_lock());
}

TEST(BackendRegistry,
     ThreadConfigurationsRemainDistinctAndGroupLocksDeduplicate) {
    std::string error;
    auto first = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(first) << error;
    const auto lock = first.lock();
    ASSERT_TRUE(lock.owns_lock());
    auto second = aicore::runtime::acquire_backend_lease("cpu", 2, &error);
    ASSERT_TRUE(second) << error;
    EXPECT_NE(first.handle(), second.handle());
    const std::vector<aicore::runtime::BackendLease> group = {first, second,
                                                              first};
    const auto group_lock = aicore::runtime::lock_backend_leases(group);
    EXPECT_TRUE(group_lock.owns_lock());
}

TEST(BackendRegistry, ParallelWorkersDoNotShareSerializedBackends) {
    std::string error;
    auto shared = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(shared) << error;
    auto first =
            aicore::runtime::acquire_parallel_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(first) << error;
    auto second =
            aicore::runtime::acquire_parallel_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(second) << error;
    EXPECT_NE(first.handle(), second.handle());
    EXPECT_NE(first.handle(), shared.handle());
}

TEST(BackendRegistry, AdoptedAliasesUseSelectedDeviceIdentity) {
    std::string error;
    auto first = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(first) << error;
    auto raw = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ASSERT_NE(raw, nullptr);
    auto alias = aicore::runtime::adopt_backend_lease(raw, "CPU:0", 1);
    ASSERT_TRUE(alias);
    EXPECT_EQ(alias.device(), "cpu");
    EXPECT_EQ(alias.handle(), first.handle());
}

TEST(BackendRegistry, UnavailableExplicitDeviceDoesNotResolveToCpu) {
    EXPECT_EQ(ggml_common::resolve_device_request("unavailable:998"),
              "unavailable:998");
    std::string error;
    EXPECT_FALSE(aicore::runtime::acquire_backend_lease("unavailable:998", 1,
                                                        &error));
    EXPECT_FALSE(error.empty());
}

TEST(BackendRegistry, EmptyLeafAndComputeGraphsRetainSchedulerSemantics) {
    const char* device = std::getenv("AICORE_TEST_DEVICE");
    std::string error;
    auto selected = aicore::runtime::acquire_backend_lease(
            device && *device ? device : "cpu", 1, &error);
    ASSERT_TRUE(selected) << error;
    auto cpu = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(cpu) << error;
    const auto lock = aicore::runtime::lock_backend_leases({selected, cpu});
    ggml_backend_t backends[] = {selected.handle(), cpu.handle()};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>
            scheduler(ggml_backend_sched_new(
                              backends, nullptr,
                              selected.handle() == cpu.handle() ? 1 : 2, 64,
                              false, true),
                      ggml_backend_sched_free);
    ASSERT_NE(scheduler, nullptr);
    for (int step = 0; step < 9; ++step) {
        SCOPED_TRACE(step);
        ggml_backend_sched_reset(scheduler.get());
        const ggml_init_params params = {
                16 * ggml_tensor_overhead() +
                        ggml_graph_overhead_custom(64, false),
                nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
                ggml_init(params), ggml_free);
        ASSERT_NE(context, nullptr);
        auto* graph = ggml_new_graph_custom(context.get(), 64, false);
        ggml_tensor* input = nullptr;
        ggml_tensor* output = nullptr;
        if (step % 3 != 0) {
            input = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, 4);
            ggml_set_input(input);
            output = step % 3 == 1 ? input
                                   : ggml_add(context.get(), input, input);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
        }
        ASSERT_EQ(ggml_graph_n_nodes(graph), step % 3 == 2 ? 1 : 0);
        ASSERT_TRUE(ggml_backend_sched_alloc_graph(scheduler.get(), graph));
        const float values[] = {1.f, -2.f, 0.f, 4.f};
        if (input) ggml_backend_tensor_set(input, values, 0, sizeof(values));
        ASSERT_EQ(ggml_backend_sched_graph_compute(scheduler.get(), graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(scheduler.get());
        if (output) {
            float result[4]{};
            ggml_backend_tensor_get(output, result, 0, sizeof(result));
            for (int i = 0; i < 4; ++i)
                EXPECT_EQ(result[i], values[i] * (step % 3 == 2 ? 2.f : 1.f));
        }
        ggml_backend_sched_reset(scheduler.get());
    }
}

TEST(BackendRegistry, BilinearSourceCoordinatesPreserveDefaultSemantics) {
    const char* device = std::getenv("AICORE_TEST_DEVICE");
    std::string error;
    auto selected = aicore::runtime::acquire_backend_lease(
            device && *device ? device : "cpu", 1, &error);
    ASSERT_TRUE(selected) << error;
    auto cpu = aicore::runtime::acquire_backend_lease("cpu", 1, &error);
    ASSERT_TRUE(cpu) << error;
    const auto lock = aicore::runtime::lock_backend_leases({selected, cpu});
    ggml_backend_t backend = selected.handle();
    ggml_backend_t backends[] = {backend, cpu.handle()};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>
            scheduler(ggml_backend_sched_new(backends, nullptr,
                                             backend == cpu.handle() ? 1 : 2,
                                             64, false, true),
                      ggml_backend_sched_free);
    ASSERT_NE(scheduler, nullptr);
    const int shapes[][4] = {{37, 19, 74, 37},     {74, 37, 148, 74},
                             {296, 148, 518, 259}, {1, 3, 1, 7},
                             {3, 1, 7, 1},         {7, 5, 1, 1}};
    bool coordinates_differ = false;
    for (const auto& shape : shapes) {
        const int iw = shape[0], ih = shape[1];
        const int ow = shape[2], oh = shape[3];
        SCOPED_TRACE(::testing::Message()
                     << iw << 'x' << ih << " -> " << ow << 'x' << oh);
        const ggml_init_params params = {
                16 * ggml_tensor_overhead() +
                        ggml_graph_overhead_custom(64, false),
                nullptr, true};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
                ggml_init(params), ggml_free);
        ASSERT_NE(context, nullptr);
        auto* graph = ggml_new_graph_custom(context.get(), 64, false);
        auto* input = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, iw, ih);
        ggml_set_input(input);
        ggml_tensor* output[2];
        for (int direct = 0; direct < 2; ++direct) {
            output[direct] = ggml_interpolate(
                    context.get(), input, ow, oh, 1, 1,
                    GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS |
                            (direct ? GGML_SCALE_FLAG_DIRECT_COORDS : 0));
            ggml_set_output(output[direct]);
            ASSERT_TRUE(ggml_backend_supports_op(backend, output[direct]));
            ggml_backend_sched_set_tensor_backend(scheduler.get(),
                                                  output[direct], backend);
            ggml_build_forward_expand(graph, output[direct]);
        }
        ASSERT_TRUE(ggml_backend_sched_alloc_graph(scheduler.get(), graph));
        for (auto* tensor : output)
            ASSERT_EQ(ggml_backend_sched_get_tensor_backend(scheduler.get(),
                                                            tensor),
                      backend);
        std::vector<float> values(iw * ih);
        for (int y = 0; y < ih; ++y)
            for (int x = 0; x < iw; ++x)
                values[y * iw + x] = (x + 2 * y) / 1024.f;
        ggml_backend_tensor_set(input, values.data(), 0,
                                values.size() * sizeof(float));
        ASSERT_EQ(ggml_backend_sched_graph_compute(scheduler.get(), graph),
                  GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(scheduler.get());
        std::vector<float> result(ow * oh);
        const auto coordinate = [](int i, int src, int dst, bool direct) {
            if (direct)
                return dst > 1 ? (float(i) * (src - 1)) / (dst - 1) : 0.f;
            const float scale = src > 1 && dst > 1 ? float(dst - 1) / (src - 1)
                                                   : float(dst) / src;
            return float(i) / scale;
        };
        for (int direct = 0; direct < 2; ++direct) {
            SCOPED_TRACE(direct);
            ggml_backend_tensor_get(output[direct], result.data(), 0,
                                    result.size() * sizeof(float));
            for (int y = 0; y < oh; ++y) {
                const float sy = coordinate(y, ih, oh, direct);
                const int y0 = std::min(int(std::floor(sy)), ih - 1);
                const int y1 = std::min(y0 + 1, ih - 1);
                const float dy = std::max(0.f, std::min(sy - y0, 1.f));
                for (int x = 0; x < ow; ++x) {
                    const float sx = coordinate(x, iw, ow, direct);
                    coordinates_differ |= sx != coordinate(x, iw, ow, !direct);
                    const int x0 = std::min(int(std::floor(sx)), iw - 1);
                    const int x1 = std::min(x0 + 1, iw - 1);
                    const float dx = std::max(0.f, std::min(sx - x0, 1.f));
                    const float expected =
                            values[y0 * iw + x0] * (1 - dx) * (1 - dy) +
                            values[y0 * iw + x1] * dx * (1 - dy) +
                            values[y1 * iw + x0] * (1 - dx) * dy +
                            values[y1 * iw + x1] * dx * dy;
                    EXPECT_FLOAT_EQ(result[y * ow + x], expected);
                }
            }
        }
        ggml_backend_sched_reset(scheduler.get());
    }
    EXPECT_TRUE(coordinates_differ);
}
